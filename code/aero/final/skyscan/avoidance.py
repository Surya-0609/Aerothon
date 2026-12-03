"""
avoidance.py  --  the red-zone flowchart as an explicit state machine (no MAVLink in here).

  FOLLOW    follow the planned zigzag; every frame runs the detector (all legs, not only lanes)
     | zone keep-out blocks the leg ahead
  STOPPING  zero-velocity target until groundspeed < STOP_SPEED_MS, then SAVE the path state
            (lane, interrupted point, lane direction, sweep direction)
  DECIDE    zone position in the image from its lateral offset to the lane line (metres):
              RIGHT -> LEFT bypass (vy = -AVOID_VY_MS), LEFT -> RIGHT bypass (vy = +AVOID_VY_MS),
              CENTRE -> L->R sweep: LEFT, R->L sweep: RIGHT
            fence check: shift that leaves the inset fence -> opposite side; neither side -> skip
            the blocked part (fly to the stop point, back out along the lane, next lane)
  BACKUP    (only if the drone stopped too close) back along the lane to the safe shift point
  SHIFT     sideways at AVOID_VY_MS to the offset computed from the keep-out polygon (metres,
            checked against position feedback, not a blind timer)
  PARALLEL  forward beside the keep-out; zone map growth -> shift further / other side (redo step 5)
            cleared = past the keep-out along the lane by CLEAR_EXTRA_M AND not seen ahead
  RETURN    back to the saved lane line, then re-plan the rest (later lanes and the exit are
            pre-planned around the mapped zone, flown with no new stop)
Non-lane legs (transit, lane change, exit) that get blocked are stopped and re-routed around the
keep-out. The controller outputs LOCAL velocity commands; fly_mission.py / sim_test.py execute them.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

import geo_utils as G
from path_planner import Leg, PlanError, Resume, initial_plan, lane_bypass, plan_from
from redzone import ZoneMap

# legs that move back over the drone's own track / away from the zone: never treated as "blocked"
SAFE_KINDS = ("escape", "backup", "bypass_retreat", "backout")


@dataclass
class Command:
    vx: float = 0.0          # LOCAL m/s
    vy: float = 0.0
    vz: float = 0.0          # m/s up
    yaw_deg: float = 0.0     # compass heading to hold
    mode: str = None         # "RTL" / cfg.HOLD_MODE requested from the flight controller
    stop_commanding: bool = False
    note: str = ""


class ObservedGrid:
    """Cells the camera has actually looked at (0.25 m). Used for the camera-loss fallback."""

    def __init__(self, lo, hi, res=0.25):
        self.lo = np.asarray(lo, float)
        self.res = res
        n = np.ceil((np.asarray(hi) - self.lo) / res).astype(int) + 1
        self.g = np.zeros((n[1], n[0]), np.uint8)

    def add(self, poly):
        if poly is None:
            return
        px = np.round((np.asarray(poly) - self.lo) / self.res).astype(np.int32)
        cv2.fillConvexPoly(self.g, px, 1)

    def all_seen(self, pts):
        ij = np.round((np.asarray(pts) - self.lo) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.g.shape[1]) & (ij[:, 1] < self.g.shape[0])
        if not ok.all():
            return False
        return bool(self.g[ij[:, 1], ij[:, 0]].all())


class MissionController:
    def __init__(self, cfg, fld, log_fn=print):
        self.cfg, self.fld = cfg, fld
        self.log_fn = log_fn
        self.zmap = ZoneMap(cfg)
        base = initial_plan(fld, cfg)
        self.base_plan = base
        self.legs, self.exit_pt = list(base.legs), base.exit_pt
        self.k, self.seg = 0, 0
        self.leg_t0 = None
        self.state, self.t_state = "CLIMB", None
        self.map_ver = self.zmap.version()
        self.pending_replan = False
        self.bp = None
        self.saved = None
        self.blocked = {}
        self.notes = []
        self.decisions = []
        self.last_frame_t = None
        self.last_dets = []
        self.blind = False
        self.blind_hover = False
        self.t0 = None
        self.abort_reason = None
        self.sides = []                     # bypass sides actually flown (for the test table)
        lo = np.minimum(fld.fence.min(axis=0), fld.home) - 25
        hi = np.maximum(fld.fence.max(axis=0), fld.home) + 25
        self.obs = ObservedGrid(lo, hi)
        self.n_stops = 0

    # =================================================================================
    # inputs
    # =================================================================================
    def on_frame(self, t_rx, pose_at_capture, dets, footprint):
        ev = self.zmap.update(dets, pose_at_capture.t)
        self.obs.add(footprint)
        self.last_frame_t = t_rx
        self.last_dets = dets
        for e in ev:
            self._decision(t_rx, "map", e)
        return ev

    # =================================================================================
    # helpers
    # =================================================================================
    def _decision(self, t, kind, text, **kw):
        d = dict(t=round(t, 2), kind=kind, text=text, state=self.state, **kw)
        self.decisions.append(d)
        self.log_fn(f"[{t:7.2f}s] {self.state:9s} {kind}: {text}")

    def _set(self, t, st):
        self.state, self.t_state = st, t

    def _abort(self, t, mode, why):
        self.abort_reason = why
        self._decision(t, "ABORT", f"{why} -> {mode}")
        self._set(t, "ABORT")
        return Command(yaw_deg=self.fld.yaw_deg, mode=mode, stop_commanding=True, note=why)

    def _vz(self, pose):
        c = self.cfg
        return float(np.clip(0.8 * (c.SEARCH_ALT_M - pose.z), -c.CLIMB_RATE_MS, c.CLIMB_RATE_MS))

    def _cmd(self, v, pose, note=""):
        sp = np.linalg.norm(v)
        if sp > self.cfg.SPEED_MAX_MS:
            v = v * self.cfg.SPEED_MAX_MS / sp
        return Command(float(v[0]), float(v[1]), self._vz(pose), self.fld.yaw_deg, note=note)

    def _hover(self, pose, note="hover"):
        return Command(0.0, 0.0, self._vz(pose), self.fld.yaw_deg, note=note)

    def _track(self, a, b, speed, p):
        """Velocity along segment a->b with cross-track correction and slow-down at b."""
        d = G.unit(b - a)
        if np.linalg.norm(b - a) < 1e-6:
            d = G.unit(b - p)
        rem = float((b - p) @ d)
        cross = (p - a) - ((p - a) @ d) * d
        v_al = float(np.clip(0.8 * rem, -0.5, speed))
        v_cr = -np.clip(1.2 * cross, -0.6, 0.6) if np.linalg.norm(cross) > 0 else 0 * d
        return v_al * d + v_cr, float(np.linalg.norm(b - p))

    def _remaining(self, p):
        """Rest of the current leg on the PLANNED line (the drone's position projected onto it), so
        centimetres of tracking error never make the blocked test disagree with the planner."""
        L = self.legs[self.k]
        a, b = L.pts[self.seg], L.pts[self.seg + 1]
        d = b - a
        tt = float(np.clip((p - a) @ d / max(d @ d, 1e-9), 0.0, 1.0))
        return np.vstack([a + tt * d, L.pts[self.seg + 1:]])

    def _blocked(self, path, p=None):
        """Path ENTERS a keep-out (touching its edge is allowed: that is exactly the safety margin).
        Same test as the planner uses, so the two never disagree. p: drone position (inside -> blocked)."""
        path = np.asarray(path, float)
        for ko in self.zmap.keepouts():
            if G.point_in_convex(ko, path[0], tol=-1e-6) or (p is not None and G.point_in_convex(ko, p, tol=-0.05)):
                return True
            if any(G.clip_segment_convex(path[i], path[i + 1], ko) is not None for i in range(len(path) - 1)):
                return True
        return False

    def _mapped_safe(self, path):
        r = self.cfg.RED_BORDER_M + self.cfg.REDZONE_SAFETY_MARGIN_M + 0.5
        pts = G.sample_polyline(np.asarray(path), 0.5)
        ring = np.array([[r * math.cos(a), r * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)])
        test = np.vstack([pts] + [pts + q for q in ring] + [pts + 0.5 * q for q in ring])
        return self.obs.all_seen(test) and not self._blocked(path)

    def _replan(self, t, p, resume, first_kind="connector", prefix=()):
        try:
            res = plan_from(self.fld, p, resume, self.zmap.keepouts(), self.cfg, first_kind)
        except PlanError as e:
            return self._abort(t, self.cfg.HOLD_MODE,f"re-plan failed: {e}")
        for b in res.blocked:
            lst = self.blocked.setdefault(b[0], [])
            if not any(e[3] == b[3] for e in lst):
                lst.append(b)
        for n in res.notes:
            if n not in self.notes:
                self.notes.append(n)
                if "bypass" in n:                    # pre-planned (no stop) bypass of a later lane
                    self.sides.append(("RIGHT" if "RIGHT bypass" in n else "LEFT") + "(pre)")
        for L in prefix:
            L.resume_here = L.resume_here or resume
            L.resume_after = L.resume_after or resume
        self.legs = list(prefix) + res.legs
        self.exit_pt = res.exit_pt
        self.k, self.seg, self.leg_t0 = 0, 0, None
        self.pending_replan = False
        self._decision(t, "replan", f"from ({p[0]:.1f}, {p[1]:.1f}) lane {resume.lane + 1}: {len(self.legs)} legs"
                       + (f"; notes: {'; '.join(res.notes)}" if res.notes else ""))
        self._set(t, "FOLLOW")
        return None

    def _lane_sc(self, i, d, p):
        LF = self.fld.lane_frame(i, d)
        s, c = LF.to_sc(p)
        return LF, float(s), float(c)

    def _seen_ahead(self, t, LF, s_d, c_off):
        if self.last_frame_t is None or t - self.last_frame_t > 0.6:
            return False
        lo, hi = min(0.0, c_off), max(0.0, c_off)
        r = self.zmap.keepout_radius()
        for det in self.last_dets:
            if not det.accepted:
                continue
            sc = LF.to_sc(det.visible)
            # red AHEAD of the drone inside the corridor between the lane and the detour line
            if sc[:, 0].max() > s_d + 0.2 and sc[:, 1].max() > lo - r and sc[:, 1].min() < hi + r:
                return True
        return False

    # =================================================================================
    # main step
    # =================================================================================
    def step(self, t, pose):
        if self.t0 is None:
            self.t0 = t
        if self.state in ("DONE", "ABORT"):
            return Command(yaw_deg=self.fld.yaw_deg, stop_commanding=True)
        cfg, p = self.cfg, pose.xy
        # ---- hard limits ----------------------------------------------------------------
        outers = self.zmap.outers()
        if outers:
            dmin = min(float(G.signed_distance_convex(o, p)) for o in outers)
            if dmin < cfg.REDZONE_ABORT_DISTANCE_M:
                return self._abort(t, self.cfg.HOLD_MODE,f"{dmin:.2f} m from the red zone (< REDZONE_ABORT_DISTANCE_M)")
        if np.linalg.norm(p - self.fld.home) > cfg.MAX_DISTANCE_FROM_HOME_M:
            return self._abort(t, self.cfg.HOLD_MODE,"beyond MAX_DISTANCE_FROM_HOME_M")
        if pose.z > cfg.MAX_ALT_M:
            return self._abort(t, self.cfg.HOLD_MODE,"above MAX_ALT_M")
        if self.state == "RTL":
            self._set(t, "DONE")
            return Command(yaw_deg=self.fld.yaw_deg, mode="RTL", stop_commanding=True, note="mission complete")
        # ---- camera health ----------------------------------------------------------------
        ref = self.last_frame_t if self.last_frame_t is not None else self.t0
        lost = (t - ref) > cfg.CAMERA_LOST_S
        if lost and not self.blind:
            self.blind, self.blind_hover, self.blind_t0 = True, True, t
            self._decision(t, "camera", f"no frame for {t - ref:.1f} s -> hover")
        elif not lost and self.blind:
            self.blind = self.blind_hover = False
            self._decision(t, "camera", "stream back")
        if self.blind and self.blind_hover and self.state not in ("CLIMB", "STOPPING"):
            if pose.groundspeed > cfg.STOP_SPEED_MS:
                return self._hover(pose, "camera lost: hover")
            path = self._blind_path(p)
            if path is None or not self._mapped_safe(path):
                if t - self.blind_t0 < cfg.CAMERA_RECOVER_WAIT_S:
                    return self._hover(pose, "camera lost: hover, waiting for the stream")
                return self._abort(t, self.cfg.HOLD_MODE,"camera lost and the next leg is not over mapped, red-zone-free ground")
            self.blind_hover = False
            self._decision(t, "camera", "camera lost: continuing along mapped, red-zone-free leg only")
        # ---- map change ------------------------------------------------------------------
        v = self.zmap.version()
        changed = v != self.map_ver
        self.map_ver = v
        fn = getattr(self, "_st_" + self.state.lower())
        return fn(t, pose, changed)

    def _blind_path(self, p):
        if self.state == "FOLLOW":
            return self._remaining(p)
        if self.bp is not None:
            b = self.bp
            LF = b["LF"]
            return np.array([p, LF.to_local(LF.to_sc(p)[0], b["c_off"]), LF.to_local(b["s_exit"], b["c_off"]),
                             LF.to_local(b["s_exit"], 0.0)])
        return None

    # =================================================================================
    # states
    # =================================================================================
    def _st_climb(self, t, pose, changed):
        if abs(pose.z - self.cfg.SEARCH_ALT_M) < 0.3:
            self._decision(t, "phase", f"at search altitude {pose.z:.1f} m, transit to lane 1")
            self._set(t, "FOLLOW")
            return self._st_follow(t, pose, changed)
        return self._hover(pose, "climb to search altitude")

    def _st_follow(self, t, pose, changed):
        cfg, p = self.cfg, pose.xy
        if self.k >= len(self.legs):
            self._decision(t, "phase", "exit point reached -> RTL")
            self._set(t, "DONE")
            return Command(yaw_deg=self.fld.yaw_deg, mode="RTL", stop_commanding=True, note="mission complete")
        L = self.legs[self.k]
        if self.leg_t0 is None:                       # starting a new leg
            self.leg_t0, self.seg = t, 0
            self.leg_timeout = L.length / max(L.speed, 0.1) * cfg.WP_TIMEOUT_FACTOR + cfg.WP_TIMEOUT_EXTRA_S
            if self.blind and not self._mapped_safe(self._remaining(p)):
                if t - self.blind_t0 < cfg.CAMERA_RECOVER_WAIT_S:   # same grace as mid-leg (28-10: a 2 s gap
                    self.leg_t0 = None                               # right after take-off aborted at once)
                    return self._hover(pose, "camera lost: hover, waiting for the stream")
                return self._abort(t, self.cfg.HOLD_MODE,"camera lost and the next leg is not over mapped ground")
            if L.kind not in SAFE_KINDS and self._blocked(self._remaining(p), p):
                self._decision(t, "blocked", f"{L.kind} leg starts blocked by the keep-out")
                return self._start_stop(t, pose, L)
        if changed:
            if L.kind not in SAFE_KINDS and self._blocked(self._remaining(p), p):
                self._decision(t, "detected", f"red zone blocks the {L.kind} leg ahead -> STOP/HOVER")
                return self._start_stop(t, pose, L)
            self.pending_replan = True
        if t - self.leg_t0 > self.leg_timeout:
            return self._abort(t, self.cfg.HOLD_MODE,f"waypoint timeout on {L.kind} leg")
        a, b = L.pts[self.seg], L.pts[self.seg + 1]
        vel, dist = self._track(a, b, L.speed, p)
        last = self.seg + 1 == len(L.pts) - 1
        acc_r = cfg.WP_ACCEPT_RADIUS_M if last else max(cfg.WP_ACCEPT_RADIUS_M, 0.6)
        if dist < acc_r and (pose.groundspeed < cfg.WP_ACCEPT_SPEED_MS or not last):
            if not last:
                self.seg += 1
            else:
                self.k, self.leg_t0 = self.k + 1, None
                if self.pending_replan and L.kind not in ("bypass_shift", "bypass_parallel"):
                    r = self._replan(t, b, L.resume_after)
                    if r is not None:
                        return r
                return self._hover(pose, "waypoint reached")
        return self._cmd(vel, pose, f"{L.kind} lane={'' if L.lane is None else L.lane + 1}")

    def _start_stop(self, t, pose, L):
        # guard: a stop -> re-plan -> stop cycle that repeats quickly means the planner and the map
        # disagree; never loop forever in the air
        self._stop_times = [x for x in getattr(self, "_stop_times", []) if t - x < 5.0] + [t]
        if len(self._stop_times) > 4:
            return self._abort(t, self.cfg.HOLD_MODE,"repeated stop/re-plan cycle (planner and zone map disagree)")
        self.n_stops += 1
        self._set(t, "STOPPING")
        return self._hover(pose, "stop/hover")

    def _st_stopping(self, t, pose, changed):
        if pose.groundspeed > self.cfg.STOP_SPEED_MS and t - self.t_state < 6.0:
            return self._hover(pose, "stopping")
        L = self.legs[self.k]
        p = pose.xy
        sf = float(self.fld.sc(p)[0])
        self.saved = dict(t=t, leg_kind=L.kind, lane=L.lane, point=p.copy(), s=sf,
                          direction=(L.resume_here.d if L.resume_here else 0), sweep=self.fld.sweep)
        self._decision(t, "saved", f"path state: lane {'-' if L.lane is None else L.lane + 1}, point ({p[0]:.2f}, "
                       f"{p[1]:.2f}), s={sf:.2f}, dir {self.saved['direction']:+d}, sweep {self.fld.sweep}")
        return self._decide(t, pose)

    def _decide(self, t, pose):
        cfg, fld, p = self.cfg, self.fld, pose.xy
        L = self.legs[self.k]
        kos = self.zmap.keepouts()
        if L.kind == "lane":
            i, d = L.lane, L.resume_here.d
            LF, s_d, c_d = self._lane_sc(i, d, p)
            s_f = float(np.clip(fld.sc(p)[0], fld.lanes[i].s0, fld.lanes[i].s1))
            b = lane_bypass(fld, i, d, s_f, kos, False, cfg)
            if b is None:
                self._decision(t, "decide", "lane no longer blocked -> continue")
                return self._replan(t, p, Resume(i, s_f, d, fresh=False)) or self._hover(pose)
            self._decision(t, "decide", f"zone offset {b.zone_offset:+.2f} m -> {b.position} of image; {b.reason}",
                           position=b.position, side=b.side, case=b.kind)
            if b.kind in ("detour", "detour_end"):
                self.sides.append("RIGHT" if b.side > 0 else "LEFT")
                s_in, s_out = d * b.s_enter, d * b.s_exit
                self.bp = dict(i=i, d=d, LF=LF, side=b.side, c_off=b.c_off, s_enter=s_in, s_exit=s_out,
                               s_hold=min(s_d, s_in), b=b, end=(b.kind == "detour_end"))
                if b.kind == "detour_end":            # same report as the pre-planner gives
                    lst = self.blocked.setdefault(i, [])
                    why = "lane end inside the keep-out (flown on the detour line)"
                    if not any(e[3] == why for e in lst):
                        lst.append((i, b.s_enter, fld.lane_end_s(i, d), why))
                self._decision(t, "command", f"{'RIGHT' if b.side > 0 else 'LEFT'} shift: vy = "
                               f"{b.side * cfg.AVOID_VY_MS:+.2f} m/s for {abs(b.c_off - c_d):.2f} m "
                               f"(keep-out lateral extent + {cfg.DETOUR_EXTRA_M} m)")
                if s_d > s_in + 0.05 or abs(c_d) > 0.4:
                    self.bp["backup_to"] = LF.to_local(s_in, 0.0)
                    self._decision(t, "command", f"stopped {s_d - s_in:.2f} m past the safe shift point -> back up")
                    self._set(t, "BACKUP")
                    return self._st_backup(t, pose, False)
                self._set(t, "SHIFT")
                return self._st_shift(t, pose, False)
            if b.kind in ("truncate_end", "nofit"):
                prefix = []
                if s_d > d * b.s_stop + 0.05:
                    q = LF.to_local(d * b.s_stop, 0.0)
                    prefix.append(Leg("backup", np.array([p, q]), cfg.AVOID_VY_MS, i, None, None, "back up"))
                    p0 = q
                else:
                    p0 = p
                if b.kind == "nofit":
                    self.sides.append("SKIP")
                s_from = b.s_stop if prefix else s_f
                return self._replan(t, p0, Resume(i, s_from, d, fresh=False), prefix=prefix) or self._hover(pose)
        # non-lane leg (or anything else): re-route around the keep-out from a safe point
        prefix, p0 = [], p
        if any(G.point_in_convex(ko, p) for ko in kos):
            q = self._escape_point(p, L)
            if q is None:
                return self._abort(t, self.cfg.HOLD_MODE,"inside the keep-out and no safe way out")
            prefix.append(Leg("escape", np.array([p, q]), cfg.AVOID_VY_MS, L.lane, None, None, "leave the keep-out"))
            p0 = q
        self.sides.append("ROUTE")
        resume = L.resume_here or Resume(len(fld.lanes))
        return self._replan(t, p0, resume, first_kind=L.kind if L.kind in ("transit", "exit") else "connector",
                            prefix=prefix) or self._hover(pose)

    def _escape_point(self, p, L):
        kos = self.zmap.keepouts()
        a = L.pts[max(self.seg, 0)]
        back = G.unit(a - p) if np.linalg.norm(a - p) > 0.3 else -G.unit(L.pts[-1] - L.pts[0])
        dirs = [back] + [G.unit(p - G.centroid(ko)) for ko in kos]
        for dvec in dirs:
            for dist in np.arange(0.5, 8.01, 0.25):
                q = p + dvec * dist
                if all(G.signed_distance_convex(ko, q) > self.cfg.DETOUR_EXTRA_M * 0.5 for ko in kos):
                    return q
        return None

    # ---- flowchart motion states --------------------------------------------------------
    def _bp_timeout(self, t, dist, speed):
        return t - self.t_state > dist / speed * self.cfg.WP_TIMEOUT_FACTOR + self.cfg.WP_TIMEOUT_EXTRA_S

    def _st_backup(self, t, pose, changed):
        b, p = self.bp, pose.xy
        q = b["backup_to"]
        vel, dist = self._track(p, q, self.cfg.AVOID_VY_MS, p)
        if dist < 0.25 and pose.groundspeed < 0.5:
            self._set(t, "SHIFT")
            b["s_hold"] = b["LF"].to_sc(q)[0]
            return self._st_shift(t, pose, changed)
        if self._bp_timeout(t, 6.0, self.cfg.AVOID_VY_MS):
            return self._abort(t, self.cfg.HOLD_MODE,"timeout backing up")
        return self._cmd(vel, pose, "backup")

    def _redo(self, t, pose):
        """Zone map changed during the bypass: recompute from the saved stop point (step 5)."""
        cfg, b, p = self.cfg, self.bp, pose.xy
        LF = b["LF"]
        s_d, c_d = LF.to_sc(p)
        s_saved_f = b["d"] * b["s_hold"]
        nb = lane_bypass(self.fld, b["i"], b["d"], s_saved_f, self.zmap.keepouts(), False, cfg)
        if nb is None:
            return None
        if nb.kind in ("detour", "detour_end") and nb.side == b["side"]:
            b["end"] = nb.kind == "detour_end"
            b["s_exit"] = max(b["s_exit"], b["d"] * nb.s_exit)
            if abs(nb.c_off) > abs(b["c_off"]) + 0.05:
                self._decision(t, "redo", f"keep-out grew: shift further to c = {nb.c_off:+.2f} m (same side)")
                b["c_off"] = nb.c_off
                self._set(t, "SHIFT")
            return None
        # other side, truncated lane or no room: go back along our own (safe) track, then re-plan
        s_back = min(b["s_hold"], b["d"] * nb.s_enter if nb.kind in ("detour", "detour_end") else b["s_hold"])
        q1 = LF.to_local(s_back, c_d)
        q2 = LF.to_local(s_back, 0.0)
        prefix = [Leg("bypass_retreat", np.array([p, q1]), cfg.AVOID_VY_MS, b["i"], None, None, "retreat"),
                  Leg("bypass_return", np.array([q1, q2]), cfg.AVOID_VY_MS, b["i"], None, None, "back to lane")]
        self._decision(t, "redo", f"preferred side no longer fits ({nb.kind}: {nb.reason}) -> retreat and redo")
        self.bp = None
        return self._replan(t, q2, Resume(b["i"], b["d"] * s_back, b["d"], fresh=False), prefix=prefix) \
            or self._hover(pose)

    def _st_shift(self, t, pose, changed):
        cfg, b, p = self.cfg, self.bp, pose.xy
        if changed:
            r = self._redo(t, pose)
            if r is not None:
                return r
        LF = b["LF"]
        s_d, c_d = LF.to_sc(p)
        err = b["c_off"] - c_d
        if abs(err) < 0.15:
            self._decision(t, "shift", f"shift done at c = {c_d:+.2f} m (position feedback) -> move parallel")
            self._set(t, "PARALLEL")
            return self._st_parallel(t, pose, False)
        if self._bp_timeout(t, abs(err) + 1.0, cfg.AVOID_VY_MS):
            return self._abort(t, self.cfg.HOLD_MODE,"timeout during the bypass shift")
        if not self.fld.in_bypass(p, tol=0.3):
            return self._abort(t, self.cfg.HOLD_MODE,"bypass shift left the allowed fence inset")
        vy = math.copysign(cfg.AVOID_VY_MS * min(1.0, max(0.25, abs(err) / 0.8)), err)
        v_al = float(np.clip(1.0 * (b["s_hold"] - s_d), -0.4, 0.4))
        return self._cmd(vy * LF.n + v_al * LF.d, pose, f"shift vy={vy:+.2f}")

    def _st_parallel(self, t, pose, changed):
        cfg, b, p = self.cfg, self.bp, pose.xy
        LF = b["LF"]
        if changed:
            r = self._redo(t, pose)
            if r is not None:
                return r
            if self.state != "PARALLEL":
                return self._hover(pose)
        s_d, c_d = LF.to_sc(p)
        if not self.fld.in_bypass(LF.to_local(s_d + 1.0, b["c_off"]), tol=0.1):
            # step 7: the parallel move would cross the fence -> opposite side, redo from step 5
            self._decision(t, "fence", "parallel move would cross the fence -> opposite side")
            return self._redo_force_other(t, pose)
        s_end = b["d"] * self.fld.lane_end_s(b["i"], b["d"])
        if b.get("end") and s_d >= s_end - 0.3:
            self._decision(t, "cleared", "lane end reached on the detour line (zone covers the lane end)")
            self.bp = None
            return self._replan(t, p, Resume(b["i"] + 1, None)) or self._hover(pose)
        geom_clear = s_d >= b["s_exit"] and not b.get("end")
        ahead = self._seen_ahead(t, LF, s_d, b["c_off"])
        if geom_clear and not ahead:
            self._decision(t, "cleared", f"past the keep-out by >= {cfg.CLEAR_EXTRA_M} m and not seen ahead "
                           f"-> return to lane")
            self._set(t, "RETURN")
            return self._st_return(t, pose, False)
        if s_d >= s_end - 0.3:
            self._decision(t, "cleared", "reached the lane end beside the zone")
            self.bp = None
            return self._replan(t, p, Resume(b["i"] + 1, None)) or self._hover(pose)
        if self._bp_timeout(t, (b["s_exit"] - b["s_hold"]) + 6.0, cfg.DETOUR_SPEED_MS):
            return self._abort(t, self.cfg.HOLD_MODE,"timeout beside the red zone")
        v_cr = float(np.clip(1.2 * (b["c_off"] - c_d), -0.6, 0.6))
        return self._cmd(cfg.DETOUR_SPEED_MS * LF.d + v_cr * LF.n, pose,
                         "parallel" + (" (zone still seen ahead)" if geom_clear and ahead else ""))

    def _redo_force_other(self, t, pose):
        b = self.bp
        b["side"] = -b["side"]
        return self._redo(t, pose) or self._hover(pose)

    def _st_return(self, t, pose, changed):
        cfg, b, p = self.cfg, self.bp, pose.xy
        LF = b["LF"]
        s_d, c_d = LF.to_sc(p)
        if abs(c_d) < 0.15:
            s_f = float(np.clip(self.fld.sc(p)[0], self.fld.lanes[b["i"]].s0, self.fld.lanes[b["i"]].s1))
            self._decision(t, "return", f"back on lane {b['i'] + 1} at s = {s_f:.2f} -> continue the zigzag")
            self.bp = None
            return self._replan(t, p, Resume(b["i"], s_f, b["d"], fresh=False)) or self._hover(pose)
        if self._bp_timeout(t, abs(c_d) + 1.0, cfg.AVOID_VY_MS):
            return self._abort(t, self.cfg.HOLD_MODE,"timeout returning to the lane")
        vy = -math.copysign(cfg.AVOID_VY_MS * min(1.0, max(0.25, abs(c_d) / 0.8)), c_d)
        v_al = 0.3 if abs(c_d) > 0.5 else 0.0
        return self._cmd(vy * LF.n + v_al * LF.d, pose, f"return vy={vy:+.2f}")
