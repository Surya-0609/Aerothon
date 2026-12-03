"""
phases.py  --  SAE AeroTHON 2026, Team VaanYukthi
Phase base class and the simple phases of the final mission:

  START_HOVER  hover start_hover_s after take-off
  REGISTER     step 2: fly straight up to max_dist_m with YOLO on; a QR seen -> stop, hover, 8 sharp views =
               the reference QR (from the final QR mission's REGISTER)
  CORRIDOR     step 5: straight ahead dist_m at the current altitude (2 m after the green banner pass), heading
               held, banner detection OFF. The gimbal is already turned to -90 deg for SkyScan.
  CORNER4      step 10: route to fence corner 4 (inset by FENCE_BUFFER_M) around the mapped red zones at the
               zigzag altitude with red-zone detection on, then down to banner_alt_m (gimbal -45) for the blue
               banner, optionally turn to search_heading_deg.

A phase's step(dt) returns None to keep going, or its outcome string ("done", "registered", "failed: why" ...).
The mission loop (core.py) runs the safety gates before every step.
"""
import math
import time

import cv2
import numpy as np

import config as sky
import geo_utils as G
from banner_detector import AMBER, GREY
from path_planner import _route
from util import Abort, LoiterAbort, clamp, slew, wrap180


class Phase:
    NAME = "PHASE"

    def __init__(self, m):
        self.m, self.log = m, m.log
        self.state, self.t_state, self.note = "", time.time(), ""

    def set_state(self, new, reason):
        self.log.info(f"{self.NAME}: {self.state} -> {new}: {reason}")
        self.state, self.t_state = new, time.time()

    def elapsed(self):
        return time.time() - self.t_state

    def start(self):
        pass

    def step(self, dt):
        raise NotImplementedError

    # ---- what the safety gates in core.py check for this phase / state ----
    def uses_camera(self):
        """Camera frame freshness gate (hold when the newest frame is old)."""
        return False

    def uses_qr_vision(self):
        """QR vision result freshness gate."""
        return False

    def holds_for_gimbal(self):
        """Hold while the gimbal is not at the pitch this state needs."""
        return False

    def draw(self, frame):
        """Camera picture with this phase's overlay (QR boxes by default)."""
        img = frame.copy()
        o = self.m.out
        if o is not None and o.mode not in ("off", "") and time.time() - o.ts < 1.0:
            for b in o.boxes:
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(img, (x1, y1), (x2, y2), AMBER if o.mode == "scan" else GREY, 2)
        return img


def track(a, b, speed, p):
    """Velocity along segment a->b with cross-track correction and slow-down at b (skyscan avoidance._track)."""
    d = G.unit(b - a)
    if np.linalg.norm(b - a) < 1e-6:
        d = G.unit(b - p)
    rem = float((b - p) @ d)
    cross = (p - a) - ((p - a) @ d) * d
    v_al = float(np.clip(0.8 * rem, -0.5, speed))
    v_cr = -np.clip(1.2 * cross, -0.6, 0.6) if np.linalg.norm(cross) > 0 else 0 * d
    return v_al * d + v_cr, float(np.linalg.norm(b - p))


# =====================================================================
class StartHoverPhase(Phase):
    NAME = "START_HOVER"

    def start(self):
        self.set_state("HOVER", f"airborne at {self.m.drone.rel_alt:.1f} m")

    def step(self, dt):
        s = self.m.st.mission.start_hover_s
        self.m.zero()
        self.note = f"hover {self.elapsed():.1f} / {s} s"
        return "done" if self.elapsed() >= s else None


# =====================================================================
class RegisterPhase(Phase):
    """Step 2: straight ahead up to max_dist_m; a QR seen (seen_results YOLO results in a row) -> stop and
    hover; Registrar on the QR nearest the image centre until HM.REG_SHOTS sharp views -> reference QR."""
    NAME = "REGISTER"

    def start(self):
        m = self.m
        self.c = m.st.register
        m.gimbal_target(m.st.qr.gimbal_pitch_deg)
        self.x0, self.y0 = m.drone.lx, m.drone.ly
        self.seen = 0
        m.vision.set_mode("scan")
        self.set_state("MOVE", f"straight ahead up to {self.c.max_dist_m} m, looking for the QR")

    def uses_camera(self):
        return True

    def uses_qr_vision(self):
        return True

    def holds_for_gimbal(self):
        return True

    def moved(self):
        return math.hypot(self.m.drone.lx - self.x0, self.m.drone.ly - self.y0)

    def step(self, dt):
        m, c = self.m, self.c
        if self.state == "MOVE":
            o = m.out
            if m.new_out and o.mode == "scan":
                self.seen = self.seen + 1 if o.qrs else 0
            dist = self.moved()
            if self.seen >= c.seen_results:
                q = max(o.qrs, key=lambda r: r["conf"])
                m.zero()
                m.vision.set_mode("register")
                self.set_state("HOVER", f"QR seen at fwd {q['fwd']:+.2f} m, right {q['right']:+.2f} m after "
                                        f"{dist:.2f} m - hovering, taking the reference pictures")
                return None
            if dist >= c.max_dist_m:
                m.zero()
                m.vision.set_mode("register")
                self.set_state("HOVER", f"flew {dist:.2f} m, no QR seen - hovering, registering "
                                        f"(max {c.hover_timeout_s} s)")
                return None
            if self.elapsed() > c.move_timeout_s:
                return f"failed: move timeout {c.move_timeout_s} s at {dist:.2f} m"
            target = min(c.speed, max(0.1, 0.8 * (c.max_dist_m - dist)))
            m.send(slew(m.vx, target, c.accel * dt), 0.0)
            self.note = f"forward {dist:.2f} / {c.max_dist_m} m, looking for the QR"
            return None
        # HOVER
        m.zero()
        if m.vision.ref is not None:
            m.ref_saved("reference")
            m.vision.set_mode("off")
            return "registered"
        if self.elapsed() > c.hover_timeout_s:
            m.vision.set_mode("off")
            return f"failed: QR not registered in {c.hover_timeout_s} s"
        o = m.out
        self.note = (o.note if o is not None and o.note else "registering") + \
            f"  ({self.elapsed():.0f} / {c.hover_timeout_s} s)"
        return None


# =====================================================================
class CorridorPhase(Phase):
    """Step 5: straight ahead dist_m along the heading at the start, cross-track held, banner detection off."""
    NAME = "CORRIDOR"

    def start(self):
        m = self.m
        self.c = m.st.corridor
        d = m.drone
        self.x0, self.y0, self.h0 = d.lx, d.ly, math.radians(d.heading)
        # banner detection is off from here: YOLO (loaded since start-up) runs again, display only, so the GPU is
        # warm when the zigzag starts scanning for QRs
        m.vision.set_mode("idle")
        m.gimbal_target(m.st.qr.gimbal_pitch_deg)       # SkyScan next: give the gimbal time to turn down
        self.set_state("FORWARD", f"{self.c.dist_m} m straight ahead at {d.rel_alt:.1f} m, banner detection off")

    def step(self, dt):
        m, c, d = self.m, self.c, self.m.drone
        dn, de = d.lx - self.x0, d.ly - self.y0
        along = dn * math.cos(self.h0) + de * math.sin(self.h0)
        cross = -dn * math.sin(self.h0) + de * math.cos(self.h0)        # + = right of the line
        rem = c.dist_m - along
        if rem <= c.arrive_tol_m:
            m.zero()
            self.log.info(f"CORRIDOR: {along:.2f} m flown, {cross:+.2f} m off the line")
            return "done"
        if self.elapsed() > c.timeout_s:
            raise Abort(f"corridor timeout {c.timeout_s} s at {along:.2f} / {c.dist_m} m")
        vx_t = clamp(0.8 * rem, 0.1, c.speed)
        vy_t = clamp(-c.kp_cross * cross, -c.max_vy, c.max_vy)
        m.send(slew(m.vx, vx_t, c.accel * dt), slew(m.vy, vy_t, c.accel * dt), 0.0)
        self.note = f"corridor {along:.2f} / {c.dist_m} m, {cross:+.2f} m off the line"
        return None


# =====================================================================
class Corner4Phase(Phase):
    """Step 10: to fence corner `corner` (inset by FENCE_BUFFER_M + extra_inset_m) around the mapped red zones,
    at SEARCH_ALT_M with red-zone detection on; then down to banner_alt_m (gimbal to the banner pitch) and,
    if search_heading_deg >= 0, turn to it."""
    NAME = "CORNER4"

    def __init__(self, m, banner_pitch_deg):
        super().__init__(m)
        self.banner_pitch = banner_pitch_deg

    def start(self):
        m = self.m
        c = self.c = m.st.corner4
        fld = m.fld
        corners = fld.fence_input_order
        if c.corner > len(corners):
            raise Abort(f"corner4.corner = {c.corner}, but the fence has {len(corners)} corners")
        corner = corners[c.corner - 1]
        inset = G.inset_convex(fld.fence, sky.FENCE_BUFFER_M + c.extra_inset_m)
        if len(inset) < 3:
            raise Abort("fence inset for the corner point leaves nothing of the field")
        self.target = inset[int(np.argmin(np.linalg.norm(inset - corner, axis=1)))]
        m.vision.set_mode("off")
        m.gimbal_target(m.st.qr.gimbal_pitch_deg)       # red-zone detection looks straight down
        self.yaw0 = m.drone.heading
        self.map_ver = None
        self.plan()
        self.set_state("ROUTE", f"to fence corner {c.corner}: LOCAL ({self.target[0]:.1f}, {self.target[1]:.1f}), "
                                f"{len(self.pts) - 1} segment(s), {G.polyline_length(self.pts):.1f} m")

    def keepouts(self):
        return self.m.ctl.zmap.keepouts() if self.m.ctl is not None else []

    def plan(self):
        p = self.m.pose().xy
        route = _route(self.m.fld, p, self.target, self.keepouts(), sky)
        if route is None:
            raise LoiterAbort(f"no route to fence corner {self.c.corner} around the red zone")
        self.pts, self.seg = np.asarray(route, float), 0
        self.map_ver = self.m.ctl.zmap.version() if self.m.ctl is not None else None

    def uses_camera(self):
        return self.state == "ROUTE"

    def holds_for_gimbal(self):
        return self.state == "ROUTE"

    def step(self, dt):
        m, c = self.m, self.c
        if self.state == "ROUTE":
            m.update_redzones()
            m.redzone_guard()
            if m.ctl is not None and m.ctl.zmap.version() != self.map_ver:
                self.plan()
                self.log.info(f"CORNER4: zone map changed - re-routed, {len(self.pts) - 1} segment(s)")
            if self.elapsed() > c.timeout_s:
                raise LoiterAbort(f"timeout {c.timeout_s} s on the way to fence corner {c.corner}")
            pose = m.pose()
            a, b = self.pts[self.seg], self.pts[self.seg + 1]
            vel, dist = track(a, b, c.speed, pose.xy)
            last = self.seg + 1 == len(self.pts) - 1
            if not last and dist < 0.6:
                self.seg += 1
            elif last and dist < c.arrive_tol_m and m.groundspeed() < 0.5:
                m.zero()
                m.gimbal_target(self.banner_pitch)
                self.set_state("DESCEND", f"at fence corner {c.corner} ({dist:.2f} m) - down to {c.banner_alt_m} m "
                                          f"for the blue banner, gimbal to {self.banner_pitch} deg")
                return None
            vz_up = float(np.clip(0.8 * (sky.SEARCH_ALT_M - pose.z), -sky.CLIMB_RATE_MS, sky.CLIMB_RATE_MS))
            m.send_local(vel[0], vel[1], vz_up, self.yaw0)
            self.note = f"to corner {c.corner}: {G.polyline_length(np.vstack([pose.xy, self.pts[self.seg + 1:]])):.1f} m left"
            return None
        if self.state == "DESCEND":
            alt_err = m.drone.rel_alt - c.banner_alt_m
            if abs(alt_err) <= c.alt_tol_m:
                m.zero()
                if c.search_heading_deg < 0:
                    return "done"
                self.set_state("YAW", f"turning to heading {c.search_heading_deg} deg for the blue banner search")
                return None
            if self.elapsed() > c.descend_timeout_s:
                raise Abort(f"descend timeout {c.descend_timeout_s} s at {m.drone.rel_alt:.2f} m")
            vz = math.copysign(clamp(0.6 * abs(alt_err), 0.1, c.descend_speed), alt_err)    # + = down
            m.send(0.0, 0.0, vz)
            self.note = f"down {m.drone.rel_alt:.2f} -> {c.banner_alt_m} m"
            return None
        # YAW
        err = wrap180(c.search_heading_deg - m.drone.heading)
        if abs(err) <= c.yaw_tol_deg:
            m.zero()
            return "done"
        if self.elapsed() > c.yaw_timeout_s:
            raise Abort(f"yaw timeout {c.yaw_timeout_s} s (heading {m.drone.heading:.0f} deg)")
        m.send_local(0.0, 0.0, 0.0, c.search_heading_deg)
        self.note = f"turning: {err:+.0f} deg to go"
        return None
