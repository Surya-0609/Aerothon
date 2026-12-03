"""
sim_test.py  --  synthetic-camera test harness (no drone, no camera needed).

    python sim_test.py                 # everything: unit tests, grid + edge cases, fake-MAVLink flight
    python sim_test.py --unit          # pixel -> ground unit tests only
    python sim_test.py --cases         # headless state-machine runs only (grid + edge cases)
    python sim_test.py --case lane1_centre --plot     # one case, save its overlay figure
    python sim_test.py --mavlink       # full fly_mission.py run against the fake ArduCopter
    python sim_test.py --fake-vehicle --port 5763    # just run the fake ArduCopter (then fly_mission.py)

Headless runs: a simple drone model (accel-limited velocity tracking, optional GPS drift, tilt from
acceleration) executes the controller's velocity commands. The synthetic camera renders the
distorted image a real A8 mini would see (real calibration, scaled to PROCESS_WIDTH_PX) from the
TRUE pose at capture time; the detector gets the frame VIDEO_LATENCY_S later together with the
pose buffer of MEASURED poses, exactly like fly_mission.py.
For every run it asserts: the true track never comes closer than REDZONE_SAFETY_MARGIN_M to the
true red + border, never leaves the fence while searching, every lane is covered unless reported
blocked, and the mission ends in RTL.
"""
import argparse
import copy
import math
import os
import socket
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config as config_module          # noqa: E402
import geo_utils as G                    # noqa: E402
from avoidance import Command, MissionController   # noqa: E402
from camera import Camera, Pose, PoseBuffer, SyntheticCamera   # noqa: E402
from path_planner import (Field, coverage_from_footprints, out_path, plot_plan,   # noqa: E402
                          qr_test_points, PlanResult)
from redzone import RedZoneDetector      # noqa: E402

CLEARANCE_TOL_M = 0.05                   # numeric slack on the clearance assertion
SIM_FPS = 10.0


REFERENCE_FIELD = dict(FENCE_INPUT="LOCAL", FENCE_LOCAL_M=[(0.0, 30.0), (40.0, 30.0), (40.0, 0.0), (0.0, 0.0)],
                       HOME_LOCAL_M=(-15.0, 15.0), FIELD_X_HEADING_DEG=0.0, START_EDGE="auto")


def make_cfg(reference=True, **over):
    """Copy of config.py as a namespace, with overrides (re-derives the metre values).
    reference=False keeps config.py's own field (the fake-MAVLink flights fly that one)."""
    d = {k: getattr(config_module, k) for k in dir(config_module) if k.isupper()}
    if reference:
        d.update(REFERENCE_FIELD)        # the case positions below are written for this field, whatever config.py holds
    d.update(over)
    if "START_CORNER" in over:
        d["SWEEP_DIRECTION"] = "L->R" if over["START_CORNER"] == "LEFT" else "R->L"
    d["RED_ZONE_SIZE_M"] = d["RED_ZONE_SIZE_FT"] * config_module.FT_TO_M
    d["RED_BORDER_M"] = d["RED_BORDER_FT"] * config_module.FT_TO_M
    d["CALIBRATION_DIR"] = os.path.join(HERE, d["CALIBRATION_DIR"])
    d["OUTPUT_DIR"] = os.path.join(HERE, config_module.OUTPUT_DIR)
    return types.SimpleNamespace(**d)


# =====================================================================================
# Drone model
# =====================================================================================
class DroneModel:
    G0 = 9.81

    def __init__(self, cfg, fld, z0, rng, gps_drift=0.0, tau=0.35, amax=2.5):
        self.cfg, self.fld, self.rng = cfg, fld, rng
        self.p = fld.home.copy()
        self.v = np.zeros(2)
        self.z, self.vz = z0, 0.0
        self.yaw = math.radians(fld.yaw_deg)
        self.yaw_target = self.yaw
        self.tau, self.amax = tau, amax
        self.cmd, self.cmd_t = Command(yaw_deg=fld.yaw_deg), -1e9
        self.mode = "GUIDED"
        self.acc = np.zeros(2)
        self.drift = gps_drift
        self.bias = np.zeros(2)
        self.rtl_start = None

    def command(self, cmd, t):
        self.cmd, self.cmd_t = cmd, t
        self.yaw_target = math.radians(cmd.yaw_deg)

    def step(self, dt, t):
        vz_t = 0.0
        if self.mode == "GUIDED":
            fresh = t - self.cmd_t < 3.0             # ArduPilot stops if velocity commands stop
            v_t = np.array([self.cmd.vx, self.cmd.vy]) if fresh else np.zeros(2)
            vz_t = self.cmd.vz if fresh else 0.0
        elif self.mode in ("LOITER", "POSHOLD"):
            v_t = np.zeros(2)
        else:                                         # RTL: climb to 15 m, straight home at 2 m/s
            if self.rtl_start is None:
                self.rtl_start = self.p.copy()
            to = self.fld.home - self.p
            if self.z < 14.5:
                v_t, vz_t = np.zeros(2), 1.5
            else:
                v_t = G.unit(to) * min(2.0, np.linalg.norm(to))
        a = (v_t - self.v) / self.tau
        n = np.linalg.norm(a)
        if n > self.amax:
            a *= self.amax / n
        self.acc = a
        self.v += a * dt
        self.p += self.v * dt
        self.vz += np.clip((vz_t - self.vz) / 0.4, -2, 2) * dt
        self.z += self.vz * dt
        dy = (self.yaw_target - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += np.clip(dy, -math.radians(45) * dt, math.radians(45) * dt)
        if self.drift > 0:
            self.bias += self.rng.normal(0, self.drift * 0.1, 2) * math.sqrt(dt) - 0.02 * self.bias * dt
            self.bias = np.clip(self.bias, -self.drift, self.drift)

    def _att(self):
        ne = self.fld.frame.local_vec_to_ned(self.acc)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        a_fwd = ne[0] * c + ne[1] * s
        a_right = -ne[0] * s + ne[1] * c
        return math.atan2(a_right, self.G0), -math.atan2(a_fwd, self.G0)

    def true_pose(self, t):
        roll, pitch = self._att()
        return Pose(t, self.p[0], self.p[1], self.z, roll, pitch, self.yaw, self.v[0], self.v[1])

    def measured_pose(self, t):
        roll, pitch = self._att()
        q = self.p + self.bias
        return Pose(t, q[0], q[1], self.z, roll, pitch, self.yaw, self.v[0], self.v[1])


# =====================================================================================
# One headless run
# =====================================================================================
def true_zone_polys(cfg, zones):
    reds, outers = [], []
    for z in zones:
        sq = G.square_polygon((z["x"], z["y"]), cfg.RED_ZONE_SIZE_M, math.radians(z.get("rotation_deg", 0.0)))
        reds.append(sq)
        outers.append(G.expand_convex(sq, cfg.RED_BORDER_M, 5.0) if cfg.RED_BORDER_M > 0 else sq)
    return reds, outers


def run_case(case, plot=False, verbose=False, max_t=900.0):
    t_wall = time.time()
    cfg = make_cfg(PROCESS_WIDTH_PX=640, **case.get("cfg", {}))
    cam_full = Camera.load(cfg.CALIBRATION_DIR)
    fld = Field(cfg, cam_full)
    zones = case.get("zones", [])
    reds, outers_true = true_zone_polys(cfg, zones)
    rng = np.random.default_rng(case.get("seed", 7))
    det = RedZoneDetector(cfg, cam_full, fld.frame)
    det.set_fence(fld.fence)
    scene = SyntheticCamera(det.cam, fld.frame, zones, cfg.RED_ZONE_SIZE_M, cfg.RED_BORDER_M,
                            cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_STABILIZED, distractors=case.get("distractors", ()),
                            seed=case.get("seed", 7), red_bgr=case.get("red_bgr", (0, 0, 255)),
                            extent=(min(-40, fld.home[0] - 30), 100, min(-30, fld.home[1] - 30), 70))
    logs = []
    ctl = MissionController(cfg, fld, log_fn=(print if verbose else logs.append))
    model = DroneModel(cfg, fld, cfg.TAKEOFF_ALT_M, rng, gps_drift=case.get("gps_drift", 0.0))
    poses = PoseBuffer(1.0)
    dt, ctl_dt, frame_dt = 0.05, 1.0 / cfg.CONTROL_RATE_HZ, 1.0 / SIM_FPS
    lat = cfg.VIDEO_LATENCY_S
    t, next_ctl, next_cap = 0.0, 0.0, 0.0
    in_flight = []                # (t_capture, image, true_pose)
    track, footprints, states = [], [], []
    search_started = search_ended = None
    glare_states = case.get("glare_states", ())
    cam_drop = case.get("camera_drop", None)     # (t0, t1) in s, or ("leg", kind): from entering that leg on
    drop_seen = False
    result = "TIMEOUT"
    while t < max_t:
        mp = model.measured_pose(t)
        poses.add(mp)
        # camera capture + delayed delivery
        if t >= next_cap - 1e-9:
            next_cap += frame_dt
            if cam_drop is not None and cam_drop[0] == "leg":
                dropped = drop_seen or (ctl.k < len(ctl.legs) and ctl.legs[ctl.k].kind == cam_drop[1])
            else:
                dropped = cam_drop is not None and cam_drop[0] <= t <= cam_drop[1]
            drop_seen |= dropped
            if not dropped:
                tp = model.true_pose(t)
                scene.glare = [(0, 1e9, z["x"], z["y"], cfg.RED_ZONE_SIZE_M) for z in zones] \
                    if ctl.state in glare_states else []
                img = scene.render(tp, t=t, rng=rng)
                in_flight.append((t, img, tp))
        while in_flight and in_flight[0][0] + lat <= t + 1e-9:
            tc, img, tp = in_flight.pop(0)
            pose_c = poses.at(tc)
            dets, _, _, fp = det.detect(img, pose_c)
            ctl.on_frame(t, pose_c, dets, fp)
            footprints.append(det.cam.ground_footprint(tp, fld.frame, cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_STABILIZED,
                                                       fraction=cfg.CAMERA_USABLE_FRACTION))
        if t >= next_ctl - 1e-9 and model.mode == "GUIDED":
            next_ctl += ctl_dt
            cmd = ctl.step(t, mp)
            if cmd.mode:
                model.mode = cmd.mode
            else:
                model.command(cmd, t)
            if ctl.state == "ABORT":
                result = "ABORT: " + str(ctl.abort_reason)
        if search_started is None and ctl.state != "CLIMB" and ctl.k < len(ctl.legs) and \
                ctl.legs[ctl.k].kind in ("lane", "bypass_shift", "bypass_parallel", "bypass_return"):
            search_started = t
        if search_ended is None and ctl.state == "DONE":
            search_ended = t
            result = "RTL"
        model.step(dt, t)
        track.append((t, model.p[0], model.p[1], model.z, ctl.state))
        if model.mode == "RTL" and np.linalg.norm(model.p - fld.home) < 0.5:
            break
        if model.mode in ("LOITER", "POSHOLD"):
            break
        t += dt
    if cam_drop is not None and not drop_seen:
        result = "NO CAMERA DROP (test did not exercise its scenario)"
    # ---- metrics ------------------------------------------------------------------------
    trk = np.array([(r[1], r[2]) for r in track])
    tt = np.array([r[0] for r in track])
    clear = min((float(np.min(G.signed_distance_convex(o, trk))) for o in outers_true), default=float("inf"))
    in_search = (tt >= (search_started or 0)) & (tt <= (search_ended or tt[-1]))
    inside = G.point_in_convex(fld.fence, trk[in_search]) if in_search.any() else np.array([True])
    fence_ok = bool(inside.all())
    min_fence = float(np.min(-G.signed_distance_convex(fld.fence, trk[in_search]))) if in_search.any() else 0.0
    P = qr_test_points(fld, outers_true)
    covered = coverage_from_footprints(footprints, P, cfg.QR_SIZE_M / 2)
    cov_raw = 100.0 * covered.mean()
    # ground that CAN be seen at all from where the drone may fly (inset minus the true keep-out)
    obs = observable_points(fld, cfg, P, outers_true)
    cov = 100.0 * covered[obs].mean() if obs.any() else 100.0
    lane_cov, lanes_ok = [], True
    for L in fld.lanes:
        half = max(fld.lane_spacing, 2.0) / 2
        cw = (P - fld.origin) @ fld.w
        sel = (np.abs(cw - L.c) <= half) & obs
        lc = 100.0 * covered[sel].mean() if sel.any() else 100.0
        lane_cov.append(lc)
        if lc < cfg.COVERAGE_MIN_PCT and L.idx not in ctl.blocked:
            lanes_ok = False
    blocked = sorted(ctl.blocked)
    skipped = any("neither side" in e[3] for v in ctl.blocked.values() for e in v)
    expect_blocked = case.get("expect_blocked", False)
    checks = {
        "clearance": clear >= cfg.REDZONE_SAFETY_MARGIN_M - CLEARANCE_TOL_M,
        "fence": fence_ok,
        "lanes": lanes_ok,
        "coverage": cov >= cfg.COVERAGE_MIN_PCT or skipped,
        "end": result.startswith(case.get("expect_result", "RTL")),
        "skip_as_expected": skipped == expect_blocked,
    }
    if case.get("safety_only") or case.get("expect_result", "RTL") != "RTL":
        checks.pop("lanes")
        checks.pop("coverage")
    if "expect_side" in case:
        checks["side"] = bool(ctl.sides) and ctl.sides[0].startswith(case["expect_side"])
    if "must_see" in case:
        q = np.array(case["must_see"], float)
        checks["qr_seen"] = bool(coverage_from_footprints(footprints, q, cfg.QR_SIZE_M / 2).all())
    if "expect_zones" in case:
        checks["zones_mapped"] = len(ctl.zmap.zones) == case["expect_zones"]
    if case.get("expect_no_stop"):
        checks["no_stop"] = ctl.n_stops == 0
    out = dict(name=case["name"], result=result, side=",".join(ctl.sides) or "-", stops=ctl.n_stops,
               clearance=clear, fence_min=min_fence, coverage=cov, coverage_raw=cov_raw, lane_cov=lane_cov, blocked=[b + 1 for b in blocked],
               time=(search_ended or t), wall=time.time() - t_wall, checks=checks, ok=all(checks.values()),
               zones_found=len(ctl.zmap.zones), decisions=ctl.decisions, notes=ctl.notes)
    if plot:
        fname = out_path(cfg, f"sim_{case['name']}.png")
        res = PlanResult(ctl.base_plan.legs, exit_pt=ctl.exit_pt)
        plot_plan(fld, res, cfg, fname, zones_outer=ctl.zmap.outers(), keepouts=ctl.zmap.keepouts(),
                  track=trk, true_zones=outers_true,
                  title=f"{case['name']}: {result}, clearance {clear:.2f} m, coverage {cov:.1f} %")
        out["figure"] = fname
    return out


def observable_points(fld, cfg, P, outers_true):
    """A QR point is observable if some allowed drone position (inside the inset fence, outside the
    true keep-out) has it inside the usable footprint (constant yaw, SEARCH_ALT_M)."""
    lo, hi = fld.inset.min(axis=0), fld.inset.max(axis=0)
    xs, ys = np.arange(lo[0], hi[0] + 0.01, 0.5), np.arange(lo[1], hi[1] + 0.01, 0.5)
    Q = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    Q = Q[G.point_in_convex(fld.inset, Q, tol=1e-6)]
    for o in outers_true:
        Q = Q[G.signed_distance_convex(o, Q) >= cfg.REDZONE_SAFETY_MARGIN_M]
    _, eff_across, eff_along = fld.cam.lane_spacing(cfg.SEARCH_ALT_M, cfg.CAMERA_USABLE_FRACTION, cfg.QR_SIZE_M, 0.0)
    pa, pc = P @ fld.u, P @ fld.rb
    qa, qc = Q @ fld.u, Q @ fld.rb
    ok = np.zeros(len(P), bool)
    for k in range(0, len(P), 500):
        da = np.abs(pa[k:k + 500, None] - qa[None, :]) <= eff_along / 2
        dc = np.abs(pc[k:k + 500, None] - qc[None, :]) <= eff_across / 2
        ok[k:k + 500] = np.any(da & dc, axis=1)
    return ok


# =====================================================================================
# Test cases
# =====================================================================================
ALT_OVERRIDE = None


def _with_alt(cases):
    if ALT_OVERRIDE:
        for c in cases:
            c.setdefault("cfg", {})["SEARCH_ALT_M"] = ALT_OVERRIDE
    return cases


def edge_cases():
    narrow = dict(FENCE_LOCAL_M=[(0, 0), (40, 0), (40, 12), (0, 12)], HOME_LOCAL_M=(-15.0, 6.0))
    C = []
    add = lambda name, **kw: C.append(dict(name=name, **kw))
    # lanes: L1 y=22.53 (north), L2 y=15 (south), L3 y=7.47 (north); lanes x = 3..37
    # CENTRE + L->R = LEFT bypass; it fits inside BYPASS_FENCE_BUFFER_M, so the strip between the zone and the
    # west fence is seen: QR codes placed there must be seen
    add("lane1_centre", zones=[dict(x=20, y=22.5)], expect_side="LEFT", must_see=[(20, 28.5), (18, 27.0), (22, 29.0)])
    add("lane1_centre_tight_fence", zones=[dict(x=20, y=22.5)], cfg=dict(BYPASS_FENCE_BUFFER_M=3.0),
        expect_side="RIGHT")                                     # with a 3 m bypass limit the left no longer fits
    add("zone_on_direct_rtl_line", zones=[dict(x=20, y=10.5, rotation_deg=20)])
    add("last_lane_centre", zones=[dict(x=20, y=7.5, rotation_deg=5)])
    add("start_of_first_lane", zones=[dict(x=5, y=22.5)])
    add("first_lane_start_sliver", zones=[dict(x=7.5, y=21.0, rotation_deg=45)])
    add("lane1_end", zones=[dict(x=36, y=22.5)])
    add("lane_turn_north", zones=[dict(x=37.5, y=18.7, rotation_deg=20)])
    add("lane_turn_south", zones=[dict(x=2.0, y=11.2)])
    add("near_west_fence", zones=[dict(x=20, y=27.0)], expect_side="RIGHT")
    add("near_east_fence", zones=[dict(x=20, y=3.0)])
    add("neither_side_fits", zones=[dict(x=20, y=6.0)], cfg=narrow, expect_blocked=True)
    add("straddle_lanes_1_2", zones=[dict(x=20, y=18.75)])
    add("straddle_lanes_2_3", zones=[dict(x=26, y=11.2, rotation_deg=30)])
    add("partly_outside_west", zones=[dict(x=20, y=30.5)])
    add("partly_outside_north", zones=[dict(x=39.0, y=15.0, rotation_deg=15)])
    add("under_exit_rtl_line", zones=[dict(x=1.0, y=15.0)])
    add("corner_first_sight_45", zones=[dict(x=24, y=20.5, rotation_deg=45)])
    add("false_red_objects", zones=[dict(x=28, y=10)],
        distractors=[dict(x=12, y=22.5, w=0.5, h=0.6, bgr=(20, 20, 220)),          # red shirt on lane 1
                     dict(x=30, y=16.0, w=0.4, h=0.9, bgr=(30, 30, 200)),          # red bag on lane 2
                     dict(x=20, y=34.0, w=4.5, h=1.8, bgr=(10, 10, 230)),          # red car outside the fence
                     dict(x=-8, y=12.0, w=1.0, h=0.5, bgr=(0, 0, 255))],           # red cooler near HOME
        expect_zones=1)
    add("glare_mid_bypass", zones=[dict(x=20, y=22.5)], glare_states=("SHIFT", "PARALLEL", "RETURN"))
    add("detour_toward_unsearched_lane", zones=[dict(x=20, y=19.5)])
    add("detection_during_detour", zones=[dict(x=20, y=22.5, rotation_deg=35)])
    # a red 1.6 m tarp looks like the corner of the zone from the frame edge: it is (safely) mapped as a
    # second zone, the detour goes around both -> only safety is asserted, coverage loss is reported
    add("false_square_tarp_near_zone", zones=[dict(x=20, y=22.5, rotation_deg=35)],
        distractors=[dict(x=27.5, y=15.6, w=1.6, h=1.6, rotation_deg=10, bgr=(0, 0, 235))], safety_only=True)
    add("shadow_red", zones=[dict(x=16, y=15)], red_bgr=(35, 30, 150))
    add("sunlit_washed_red", zones=[dict(x=16, y=15)], red_bgr=(95, 90, 255))
    add("gps_drift_0p5m", zones=[dict(x=22, y=21)], gps_drift=0.5)
    add("tilted_unstabilised_gimbal", zones=[dict(x=22, y=16)], cfg=dict(GIMBAL_STABILIZED=False))
    add("sweep_R_to_L_centre", zones=[dict(x=20, y=15.0)], cfg=dict(START_CORNER="RIGHT"), expect_side="RIGHT")
    add("field_rotated_30deg", zones=[dict(x=20, y=15)], cfg=dict(FIELD_X_HEADING_DEG=30.0))
    add("camera_dropout_3s", zones=[dict(x=30, y=8)], camera_drop=(60.0, 63.0))
    add("camera_lost_on_lane", zones=[], camera_drop=(60.0, 900.0), expect_result="ABORT")
    add("camera_lost_on_exit_leg", zones=[], camera_drop=("leg", "exit"), cfg=dict(RETURN_VIA_SAFE_EXIT=True))
    add("no_zone", zones=[])
    return _with_alt(C)


def grid_cases():
    rng = np.random.default_rng(42)
    C = []
    for x in (4, 10, 16, 22, 28, 34, 38):
        for y in (2, 7.5, 11, 15, 19, 22.5, 28):
            C.append(dict(name=f"grid_x{x}_y{y}", zones=[dict(x=x, y=y, rotation_deg=float(rng.uniform(0, 90)))],
                          seed=int(rng.integers(1000))))
    return _with_alt(C)


# =====================================================================================
# Unit tests: pixel -> ground
# =====================================================================================
def unit_tests():
    print("\n== pixel -> ground unit tests (1920x1080, real calibration incl. distortion) ==")
    cfg = make_cfg(PROCESS_WIDTH_PX=1920)
    cam = Camera.load(cfg.CALIBRATION_DIR)
    fld = Field(cfg, cam)
    S = cfg.RED_ZONE_SIZE_M
    rows, ok_all = [], True
    tests = [
        ("nadir centre", dict(x=20, y=15, rotation_deg=0), Pose(0, 20, 15, 10, 0, 0, 0), True),
        ("offset + rotated 25", dict(x=23, y=11, rotation_deg=25), Pose(0, 20, 15, 10, 0, 0, 0), True),
        ("yaw 30 deg", dict(x=18, y=17, rotation_deg=10), Pose(0, 20, 15, 10, 0, 0, math.radians(30)), True),
        ("12 m AGL corner of image", dict(x=26.0, y=10.5, rotation_deg=40), Pose(0, 20, 15, 12, 0, 0, 0), True),
        ("tilt r5 p-4, unstabilised", dict(x=21, y=13, rotation_deg=15),
         Pose(0, 20, 15, 10, math.radians(5), math.radians(-4), math.radians(10)), False),
        ("8 m AGL", dict(x=21.5, y=15.5, rotation_deg=60), Pose(0, 20, 15, 8, 0, 0, 0), True),
    ]
    for name, z, pose, stab in tests:
        c = make_cfg(PROCESS_WIDTH_PX=1920, GIMBAL_STABILIZED=stab)
        det = RedZoneDetector(c, cam, fld.frame)
        det.set_fence(fld.fence)
        sc = SyntheticCamera(det.cam, fld.frame, [z], S, c.RED_BORDER_M, c.GIMBAL_PITCH_DEG, stab)
        img = sc.render(pose, rng=np.random.default_rng(0))
        dets, _, _, _ = det.detect(img, pose)
        acc = [d for d in dets if d.accepted]
        true_sq = G.square_polygon((z["x"], z["y"]), S, math.radians(z["rotation_deg"]))
        if not acc:
            rows.append((name, "NOT DETECTED", float("nan"), float("nan")))
            ok_all = False
            continue
        d = acc[0]
        err_c = float(np.linalg.norm(d.center - np.array([z["x"], z["y"]])))
        err_k = max(float(np.min(np.linalg.norm(d.fit - q, axis=1))) for q in true_sq)
        ok = err_c < 0.3 and err_k < 0.3
        ok_all &= ok
        rows.append((name, d.reason + (" OK" if ok else " FAIL"), err_c, err_k))
    # partial view: the square must still be recovered (known-size fit) within 0.3 m
    pose = Pose(0, 20, 15, 10, 0, 0, 0)
    for name, z in (("partial: top edge", dict(x=25.2, y=15.5, rotation_deg=0)),
                    ("partial: right edge", dict(x=21, y=6.6, rotation_deg=0)),
                    ("partial: 45 deg corner", dict(x=26.2, y=15, rotation_deg=45))):
        det = RedZoneDetector(cfg, cam, fld.frame)
        det.set_fence(fld.fence)
        sc = SyntheticCamera(det.cam, fld.frame, [z], S, cfg.RED_BORDER_M, cfg.GIMBAL_PITCH_DEG, True)
        dets, _, _, _ = det.detect(sc.render(pose, rng=np.random.default_rng(0)), pose)
        acc = [d for d in dets if d.accepted]
        true_sq = G.square_polygon((z["x"], z["y"]), S, math.radians(z["rotation_deg"]))
        if not acc:
            rows.append((name, "NOT DETECTED", float("nan"), float("nan")))
            ok_all = False
            continue
        d = acc[0]
        # conservative fit: must contain the true square (within 0.3 m) and centre within 0.3 m
        contain = float(max(max(0.0, G.signed_distance_convex(d.fit, q)) for q in true_sq))
        err_c = float(np.linalg.norm(d.center - np.array([z["x"], z["y"]])))
        ok = d.partial and contain < 0.3 and err_c < 0.3
        ok_all &= ok
        rows.append((name, f"{d.reason}{' OK' if ok else ' FAIL'}", err_c, contain))
    # pose buffer + latency
    pb = PoseBuffer(1.0)
    for k in range(30):
        pb.add(Pose(k * 0.05, k * 0.06, 0, 10, 0, 0, 0))
    q = pb.at(1.4 - 0.2)
    ok = abs(q.t - 1.2) < 0.03 and len(pb.t) <= 21
    ok_all &= ok
    rows.append(("pose buffer closest-in-time", "OK" if ok else "FAIL", abs(q.t - 1.2), 0.0))
    # controller abort rules (no camera needed)
    from redzone import Zone
    for name, setup, expect in (
            ("abort: too close to the zone", "zone", "red zone"),
            ("abort: beyond max distance", "far", "MAX_DISTANCE"),
            ("abort: above max altitude", "high", "MAX_ALT"),
            ("abort: waypoint timeout", "stuck", "timeout")):
        ctl = MissionController(cfg, fld, log_fn=lambda *_: None)
        p = Pose(0, fld.home[0], fld.home[1], cfg.SEARCH_ALT_M, 0, 0, 0)
        ctl.step(0.0, p)                                  # CLIMB -> FOLLOW
        if setup == "zone":
            z = Zone(1, footprint=G.square_polygon((p.x + 2.2, p.y), S, 0.0))
            ctl.zmap.zones.append(z)
            cmd = ctl.step(0.1, p)
        elif setup == "far":
            cmd = ctl.step(0.1, Pose(0.1, 200, 0, cfg.SEARCH_ALT_M, 0, 0, 0))
        elif setup == "high":
            cmd = ctl.step(0.1, Pose(0.1, p.x, p.y, cfg.MAX_ALT_M + 1, 0, 0, 0))
        else:
            ctl.step(0.1, p)
            ctl.on_frame(9999.9, p, [], None)             # camera fine, drone simply never arrives
            cmd = ctl.step(10000.0, p)
        ok = ctl.state == "ABORT" and cmd.mode == cfg.HOLD_MODE and expect in (ctl.abort_reason or "")
        ok_all &= ok
        rows.append((name, (f"{cfg.HOLD_MODE} OK" if ok else f"FAIL {ctl.abort_reason}")[:16], 0.0, 0.0))
    print(f"  {'test':32s} {'result':16s} {'centre err m':>12s} {'corner err m':>12s}")
    for r in rows:
        print(f"  {r[0]:32s} {r[1]:16s} {r[2]:12.3f} {r[3]:12.3f}")
    print(f"UNIT TESTS: {'PASSED' if ok_all else 'FAILED'}")
    return ok_all


# =====================================================================================
# Batch + report
# =====================================================================================
def _run(case):
    try:
        return run_case(case)
    except Exception as e:                       # report crashes as failures, do not hide them
        import traceback
        return dict(name=case["name"], result=f"CRASH {type(e).__name__}: {e}", side="-", stops=0,
                    clearance=float("nan"), fence_min=float("nan"), coverage=0.0, lane_cov=[], blocked=[],
                    time=0.0, wall=0.0, checks={"crash": False}, ok=False, zones_found=0, decisions=[],
                    notes=[traceback.format_exc()])


def run_batch(cases, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_run, cases))
    return res


def print_table(res, title):
    print(f"\n== {title} ==")
    print(f"  {'case':32s} {'result':8s} {'side':14s} {'stops':>5s} {'clear_m':>8s} {'fence_m':>8s} "
          f"{'cov_%':>6s} {'raw_%':>6s} {'blocked':>8s} {'time_s':>7s}  checks")
    for r in res:
        bad = [k for k, v in r["checks"].items() if not v]
        print(f"  {r['name']:32s} {r['result'][:8]:8s} {r['side'][:14]:14s} {r['stops']:5d} {r['clearance']:8.2f} "
              f"{r['fence_min']:8.2f} {r['coverage']:6.1f} {r.get('coverage_raw', 0.0):6.1f} "
              f"{str(r['blocked'] or '-'):>8s} {r['time']:7.1f}  "
              + ("PASS" if r["ok"] else "FAIL " + ",".join(bad)))
        if r["result"].startswith(("CRASH", "ABORT", "TIMEOUT")):
            print("      " + r["result"])
            for n in r["notes"][-1:]:
                print("      " + n.replace("\n", "\n      ")[-1500:])
    n_ok = sum(r["ok"] for r in res)
    print(f"  {n_ok}/{len(res)} passed")
    return n_ok == len(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--case")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--mavlink", action="store_true")
    ap.add_argument("--fake-vehicle", action="store_true")
    ap.add_argument("--port", type=int, default=5763)
    ap.add_argument("--search-alt", type=float, help="override SEARCH_ALT_M for the headless runs")
    args = ap.parse_args()
    if args.search_alt:
        global ALT_OVERRIDE
        ALT_OVERRIDE = args.search_alt
    if args.fake_vehicle:
        return fake_vehicle_main(args.port)
    if args.case:
        cases = {c["name"]: c for c in edge_cases() + grid_cases()}
        r = run_case(cases[args.case], plot=True, verbose=args.verbose)
        print_table([r], "single case")
        for d in r["decisions"]:
            if d["kind"] not in ("map",) or "CONFIRMED" in d["text"]:
                print(f"   {d['t']:7.2f} {d['state']:9s} {d['kind']:9s} {d['text']}")
        print("figure:", r.get("figure"))
        return
    everything = not (args.unit or args.cases or args.mavlink)
    ok = True
    if args.unit or everything:
        ok &= unit_tests()
    if args.cases or everything:
        t0 = time.time()
        edge = run_batch(edge_cases())
        ok &= print_table(edge, "edge cases")
        grid = run_batch(grid_cases())
        ok &= print_table(grid, "grid of zone positions")
        allr = edge + grid
        worst = sorted([r for r in allr if np.isfinite(r["clearance"])], key=lambda r: r["clearance"])[:3]
        worst += [r for r in allr if not r["ok"] and r not in worst][:5]
        cases = {c["name"]: c for c in edge_cases() + grid_cases()}
        for r in worst:
            rr = run_case(cases[r["name"]], plot=True)
            print(f"  overlay figure: {rr['figure']}  (clearance {rr['clearance']:.2f} m)")
        print(f"  batch wall time {time.time() - t0:.0f} s")
    if args.mavlink or everything:
        ok &= mavlink_tests()
    print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
    sys.exit(0 if ok else 1)


# =====================================================================================
# Fake ArduCopter over MAVLink (no SITL on this PC). Independent NED physics and lat/lon maths,
# so frame / sign mistakes in fly_mission.py show up as a wrong track.
# =====================================================================================
class FakeArduCopter:
    MODES = {"STABILIZE": 0, "ALT_HOLD": 2, "AUTO": 3, "GUIDED": 4, "LOITER": 5, "RTL": 6, "LAND": 9,
             "POSHOLD": 16}
    R = 6378137.0

    def __init__(self, port, home_lat, home_lon, events=None, params=None):
        from pymavlink import mavutil
        self.L = mavutil.mavlink
        self.conn = mavutil.mavlink_connection(f"tcpin:127.0.0.1:{port}", source_system=1, source_component=1)
        self.home = (home_lat, home_lon)
        self.events = dict(events or {})
        self.params = {"FS_THR_ENABLE": 1, "FS_GCS_ENABLE": 1, "BATT_FS_LOW_ACT": 2, "FENCE_ENABLE": 0,
                       "FENCE_TYPE": 7, "FENCE_ACTION": 1, "RTL_ALT": 1500, "RTL_SPEED": 0}
        self.params.update(params or {})
        self.n = self.e = 0.0               # metres North / East of HOME
        self.alt = 0.0
        self.vn = self.ve = self.vz = 0.0
        self.yaw = self.yaw_t = 0.0
        self.mode = self.MODES["STABILIZE"]
        self.armed = False
        self.takeoff_alt = None
        self.cmd = None                     # (t, vn, ve, vd, yaw)
        self.batt = 16.4
        self.fix = 3
        self.t0 = time.time()
        self.t_arm = None
        self.track = []                     # (t, n, e, alt, mode)
        self.cmds = []                      # (t, mode) of every velocity command received
        self.mode_changes = []              # (t, mode, by)
        self.run = True
        self.rtl_phase = None

    def mode_name(self, m=None):
        m = self.mode if m is None else m
        return next((k for k, v in self.MODES.items() if v == m), str(m))

    def _set_mode(self, m, by):
        if m != self.mode:
            self.mode = m
            self.mode_changes.append((time.time() - self.t0, self.mode_name(), by))
            if self.mode_name() == "RTL":
                self.rtl_phase = "climb"

    def latlon(self):
        lat = self.home[0] + math.degrees(self.n / self.R)
        lon = self.home[1] + math.degrees(self.e / (self.R * math.cos(math.radians(self.home[0]))))
        return lat, lon

    # ---- MAVLink in ------------------------------------------------------------------
    def handle(self, msg):
        L = self.L
        t = msg.get_type()
        if t == "COMMAND_LONG":
            res = L.MAV_RESULT_ACCEPTED
            if msg.command == L.MAV_CMD_DO_SET_MODE:
                self._set_mode(int(msg.param2), "GCS")
            elif msg.command == L.MAV_CMD_COMPONENT_ARM_DISARM:
                if msg.param1 == 1:
                    if self.mode_name() in ("GUIDED", "LOITER", "POSHOLD", "STABILIZE", "ALT_HOLD"):
                        self.armed, self.t_arm = True, time.time()
                    else:
                        res = L.MAV_RESULT_FAILED
                else:
                    self.armed = False
            elif msg.command == L.MAV_CMD_NAV_TAKEOFF:
                if self.armed and self.mode_name() == "GUIDED":
                    self.takeoff_alt = msg.param7
                else:
                    res = L.MAV_RESULT_FAILED
            self.conn.mav.command_ack_send(msg.command, res)
        elif t == "SET_POSITION_TARGET_LOCAL_NED":
            self.cmds.append((time.time() - self.t0, self.mode_name()))
            if self.mode_name() == "GUIDED":
                self.cmd = (time.time(), msg.vx, msg.vy, msg.vz, msg.yaw)
        elif t == "PARAM_REQUEST_READ":
            pid = msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode()
            pid = pid.rstrip("\x00")
            if pid in self.params:
                self.conn.mav.param_value_send(pid.encode(), float(self.params[pid]), L.MAV_PARAM_TYPE_REAL32,
                                               len(self.params), list(self.params).index(pid))

    # ---- physics ----------------------------------------------------------------------
    def step(self, dt):
        now = time.time()
        if self.t_arm:
            ta = now - self.t_arm
            if "pilot_takeover" in self.events and ta >= self.events["pilot_takeover"]:
                self.events.pop("pilot_takeover")
                self._set_mode(self.MODES["POSHOLD"], "PILOT")
            if "battery_low" in self.events and ta >= self.events["battery_low"]:
                self.events.pop("battery_low")
                self.batt = 13.6                # the FC's own battery failsafe (BATT_FS_LOW_ACT = 2) -> RTL
                self._set_mode(self.MODES["RTL"], "FC_FAILSAFE")
            if "gps_loss" in self.events and ta >= self.events["gps_loss"]:
                self.events.pop("gps_loss")
                self.fix = 1
        vn_t = ve_t = vz_t = 0.0
        m = self.mode_name()
        if self.armed and m == "GUIDED":
            if self.takeoff_alt is not None and self.alt < self.takeoff_alt - 0.05:
                vz_t = 1.5
            elif self.cmd and now - self.cmd[0] < 3.0:     # ArduPilot stops if commands stop
                self.takeoff_alt = None
                _, vn_t, ve_t, vd, self.yaw_t = self.cmd
                vz_t = -vd
        elif self.armed and m == "RTL":
            dn, de = -self.n, -self.e
            dist = math.hypot(dn, de)
            if self.rtl_phase == "climb":
                vz_t = 1.5
                if self.alt >= self.params["RTL_ALT"] / 100.0 - 0.1:
                    self.rtl_phase = "return"
            elif self.rtl_phase == "return":
                sp = min(3.0, dist)
                vn_t, ve_t = (dn / dist * sp, de / dist * sp) if dist > 1e-3 else (0, 0)
                if dist < 0.3:
                    self.rtl_phase = "land"
            else:
                vz_t = -1.0
        elif self.armed and m == "LAND":
            vz_t = -1.0
        for attr, tgt in (("vn", vn_t), ("ve", ve_t)):
            v = getattr(self, attr)
            setattr(self, attr, v + float(np.clip((tgt - v) / 0.35, -2.5, 2.5)) * dt)
        self.vz += float(np.clip((vz_t - self.vz) / 0.4, -2.0, 2.0)) * dt
        self.n += self.vn * dt
        self.e += self.ve * dt
        self.alt = max(0.0, self.alt + self.vz * dt)
        dy = (self.yaw_t - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += float(np.clip(dy, -math.radians(45) * dt, math.radians(45) * dt))
        if self.armed and self.alt <= 0.01 and (m == "LAND" or (m == "RTL" and self.rtl_phase == "land")):
            self.armed = False
        self.batt -= 0.0005 * dt
        self.track.append((now - self.t0, self.n, self.e, self.alt, m))

    # ---- MAVLink out -------------------------------------------------------------------
    def send(self, k):
        L, mav = self.L, self.conn.mav
        tb = int((time.time() - self.t0) * 1000)
        lat, lon = self.latlon()
        if k % 50 == 0:
            base = L.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (L.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0)
            mav.heartbeat_send(L.MAV_TYPE_QUADROTOR, L.MAV_AUTOPILOT_ARDUPILOTMEGA, base, self.mode,
                               L.MAV_STATE_ACTIVE if self.armed else L.MAV_STATE_STANDBY)
            mav.sys_status_send(0, 0, 0, 0, int(self.batt * 1000), 0, -1, 0, 0, 0, 0, 0, 0)
            mav.ekf_status_report_send(1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 512, 0.1, 0.1, 0.1, 0.1, 0.0)
        if k % 5 == 0:
            mav.global_position_int_send(tb, int(lat * 1e7), int(lon * 1e7), int((400 + self.alt) * 1000),
                                         int(self.alt * 1000), int(self.vn * 100), int(self.ve * 100),
                                         int(-self.vz * 100), int(math.degrees(self.yaw) % 360 * 100))
        if k % 3 == 0:
            mav.attitude_send(tb, 0.0, 0.0, self.yaw, 0.0, 0.0, 0.0)
        if k % 25 == 0:
            mav.gps_raw_int_send(tb * 1000, self.fix, int(lat * 1e7), int(lon * 1e7), int(400e3), 80, 120,
                                 int(math.hypot(self.vn, self.ve) * 100), 0, 14 if self.fix >= 3 else 3)

    def loop(self, max_s=900):
        k, dt = 0, 0.02
        nxt = time.time()
        while self.run and time.time() - self.t0 < max_s:
            while True:
                try:
                    msg = self.conn.recv_match(blocking=False)
                except Exception:
                    msg = None
                if msg is None:
                    break
                self.handle(msg)
            self.step(dt)
            try:
                self.send(k)
            except Exception:
                pass                        # no client connected yet
            k += 1
            nxt += dt
            time.sleep(max(0.0, nxt - time.time()))


def fake_vehicle_main(port):
    v = FakeArduCopter(port, config_module.HOME_LAT, config_module.HOME_LON)
    print(f"fake ArduCopter listening on tcp:127.0.0.1:{port} (Ctrl+C to stop)")
    try:
        v.loop(max_s=1e9)
    except KeyboardInterrupt:
        pass


def _fly(name, port, events=None, params=None, extra=(), ctrl_break_at=None, timeout=600):
    """Start a fake vehicle + fly_mission.py (separate process); return (stdout, vehicle, log path)."""
    veh = FakeArduCopter(port, config_module.HOME_LAT, config_module.HOME_LON, events, params)
    threading.Thread(target=veh.loop, daemon=True).start()
    log = f"fake_{name}_log.csv"
    cmd = [sys.executable, os.path.join(HERE, "fly_mission.py"), "--conn", f"tcp:127.0.0.1:{port}", "--yes",
           "--sim-camera", "--log", log, "--no-plan-files"] + list(extra)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         creationflags=flags)
    out = []
    rt = threading.Thread(target=lambda: [out.append(line) for line in p.stdout], daemon=True)
    rt.start()
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < timeout:
        if ctrl_break_at is not None and veh.t_arm and time.time() - veh.t_arm > ctrl_break_at:
            import signal
            p.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            ctrl_break_at = None
        time.sleep(0.2)
    if p.poll() is None:
        p.kill()
        out.append("\n[harness] fly_mission.py TIMEOUT, killed\n")
    rt.join(2)
    t1 = time.time()
    while veh.armed and veh.mode_name() == "RTL" and time.time() - t1 < 120:
        time.sleep(0.5)                     # let the vehicle finish RTL
    time.sleep(1.0)
    veh.run = False
    return "".join(out), veh, out_path(make_cfg(reference=False), log)


def mavlink_tests():
    import csv as _csv
    from path_planner import initial_plan, known_zone_geometry
    print("\n== fake-MAVLink tests: fly_mission.py (separate process) <-> fake ArduCopter over TCP ==")
    cfg = make_cfg(reference=False)
    fld = Field(cfg)
    _, outers, kos = known_zone_geometry(cfg)
    scen = [
        ("full_mission", dict()),
        ("pilot_takeover", dict(events={"pilot_takeover": 40})),
        ("battery_low", dict(events={"battery_low": 40})),
        ("gps_fix_lost", dict(events={"gps_loss": 40})),
        ("camera_lost", dict(extra=["--sim-camera-drop", "50", "900"])),
        ("ctrl_c", dict(ctrl_break_at=40)),
        ("preflight_fail", dict(params={"FS_THR_ENABLE": 0})),
    ]
    results, threads = {}, []
    for k, (name, kw) in enumerate(scen):
        def job(name=name, kw=kw, port=5770 + k):
            results[name] = _fly(name, port, **kw)
        th = threading.Thread(target=job)
        th.start()
        threads.append(th)
        time.sleep(0.5)
    for th in threads:
        th.join()

    def to_local(veh):
        trk = np.array([(r[1], r[2]) for r in veh.track]) if veh.track else np.zeros((1, 2))
        return fld.frame.en_to_local(np.c_[trk[:, 1], trk[:, 0]])     # vehicle truth NED -> LOCAL

    rows, ok_all = [], True
    for name, _ in scen:
        out, veh, log = results[name]
        loc = to_local(veh)
        clear = min(float(np.min(G.signed_distance_convex(o, loc))) for o in outers) if outers else float("inf")
        modes = [m for _, m, _ in veh.mode_changes]
        by_pilot = [t for t, m, by in veh.mode_changes if by == "PILOT"]
        by_fc = [t for t, m, by in veh.mode_changes if by == "FC_FAILSAFE"]
        hold = cfg.HOLD_MODE
        gps_t = (veh.t_arm - veh.t0 + 40) if (name == "gps_fix_lost" and veh.t_arm) else None
        checks = {}
        if name == "full_mission":
            checks["mission complete"] = "MISSION COMPLETE" in out
            checks["landed+disarmed"] = not veh.armed and veh.alt < 0.1
            checks["ended in RTL"] = modes[-1:] == ["RTL"]
            checks["zone detected+bypassed"] = "CONFIRMED" in out and "bypass" in out
            checks["clearance"] = clear >= cfg.REDZONE_SAFETY_MARGIN_M - CLEARANCE_TOL_M
            rowsL = list(_csv.DictReader(open(log))) if os.path.isfile(log) else []
            srch = [(float(r["x_m"]), float(r["y_m"])) for r in rowsL
                    if r["leg_kind"] in ("lane", "bypass_shift", "bypass_parallel", "bypass_return", "connector")
                    or r["state"] in ("SHIFT", "PARALLEL", "RETURN", "BACKUP")]
            checks["in fence while searching"] = bool(srch) and bool(np.all(G.point_in_convex(fld.fence, np.array(srch))))
            checks["log written"] = len(rowsL) > 100
        elif name == "pilot_takeover":
            checks["takeover seen"] = "PILOT TOOK OVER" in out
            # ArduPilot reports the mode only in its 1 Hz HEARTBEAT -> allow one heartbeat period
            checks["no cmds after"] = bool(by_pilot) and not [c for c in veh.cmds if c[0] > by_pilot[0] + 1.3]
            checks["pilot mode kept"] = modes[-1:] == ["POSHOLD"]
        elif name == "battery_low":
            # the script has no battery check: the FC failsafe switches to RTL, the script must just stop
            checks["FC failsafe seen"] = "PILOT TOOK OVER" in out and bool(by_fc)
            checks["no cmds after"] = bool(by_fc) and not [c for c in veh.cmds if c[0] > by_fc[0] + 1.3]
            checks["FC RTL kept"] = modes[-1:] == ["RTL"]
        elif name == "gps_fix_lost":
            checks["gps abort"] = "GPS 3D fix lost" in out
            checks["no cmds after"] = gps_t is not None and not [c for c in veh.cmds if c[0] > gps_t + 1.0]
            checks["no mode sent"] = modes[-1:] == ["GUIDED"]
        elif name == "camera_lost":
            checks[f"camera -> {hold}"] = "camera lost" in out and modes[-1:] == [hold]
        elif name == "ctrl_c":
            checks[f"ctrl+c -> {hold}"] = f"Ctrl+C -> {hold}" in out and modes[-1:] == [hold]
        elif name == "preflight_fail":
            checks["refused, never armed"] = "pre-flight FAILED" in out and veh.t_arm is None
        ok = all(checks.values())
        ok_all &= ok
        rows.append((name, ok, clear, checks, out))
    for name, ok, clear, checks, out in rows:
        print(f"  {name:15s} {'PASS' if ok else 'FAIL'}  clearance {clear:6.2f} m  "
              + ", ".join(f"{k}: {'ok' if v else 'NO'}" for k, v in checks.items()))
        if not ok:
            print("    --- fly_mission.py output (tail) ---\n    "
                  + "".join(out.splitlines(True)[-25:]).replace("\n", "\n    "))
    full_out, veh, _ = results["full_mission"]
    print("\n  --- full_mission: fly_mission.py decision summary ---")
    on = False
    for line in full_out.splitlines():
        on = on or line.startswith("DECISIONS")
        if on:
            print("   " + line)
    plot_plan(fld, initial_plan(fld, cfg), cfg, out_path(cfg, "fake_mavlink_full_mission.png"), outers, kos,
              track=to_local(veh), title="fake-MAVLink full mission (vehicle truth track)")
    print(f"  figure: {out_path(cfg, 'fake_mavlink_full_mission.png')}")
    print(f"FAKE-MAVLINK TESTS: {'PASSED' if ok_all else 'FAILED'}")
    return ok_all


if __name__ == "__main__":
    main()
