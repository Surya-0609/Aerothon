#!/usr/bin/env python3
"""
qr_lane_mission.py  --  SAE AeroTHON 2026, Team VaanYukthi
Take off at point 1, register the reference QR at point 2, search 2 lanes (point 3 -> 4, then 5 -> 6)
inside the fence, check every QR seen, centre over the SAME QR, drop the payload at 5 m, RTL.

Start it early: it loads everything ONCE (CUDA, ultralytics + YOLO warm-up, camera, gimbal pointed down, MAVLink
link, GPS, spool check), builds the waypoints from the fence, and then waits:

    >>> READY. Type GO to ARM AND FLY (--fly), Q to quit:

GO -> quick re-check (RC THROTTLE DOWN, not armed yet, telemetry, GPS, camera, vision, gimbal, plan), then it arms
and takes off at once. After take-off move the throttle stick to CENTRE: a switch to POSHOLD then holds altitude.

    PREFLIGHT -> [GO, throttle down] -> TAKEOFF at point 1 (alt, 5 m) -> START_HOVER
      -> point 2 -> REGISTER   hold over it, 8 sharp views of the QR below = reference (none in time: LAND)
      -> transit to point 3 = lane 1 start; matching starts once the reference is out of view
      -> lane 1 (point 3 -> 4) / lane change (4 -> 5) / lane 2 (5 -> 6), matching every frame on the way:
            QR seen   -> STOPPING -> APPROACH (fly over it) -> QR_CHECK (hover, compare with the reference)
                           same QR  -> ALIGN (5 m) -> DROP_HOLD -> PAYLOAD_DELIVERY at 5 m -> RTL
                           wrong QR -> RETURN to where it stopped, the lane continues (that QR is ignored from now on)
            same QR confirmed while flying -> ALIGN straight away
      -> lanes finished without the same QR -> RTL

  ABNORMAL -> POSHOLD (the pilot takes over with the sticks): camera / vision / gimbal lost, telemetry lost, leaving
  the fence (fence_margin_m) or too far from home, any timeout, lost QR while aligning, spool error, any program
  error, Ctrl-C or q in the window. If POSHOLD is refused (no GPS) -> poshold_fail_action (LAND).
  The pilot switching mode on the RC, or a radio failsafe, stops the script at once: nothing more is sent.

Waypoints (LOCAL_POSITION_NED, flown in GUIDED by this script, heading held):
  point 1 = take-off point (where the drone stands at GO). Points 2 (reference QR), 3 (lane 1 start) and 4 (lane 1
  end) are [forward, right] metres from point 1, along / right of the nose at GO (point2_fr_m, point3_fr_m,
  point4_fr_m). Lane 2 (point 5 -> 6) is parallel to lane 1, lane_spacing_m towards the fence centre. The fence
  (fence_latlon, GPS) is the safety limit: GO is refused if a lane would leave it. waypoint_spacing_m = 0: only
  points 1-6; > 0: extra waypoints at most that far apart.
  Mission Planner files are written to plan/ (qr_lane_mission.waypoints, qr_lane_fence.waypoints,
  qr_lane_waypoints.csv, qr_lane_plan.png) - view only, the script flies the mission itself.

Settings: qr_lane_config.json (section "qr_lane_mission"); link and spool: drone_config.json.

    python qr_lane_mission.py --plan-only              # build and check the waypoints, write plan/, exit
    python qr_lane_mission.py --camera-test            # gimbal down, live picture + QR boxes, no drone
    python qr_lane_mission.py                          # DRY-RUN (default): simulated drone, real camera
    python qr_lane_mission.py --camera test.mp4 --loop-video
    python qr_lane_mission.py --fly                    # REAL FLIGHT
"""
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

import qr_pnp_align as base
from banner_detector import AMBER, GREEN, RED, WHITE, put
from camera_stream import CameraStream
from drone_control import DroneConfig, PilotTookOver, load_section
from final_qr_mission import REGISTER, FinalConfig, FinalMission, FinalVision
from green_banner_align import Abort, set_gimbal_pitch, slew
from qr_pnp_align import ALIGN, HM, SEARCH, Vision, cam_to_body, fit_display, setup_logging
from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
LANE_CONFIG = os.path.join(HERE, "qr_lane_config.json")
EARTH_R = 6378137.0

START_HOVER, WP, STOPPING, APPROACH, QR_CHECK, RETURN = "START_HOVER", "WP", "STOPPING", "APPROACH", "QR_CHECK", "RETURN"
DROP_HOLD, PAYLOAD_DELIVERY, RTL = "DROP_HOLD", "PAYLOAD_DELIVERY", "RTL"
QR_STATES = (STOPPING, APPROACH, QR_CHECK, RETURN, ALIGN, SEARCH, DROP_HOLD)     # flown inside the fence
SLOW_GAIN = 0.8             # 1/s: speed per metre still to go before a stop point
MIN_SPEED = 0.15            # m/s: slowest speed while still moving to a point
RC_HZ = 2.0                 # RC_CHANNELS rate requested from the FC
THROTTLE_WARN_S = 5.0       # in the air: repeat the "throttle not at centre" warning this often
REGISTER_HOLD_SPEED = 0.2   # m/s: fastest move over point 2 / the reference QR while registering


# =====================================================================
# CONFIG
# =====================================================================
@dataclass
class LaneConfig(FinalConfig):
    # --- changed defaults ---
    model: str = os.path.join(HERE, "..", "best(1).pt")
    alt: float = 5.0
    qr_size_m: float = 0.40
    # --- points 2-4 as [forward, right] metres from point 1 (the take-off point), nose direction at GO ---
    point2_fr_m: list = field(default_factory=lambda: [1.0, 0.0])     # reference QR (registered here)
    point3_fr_m: list = field(default_factory=lambda: [4.0, 0.0])     # lane 1 start
    point4_fr_m: list = field(default_factory=lambda: [12.0, 0.0])    # lane 1 end
    check_s: float = 4.0                    # QR_CHECK: hover over a QR this long, matching
    drop_hold_s: float = 3.0                # DROP_HOLD: stay centred over the same QR this long, then the drop
    camera_lost_abort_s: float = 5.0
    # --- fence and waypoints ---
    fence_latlon: list = field(default_factory=list)    # the fence: 4 corners [lat, lon], in order (safety limit)
    lanes: int = 2
    waypoint_spacing_m: float = 0.0         # 0 = only points 1-6 (no waypoints in between); else at most this apart
    lane_spacing_m: float = 2.5             # lane 2, 3 ... parallel to lane 1, this far apart, towards the fence centre
    max_start_dist_m: float = 30.0          # take-off point farther than this from the fence -> refused
    plan_dir: str = os.path.join(HERE, "plan")
    # --- reference QR (point 2) ---
    register_timeout_s: float = 30.0        # centring + views not done in this time (after the settle) -> LAND
    register_centre_radius_m: float = 0.2   # centred over the reference QR when within this ...
    register_centre_results: int = 5        # ... for this many vision results in a row, then the views are taken
    clear_s: float = 1.0                    # after registering: the reference out of view this long -> matching
    clear_timeout_s: float = 20.0           # on the lanes and the reference still in view after this -> POSHOLD
    # --- flying the waypoints ---
    transit_speed: float = 0.5
    lane_speed: float = 0.5
    wp_accept_m: float = 0.4                # pass-through waypoint reached within this
    wp_arrive_m: float = 0.25               # stop waypoint (end of a leg, register point) reached within this
    wp_timeout_s: float = 20.0              # one waypoint not reached in this time -> POSHOLD
    # --- a QR seen on a lane ---
    trigger_results: int = 2                # seen in this many vision results in a row (same spot) -> stop
    trigger_radius_m: float = 1.0
    qr_in_fence_margin_m: float = 0.5       # QRs farther than this outside the fence are ignored
    stop_s: float = 1.0
    approach_speed: float = 0.4
    approach_radius_m: float = 0.3
    approach_timeout_s: float = 20.0
    reject_radius_m: float = 1.0            # a rejected (wrong) QR is ignored within this radius from then on
    max_checks: int = 10
    return_speed: float = 0.5
    return_tol_m: float = 0.3
    return_timeout_s: float = 30.0
    # --- safety ---
    fence_margin_m: float = 2.0             # on the lanes: more than this outside the fence -> POSHOLD
    max_dist_from_home_m: float = 40.0      # always: farther than this from the take-off point -> POSHOLD
    poshold_fail_action: str = "land"       # POSHOLD refused (e.g. no GPS): "land" | "none"
    throttle_channel: int = 3               # RC channel of the throttle (RCMAP_THROTTLE)
    require_throttle_low: bool = True       # GO refused unless the RC throttle is down
    throttle_low_max_pwm: int = 1150
    throttle_centre_min_pwm: int = 1400     # in the air: warn when the throttle is outside this band
    throttle_centre_max_pwm: int = 1600
    # --- dry-run / --plan-only: where the simulated drone stands ---
    dry_run_start_latlon: list = field(default_factory=list)   # [] = placed so point 3 is just inside the fence
    dry_run_heading_deg: float = -1.0       # < 0 = along the lanes

    CHOICES = {**FinalConfig.CHOICES, "poshold_fail_action": ("land", "none")}
    UNUSED = FinalConfig.UNUSED + (
        "fence_latlon", "dry_run_start_latlon", "point2_fr_m", "point3_fr_m", "point4_fr_m", "register_dist_m",
        "abort_action", "check_dist_m", "retry_dist_m", "checks",
        "forward_speed", "move_timeout_s", "drop_alt_m", "descend_speed", "alt_tol_m", "descend_timeout_s",
        "hover_s", "bench_forward_camera")
    PATHS = ("model", "calib", "log_dir", "plan_dir")

    @classmethod
    def from_file(cls, path=LANE_CONFIG):
        """Defaults <- section "qr_lane_mission" of qr_lane_config.json; link from drone_config.json."""
        cfg = cls()
        drone = DroneConfig.load()
        cfg.conn, cfg.hb_timeout, cfg.pos_timeout = drone.conn, drone.hb_timeout, drone.pos_timeout
        names = [f.name for f in fields(cls)
                 if f.name != "dry_run" and f.name not in cls.FROM_SPOOL + cls.FROM_DRONE]
        p = load_section("qr_lane_mission", {k: getattr(cfg, k) for k in names}, path)
        for k in names:
            setattr(cfg, k, p[k])
        for k in cls.PATHS:
            v = getattr(cfg, k)
            if v and not os.path.isabs(v):
                setattr(cfg, k, os.path.normpath(os.path.join(HERE, v)))
        return cfg

    def check(self):
        errs = super().check()
        if len(self.fence_latlon) != 4 or any(len(p) != 2 for p in self.fence_latlon):
            errs.append("fence_latlon must be 4 corners [lat, lon]")
        elif any(not (-90 <= p[0] <= 90 and -180 <= p[1] <= 180) for p in self.fence_latlon):
            errs.append("fence_latlon: a latitude / longitude is out of range")
        if self.dry_run_start_latlon and len(self.dry_run_start_latlon) != 2:
            errs.append("dry_run_start_latlon must be [] or [lat, lon]")
        if not 1 <= self.lanes <= 6:
            errs.append(f"lanes {self.lanes} outside 1..6")
        if self.waypoint_spacing_m != 0 and not 0.5 <= self.waypoint_spacing_m <= 3.0:
            errs.append(f"waypoint_spacing_m {self.waypoint_spacing_m}: 0 (only points 1-6) or 0.5..3 m")
        if not 0.5 <= self.lane_spacing_m <= 10.0:
            errs.append(f"lane_spacing_m {self.lane_spacing_m} outside 0.5..10 m")
        for k in ("point2_fr_m", "point3_fr_m", "point4_fr_m"):
            p = getattr(self, k)
            if len(p) != 2 or any(not -50.0 <= float(x) <= 50.0 for x in p):
                errs.append(f"{k} must be [forward, right] metres, each within -50..50")
        for k in ("transit_speed", "lane_speed", "approach_speed", "return_speed"):
            if not 0 < getattr(self, k) <= base.HARD_MAX_SPEED:
                errs.append(f"{k} {getattr(self, k)} outside 0..{base.HARD_MAX_SPEED} m/s")
        if not 0 < self.wp_arrive_m <= self.wp_accept_m <= 1.0:
            errs.append("need 0 < wp_arrive_m <= wp_accept_m <= 1 m")
        if not 0.05 <= self.register_centre_radius_m <= 1.0:
            errs.append(f"register_centre_radius_m {self.register_centre_radius_m} outside 0.05..1 m")
        if not 1 <= self.register_centre_results <= 50:
            errs.append(f"register_centre_results {self.register_centre_results} outside 1..50")
        if not 0.2 <= self.clear_s <= 10.0:
            errs.append(f"clear_s {self.clear_s} outside 0.2..10 s")
        for k in ("clear_timeout_s", "wp_timeout_s", "stop_s", "approach_timeout_s", "return_timeout_s", "check_s",
                  "trigger_radius_m", "approach_radius_m", "return_tol_m", "reject_radius_m"):
            if getattr(self, k) <= 0:
                errs.append(f"{k} must be > 0")
        if self.trigger_results < 1 or self.max_checks < 0:
            errs.append("trigger_results must be >= 1, max_checks >= 0")
        if not 0.5 <= self.fence_margin_m <= 10.0:
            errs.append(f"fence_margin_m {self.fence_margin_m} outside 0.5..10 m")
        if not 10.0 <= self.max_dist_from_home_m <= 200.0:
            errs.append(f"max_dist_from_home_m {self.max_dist_from_home_m} outside 10..200 m")
        if self.poshold_fail_action not in self.CHOICES["poshold_fail_action"]:
            errs.append("poshold_fail_action must be 'land' or 'none'")
        if not 1 <= self.throttle_channel <= 18:
            errs.append(f"throttle_channel {self.throttle_channel} outside 1..18")
        if not 900 <= self.throttle_low_max_pwm < self.throttle_centre_min_pwm < self.throttle_centre_max_pwm <= 2100:
            errs.append("need 900 <= throttle_low_max_pwm < throttle_centre_min_pwm < throttle_centre_max_pwm <= 2100")
        if not os.path.exists(self.model):
            errs.append(f"YOLO model not found: {self.model}")
        return errs


# =====================================================================
# GEOMETRY  (north / east metres)
# =====================================================================
def ll_to_ne(lat, lon, lat0, lon0):
    return (math.radians(lat - lat0) * EARTH_R,
            math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0)))


def ne_to_ll(n, e, lat0, lon0):
    return (lat0 + math.degrees(n / EARTH_R),
            lon0 + math.degrees(e / (EARTH_R * math.cos(math.radians(lat0)))))


def inside(p, poly):
    """Point in polygon (ray casting)."""
    x, y = p
    res = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            res = not res
    return res


def seg_dist(p, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def outside_dist(p, poly):
    """0 inside the polygon, else the distance to its nearest edge (m)."""
    if inside(p, poly):
        return 0.0
    return min(seg_dist(p, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


_CALIB = {}


def footprint_half(c, alt):
    """(forward, right) half size (m) of the ground the camera sees from alt, looking down (image up = forward)."""
    if c.calib not in _CALIB:                       # read once: called for every vision result during CLEAR
        with open(c.calib) as f:
            cal = json.load(f)
        K = np.array(cal["camera_matrix"], float)
        _CALIB[c.calib] = (cal["image_height"] / K[1, 1], cal["image_width"] / K[0, 0])
    sf, sr = _CALIB[c.calib]
    return alt * sf / 2, alt * sr / 2


def body_offset(p, drone_ne, heading_deg):
    """(forward, right) of ground point p seen from drone_ne with this heading."""
    h = math.radians(heading_deg)
    dn, de = p[0] - drone_ne[0], p[1] - drone_ne[1]
    return dn * math.cos(h) + de * math.sin(h), -dn * math.sin(h) + de * math.cos(h)


def in_view(p, drone_ne, heading_deg, half, margin):
    fwd, right = body_offset(p, drone_ne, heading_deg)
    return abs(fwd) <= half[0] + margin and abs(right) <= half[1] + margin


def convex(poly):
    s = []
    for i in range(len(poly)):
        a, b, c = poly[i], poly[(i + 1) % len(poly)], poly[(i + 2) % len(poly)]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in s) or all(v < 0 for v in s)


@dataclass
class Waypoint:
    n: float
    e: float
    leg: str
    search: bool            # QRs are looked for on this waypoint's leg
    stop: bool              # last waypoint of a leg: slow down and arrive within wp_arrive_m


def line(p, q, spacing, leg, search):
    """Waypoints from p (excluded) to q (included), at most `spacing` apart (0 = only q); the last one is a stop."""
    d = math.hypot(q[0] - p[0], q[1] - p[1])
    if d < 0.05:
        return []
    k = 1 if spacing <= 0 else max(1, math.ceil(d / spacing - 1e-6))
    return [Waypoint(p[0] + (q[0] - p[0]) * i / k, p[1] + (q[1] - p[1]) * i / k, leg, search, i == k)
            for i in range(1, k + 1)]


def along(points, step=0.5):
    """The path through these points, sampled at most `step` m apart (for the plan checks)."""
    out = list(points[:1])
    for a, b in zip(points, points[1:]):
        k = max(1, math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
        out += [(a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k) for i in range(1, k + 1)]
    return out


def fence_frame(c, fence):
    """corner 1, unit vector along the lanes (long side), unit vector across, length, width."""
    c1, c2, c4 = (np.array(fence[i], float) for i in (0, 1, 3))
    a, b = c2 - c1, c4 - c1
    if np.linalg.norm(a) < np.linalg.norm(b):
        a, b = b, a
    L, W = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return c1, a / L, b / W, L, W


@dataclass
class Plan:
    lat0: float             # (lat0, lon0) is the LOCAL_POSITION_NED point (n0, e0)
    lon0: float
    n0: float
    e0: float
    fence: list             # 4 corners, LOCAL_POSITION_NED (n, e)
    wps: list
    L: float
    W: float
    errors: list
    notes: list

    def ll(self, n, e):
        return ne_to_ll(n - self.n0, e - self.e0, self.lat0, self.lon0)


def build_plan(c, lat0, lon0, n0, e0, start, heading_deg):
    """All waypoints in LOCAL_POSITION_NED. (lat0, lon0) is where the local point (n0, e0) is.
    start = take-off point (n, e) = point 1, heading_deg = drone heading at GO (points 2-4 are forward / right of it)."""
    fence = []
    for lat, lon in c.fence_latlon:
        dn, de = ll_to_ne(lat, lon, lat0, lon0)
        fence.append((n0 + dn, e0 + de))
    errors, notes = [], []
    c1, u, v, L, W = fence_frame(c, fence)
    if not convex(fence):
        errors.append("fence corners are not in order around the field (or not convex)")
    c3 = np.array(fence[2], float)
    off = float(np.linalg.norm(c3 - (np.array(fence[1]) + np.array(fence[3]) - c1)))
    if off > 1.0:
        errors.append(f"fence is not a rectangle: corner 3 is {off:.1f} m off (check the corner order)")
    # points 1-4: 1 = take-off (where the drone stands at GO), 2 = reference QR, 3 = lane 1 start, 4 = lane 1 end,
    # 2-4 given as (forward, right) metres from point 1, along / to the right of the nose at GO
    h = math.radians(heading_deg)
    start = (float(start[0]), float(start[1]))

    def point(fr):
        return (start[0] + fr[0] * math.cos(h) - fr[1] * math.sin(h), start[1] + fr[0] * math.sin(h) + fr[1] * math.cos(h))

    reg, p3, p4 = point(c.point2_fr_m), point(c.point3_fr_m), point(c.point4_fr_m)
    lane_len = math.hypot(p4[0] - p3[0], p4[1] - p3[1])
    if lane_len < 1.0:
        errors.append(f"point 3 -> point 4 is only {lane_len:.2f} m: lane 1 must be at least 1 m long")
        lane_len = 1.0
    du = ((p4[0] - p3[0]) / lane_len, (p4[1] - p3[1]) / lane_len)
    left = (-du[1], du[0])                          # to the left of lane 1 (north / east frame, x = north)
    centre = np.mean(np.array(fence), axis=0)
    side = 1.0 if (centre[0] - p3[0]) * left[0] + (centre[1] - p3[1]) * left[1] >= 0 else -1.0
    off = (side * left[0] * c.lane_spacing_m, side * left[1] * c.lane_spacing_m)     # towards the fence centre
    lanes = []
    for k in range(c.lanes):
        a = (p3[0] + k * off[0], p3[1] + k * off[1])
        b = (p4[0] + k * off[0], p4[1] + k * off[1])
        lanes.append((a, b) if k % 2 == 0 else (b, a))

    wps = [Waypoint(*start, "takeoff", False, True)]
    wps += line(start, reg, c.waypoint_spacing_m, "register", False) or [Waypoint(*reg, "register", False, True)]
    wps += line(reg, p3, c.waypoint_spacing_m, "transit", False)        # (point 2 at point 1: registered right there)
    if math.hypot(reg[0] - p3[0], reg[1] - p3[1]) < 0.05:
        errors.append("point 2 (reference) and point 3 (lane start) are the same point")
    for k, (a, b) in enumerate(lanes):
        if k:
            wps += line(lanes[k - 1][1], a, c.waypoint_spacing_m, f"change{k}", True)
        wps += line(a, b, c.waypoint_spacing_m, f"lane{k + 1}", True)

    # how much of the fence the lanes show (whole QR inside a frame), sampled every 0.25 m
    half = footprint_half(c, c.alt)
    hf, hr = half[0] - c.qr_size_m / 2, half[1] - c.qr_size_m / 2
    track = along([(lanes[0][0])] + [(w.n, w.e) for w in wps if w.search])   # lane 1 start + searched legs
    n_lo, n_hi = min(p[0] for p in fence), max(p[0] for p in fence)
    e_lo, e_hi = min(p[1] for p in fence), max(p[1] for p in fence)
    total = seen = 0
    for gn in np.arange(n_lo, n_hi + 1e-6, 0.25):
        for ge in np.arange(e_lo, e_hi + 1e-6, 0.25):
            if not inside((gn, ge), fence):
                continue
            total += 1
            if any(abs(f) <= hf and abs(r) <= hr for f, r in (body_offset((gn, ge), q, heading_deg) for q in track)):
                seen += 1
    cover = 100.0 * seen / max(1, total)
    notes.append(f"fence {L:.1f} x {W:.1f} m; lane 1 {lane_len:.1f} m, {c.lanes} lanes {c.lane_spacing_m} m apart "
                 f"(towards the fence centre); the camera shows {cover:.0f} % of the fence (a whole "
                 f"{c.qr_size_m} m QR, {hf:.2f} m ahead / behind, {hr:.2f} m to the sides at {c.alt} m)")
    if cover < 95.0:
        notes.append(f"WARNING: only {cover:.0f} % of the fence is searched - move points 3 / 4, or change lanes / "
                     f"lane_spacing_m")
    # matching starts once the reference has left the view: it must be out of view somewhere on lane 1
    lane1 = along([lanes[0][0], lanes[0][1]])
    if all(in_view(reg, q, heading_deg, half, c.qr_size_m / 2) for q in lane1[:max(1, len(lane1) // 2)]):
        errors.append("the reference QR (point 2) stays in view over the first half of lane 1, so matching would "
                      "start too late: put point 2 farther from points 3 / 4 (or take off farther from the fence)")
    for w in wps:
        if w.search and not inside((w.n, w.e), fence):
            errors.append(f"waypoint of {w.leg} at N {w.n:.1f} E {w.e:.1f} is outside the fence")
            break
    d0 = outside_dist(start, fence)
    if d0 > c.max_start_dist_m:
        errors.append(f"take-off point is {d0:.1f} m from the fence (max {c.max_start_dist_m} m): wrong fence_latlon?")
    total = sum(math.hypot(wps[i].n - wps[i - 1].n, wps[i].e - wps[i - 1].e) for i in range(1, len(wps)))
    notes.append(f"{len(wps)} waypoints, {total:.1f} m, about {total / min(c.lane_speed, c.transit_speed):.0f} s "
                 f"of flying; take-off point {d0:.1f} m from the fence")
    return Plan(lat0, lon0, n0, e0, fence, wps, L, W, errors, notes)


def write_plan(c, plan, log):
    """Mission Planner files (view only) + CSV + picture, in plan_dir."""
    os.makedirs(c.plan_dir, exist_ok=True)
    w0 = plan.wps[0]
    lat_h, lon_h = plan.ll(w0.n, w0.e)
    rows = [f"0\t1\t0\t16\t0\t0\t0\t0\t{lat_h:.8f}\t{lon_h:.8f}\t0\t1",
            f"1\t0\t3\t22\t0\t0\t0\t0\t{lat_h:.8f}\t{lon_h:.8f}\t{c.alt:.2f}\t1"]
    for w in plan.wps[1:]:
        lat, lon = plan.ll(w.n, w.e)
        rows.append(f"{len(rows)}\t0\t3\t16\t0\t0\t0\t0\t{lat:.8f}\t{lon:.8f}\t{c.alt:.2f}\t1")
    rows.append(f"{len(rows)}\t0\t3\t20\t0\t0\t0\t0\t0\t0\t0\t1")
    with open(os.path.join(c.plan_dir, "qr_lane_mission.waypoints"), "w") as f:
        f.write("QGC WPL 110\n" + "\n".join(rows) + "\n")
    rows = [f"0\t1\t0\t16\t0\t0\t0\t0\t{lat_h:.8f}\t{lon_h:.8f}\t0\t1"]
    for i, (lat, lon) in enumerate(c.fence_latlon, 1):
        rows.append(f"{i}\t0\t0\t5001\t4\t0\t0\t0\t{lat:.8f}\t{lon:.8f}\t0\t1")
    with open(os.path.join(c.plan_dir, "qr_lane_fence.waypoints"), "w") as f:
        f.write("QGC WPL 110\n" + "\n".join(rows) + "\n")
    with open(os.path.join(c.plan_dir, "qr_lane_waypoints.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wp", "leg", "search", "stop", "north_from_takeoff_m", "east_from_takeoff_m", "lat", "lon", "alt_m"])
        for i, w in enumerate(plan.wps):
            lat, lon = plan.ll(w.n, w.e)
            wr.writerow([i, w.leg, int(w.search), int(w.stop), f"{w.n - w0.n:.2f}", f"{w.e - w0.e:.2f}",
                         f"{lat:.8f}", f"{lon:.8f}", c.alt])
    draw_plan(c, plan, os.path.join(c.plan_dir, "qr_lane_plan.png"))
    log.info(f"plan written to {c.plan_dir} (qr_lane_mission.waypoints, qr_lane_fence.waypoints, "
             f"qr_lane_waypoints.csv, qr_lane_plan.png)")


def draw_plan(c, plan, path):
    pts = [(w.n, w.e) for w in plan.wps] + list(plan.fence)
    n_min, n_max = min(p[0] for p in pts) - 2, max(p[0] for p in pts) + 2
    e_min, e_max = min(p[1] for p in pts) - 2, max(p[1] for p in pts) + 2
    s = 760.0 / max(n_max - n_min, e_max - e_min)
    img = np.full((int((n_max - n_min) * s) + 80, max(560, int((e_max - e_min) * s) + 40), 3), 255, np.uint8)

    def px(n, e):
        return int(20 + (e - e_min) * s), int(60 + (n_max - n) * s)       # north up, east right

    cv2.polylines(img, [np.array([px(*p) for p in plan.fence], np.int32)], True, (0, 0, 200), 2)
    for i, p in enumerate(plan.fence, 1):
        cv2.putText(img, f"F{i}", px(*p), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
    colours = {"register": (0, 140, 255), "transit": (128, 128, 128)}
    for a, b in zip(plan.wps, plan.wps[1:]):
        cv2.line(img, px(a.n, a.e), px(b.n, b.e), colours.get(b.leg, (200, 120, 0)), 2)
    for i, w in enumerate(plan.wps):
        cv2.circle(img, px(w.n, w.e), 5 if w.stop else 3, (0, 0, 0) if w.stop else (90, 90, 90), -1)
        if w.stop:
            cv2.putText(img, f"{i}", (px(w.n, w.e)[0] + 6, px(w.n, w.e)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 1)
    ends = {w.leg: w for w in plan.wps if w.stop}           # last waypoint of each leg
    for name, leg in (("P1 take-off", "takeoff"), ("P2 reference", "register"), ("P3 lane 1 start", "transit"),
                      ("P4 lane 1 end", "lane1"), ("P5 lane 2 start", "change1"), ("P6 lane 2 end", "lane2")):
        if leg in ends:
            x, y = px(ends[leg].n, ends[leg].e)
            fx = np.mean([px(*p)[0] for p in plan.fence])
            right = x > fx                          # label on the outer side of the point, so P3 / P6, P4 / P5 don't overlap
            cv2.putText(img, name, (x + 14 if right else x - 135, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0), 2)
    cv2.putText(img, f"qr_lane_mission: {len(plan.wps)} WPs (big dot = stop), alt {c.alt} m, north up",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def dry_start(c):
    """(lat, lon, heading_deg) of the simulated take-off (point 1): dry_run_start_latlon, or placed so that point 3
    is 1 m inside the fence's start edge and a quarter of its width in from corner 1, nose along the long side."""
    lat0, lon0 = c.fence_latlon[0]
    fence = [ll_to_ne(lat, lon, lat0, lon0) for lat, lon in c.fence_latlon]
    c1, u, v, L, W = fence_frame(c, fence)
    heading = c.dry_run_heading_deg if c.dry_run_heading_deg >= 0 else math.degrees(math.atan2(u[1], u[0])) % 360
    if c.dry_run_start_latlon:
        return c.dry_run_start_latlon[0], c.dry_run_start_latlon[1], heading
    h = math.radians(heading)
    fwd, right = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    p = c1 + u * 1.0 + v * W / 4 - fwd * c.point3_fr_m[0] - right * c.point3_fr_m[1]
    lat, lon = ne_to_ll(p[0], p[1], lat0, lon0)
    return lat, lon, heading


# =====================================================================
# VISION: also report EVERY QR seen (not only the confirmed one), for the lane search
# =====================================================================
class LaneVision(FinalVision):
    """FinalVision + out.seen = [(fwd, right, down)] of every QR box with a pose.
    Modes: idle / locate (positions only: centring over the reference QR before registering) / register (as
    FinalVision) / clear (positions only, no matching: waits for the reference to leave the view, as CLEAR in
    test_match_drop.py) / match (the registered and the rejected QRs are excluded first)."""

    REF_PX = 140                # reference module grid drawn top right of every frame once registered

    def __init__(self, cfg, cam, log):
        super().__init__(cfg, cam, log)
        self.seen_now = []
        self._ref_img = None

    def detect(self, frame):
        boxes, confs = Vision.detect(self, frame)
        self.excluded, seen = 0, []
        if self.mode not in ("match", "clear", "locate") or not len(boxes):
            self.seen_now = seen
            return boxes, confs
        c = self.cfg
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        keep = np.ones(len(boxes), bool)
        for i, b in enumerate(boxes):
            quad, _ = HM.get_quad(gray, b)
            pose = self.pnp.solve(quad, w, h) if quad is not None else None
            if pose is None or pose["reproj"] > c.max_reproj_px:
                continue                            # kept for the matcher, but no position for the search
            fwd, right, down = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
            fwd, right = fwd + c.cam_offset_fwd_m, right + c.cam_offset_right_m
            if self.mode == "match" and self.exclude is not None and self.exclude(fwd, right):
                keep[i] = False
                continue
            seen.append((fwd, right, down))
        self.excluded = int((~keep).sum())
        self.seen_now = seen
        return boxes[keep], confs[keep]

    def _process(self, frame, ts):
        out = super()._process(frame, ts)
        out.seen = list(self.seen_now) if self.mode in ("match", "clear", "locate") else []
        ref = self.ref
        if ref is not None:                         # show the reference on screen / in the overlay video
            if self._ref_img is None or self._ref_img[0] is not ref:
                self._ref_img = (ref, cv2.cvtColor(ref.image(self.REF_PX), cv2.COLOR_GRAY2BGR))
            img = out.frame.copy()                  # never draw into the camera's own frame
            h, w = img.shape[:2]
            if h > self.REF_PX + 20 and w > self.REF_PX + 20:
                img[10:10 + self.REF_PX, w - 10 - self.REF_PX:w - 10] = self._ref_img[1]
                put(img, "REF", (w - 10 - self.REF_PX, 10 + self.REF_PX + 22), GREEN, 0.6)
            out.frame = img
        return out


# =====================================================================
# MISSION
# =====================================================================
class LaneMission(FinalMission):
    NAME = "qr_lane_mission"

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.plan = None
        self.wp_i, self.wp_t0 = 0, time.time()
        self.home = None                            # take-off point (n, e)
        self.pos_ll = None                          # (lat, lon, time) from GLOBAL_POSITION_INT
        self.rc = None                              # (throttle pwm, time) from RC_CHANNELS
        self._thr_warn_t = 0.0
        self.trig, self.trig_n = None, 0            # QR spot being confirmed on the lane, sightings in a row
        self.qr_target = None                       # (n, e) of the QR being approached / checked
        self.resume = None                          # (n, e) where the lane was left
        self.rejected = []                          # (n, e) of the wrong QRs
        self.checks_done = 0
        self.reg_point = None                       # (n, e) of point 2, where the reference is registered
        self.reg_hold = None                        # (n, e) of the reference QR being centred over (None = not seen)
        self.reg_phase, self.reg_t0, self.reg_centred = None, 0.0, 0     # None / "centre" / "views"
        self._reg_log_t = 0.0
        self.cleared = False                        # the reference has left the view: matching runs
        self.clear_t = None                         # since when the reference is out of view
        self.clear_wait_t = None                    # since when the drone waits for CLEAR at a lane waypoint

    def make_vision(self):
        return LaneVision(self.cfg, self.cam, self.log)

    # ------------------------------------------------------------ preflight / GO / takeoff
    def preflight(self):
        super().preflight()                         # gimbal, YOLO, camera, drone link, GPS, spool, gimbal keeper
        d = self.drone
        if hasattr(d, "listeners"):
            d.listeners.append(self._on_msg)
            self.request_rc()
        else:
            d.heading = dry_start(self.cfg)[2]
        self.make_plan()

    def setup_vision(self, frame):
        """Base preflight calls this right after the camera is open: start the raw and overlay videos here, not at
        GO, so the pre-flight checks and the wait for GO are recorded too (start_recording() is idempotent)."""
        super().setup_vision(frame)
        self.start_recording()
        self.log.info("recording from now on (pre-flight, wait for GO, flight)")

    def _on_msg(self, msg):
        d = self.drone
        if msg.get_srcSystem() != d.m.target_system or msg.get_srcComponent() != d.vehicle_component:
            return
        t = msg.get_type()
        if t == "GLOBAL_POSITION_INT":
            self.pos_ll = (msg.lat / 1e7, msg.lon / 1e7, time.time())
        elif t == "RC_CHANNELS":
            pwm = getattr(msg, f"chan{self.cfg.throttle_channel}_raw", 0)
            self.rc = (None if pwm in (0, 65535) else pwm, time.time())

    def request_rc(self):
        d = self.drone
        d.m.mav.command_long_send(d.m.target_system, d.m.target_component,
                                  mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                  mavutil.mavlink.MAVLINK_MSG_ID_RC_CHANNELS, int(1e6 / RC_HZ), 0, 0, 0, 0, 0)

    def throttle(self):
        """RC throttle PWM, or None if unknown. Dry-run: down on the ground, centre in the air."""
        d = self.drone
        if self.cfg.dry_run:
            return 1500 if d.armed() and d.rel_alt > 0.5 else 1000
        if self.rc is None or time.time() - self.rc[1] > 2.0:
            return None
        return self.rc[0]

    def anchor(self):
        """(lat0, lon0, n0, e0): the drone's GPS position and LOCAL_POSITION_NED at the same moment."""
        d = self.drone
        if self.cfg.dry_run:
            lat, lon, _ = dry_start(self.cfg)
            return lat, lon, d.lx, d.ly
        end = time.time() + 5.0
        while time.time() < end:
            d.pump()
            if self.pos_ll is not None and time.time() - self.pos_ll[2] < 1.0:
                return self.pos_ll[0], self.pos_ll[1], d.lx, d.ly
            time.sleep(0.05)
        raise Abort("no fresh GLOBAL_POSITION_INT (lat / lon) - cannot place the fence")

    def make_plan(self):
        c, d, log = self.cfg, self.drone, self.log
        if d.heading is None:
            raise Abort("heading unknown (no GLOBAL_POSITION_INT hdg) - cannot place WP 1")
        lat0, lon0, n0, e0 = self.anchor()
        plan = build_plan(c, lat0, lon0, n0, e0, (d.lx, d.ly), d.heading)
        for n in plan.notes:
            log.info(f"plan: {n}")
        if plan.errors:
            raise Abort("plan refused: " + "; ".join(plan.errors))
        write_plan(c, plan, log)
        self.plan = plan

    def recheck(self):
        bad = super().recheck()
        c = self.cfg
        if not c.dry_run:
            self.request_rc()                       # a lost SET_MESSAGE_INTERVAL is asked again
        pwm = self.throttle()
        if c.require_throttle_low:
            if pwm is None:
                bad.append(f"RC throttle unknown (no RC_CHANNELS ch{c.throttle_channel}) - is the transmitter on?")
            elif pwm > c.throttle_low_max_pwm:
                bad.append(f"RC throttle at {pwm} us: put the throttle stick DOWN (<= {c.throttle_low_max_pwm})")
        try:
            self.make_plan()                        # with the position right before arming
        except Abort as exc:
            bad.append(str(exc))
        return bad

    def takeoff(self):
        self.make_plan()
        self.home = (self.drone.lx, self.drone.ly)
        super().takeoff()

    # ------------------------------------------------------------ helpers
    def set_state(self, new, reason):
        super().set_state(new, reason)
        if new == WP:
            self.wp_t0 = time.time()
        elif new == SEARCH:                         # as test_match_drop.py: a lost QR must be re-confirmed
            self.vision.ver = HM.Verifier(self.vision.ref)      # as the SAME QR (fresh votes) before aligning again
            self.est, self.misses = None, self.cfg.lost_results

    def update_centre(self):
        """REGISTER, centring: follow the QR nearest the drone (then always the same one) and count the vision
        results in a row with the drone within register_centre_radius_m of it."""
        c, d = self.cfg, self.drone
        seen = [self.to_ned(f, r) for f, r, down in getattr(self.out, "seen", [])
                if d.rel_alt <= 0.5 or abs(down - d.rel_alt) <= c.max_height_err * d.rel_alt]
        if not seen:
            self.reg_centred = 0
            return
        ref = self.reg_hold or (d.lx, d.ly)
        p = min(seen, key=lambda q: math.hypot(q[0] - ref[0], q[1] - ref[1]))
        if self.reg_hold is not None and math.hypot(p[0] - ref[0], p[1] - ref[1]) > c.trigger_radius_m:
            self.reg_centred = 0                    # only another QR in view: keep following the first one
            return
        self.reg_hold = p if self.reg_hold is None else (0.5 * (ref[0] + p[0]), 0.5 * (ref[1] + p[1]))
        err = math.hypot(self.reg_hold[0] - d.lx, self.reg_hold[1] - d.ly)
        self.reg_centred = self.reg_centred + 1 if err < c.register_centre_radius_m else 0

    def update_clear(self, new):
        """CLEAR (test_match_drop.py): matching starts only once the reference QR has left the view for clear_s.
        Out of view = not inside the camera footprint by its registered position, AND no QR detected within
        exclude_radius_m of that position (without a position: no QR detected at all)."""
        if self.cleared or not new or self.out is None or self.vision.ref is None or self.vision.mode != "clear":
            return
        c, d, now = self.cfg, self.drone, time.time()
        if self.ref_ned is not None:
            seen = [self.to_ned(f, r) for f, r, _ in getattr(self.out, "seen", [])]
            ref_in_view = (in_view(self.ref_ned, (d.lx, d.ly), d.heading, footprint_half(c, max(d.rel_alt, 1.0)),
                                   c.qr_size_m / 2)
                           or any(math.hypot(p[0] - self.ref_ned[0], p[1] - self.ref_ned[1]) < c.exclude_radius_m
                                  for p in seen))
        else:
            ref_in_view = len(self.out.boxes) > 0
        if ref_in_view:
            self.clear_t = None
        elif self.clear_t is None:
            self.clear_t = now
        elif now - self.clear_t >= c.clear_s:
            self.cleared = True
            self.vision.set_mode("match")           # fresh matcher: only frames from now on count
            self.trig, self.trig_n = None, 0
            self.log.info(f"CLEAR: reference QR out of view for {c.clear_s} s - QR matching starts")

    def abnormal(self, reason):
        raise Abort(f"ABNORMAL: {reason}")

    def goto(self, target, speed, dt, slow_dist=None):
        """Fly towards target (n, e) at up to `speed`, slowing over the last metres; heading held.
        Returns the distance to the target."""
        d, c = self.drone, self.cfg
        dn, de = target[0] - d.lx, target[1] - d.ly
        dist = math.hypot(dn, de)
        sp = 0.0 if dist < 0.02 else min(speed, max(MIN_SPEED, SLOW_GAIN * (dist if slow_dist is None else slow_dist)))
        vn, ve = (0.0, 0.0) if sp == 0.0 else (dn / dist * sp, de / dist * sp)
        h = math.radians(d.heading)
        fwd, right = vn * math.cos(h) + ve * math.sin(h), -vn * math.sin(h) + ve * math.cos(h)
        self.send(slew(self.vx, fwd, c.accel * dt), slew(self.vy, right, c.accel * dt))
        return dist

    def excluded(self, fwd, right):
        """Vision thread: True for the registered QR and for every rejected QR."""
        if self.is_reference(fwd, right):
            return True
        if not self.rejected or self.drone.heading is None:
            return False
        n, e = self.to_ned(fwd, right)
        return any(math.hypot(n - r[0], e - r[1]) < self.cfg.reject_radius_m for r in self.rejected)

    def seen_ned(self):
        """(n, e) of the QRs in the newest vision result, inside the fence (+ margin), at a plausible height."""
        c, d = self.cfg, self.drone
        res = []
        for fwd, right, down in getattr(self.out, "seen", []):
            if d.rel_alt > 0.5 and abs(down - d.rel_alt) > c.max_height_err * d.rel_alt:
                continue
            p = self.to_ned(fwd, right)
            if outside_dist(p, self.plan.fence) <= c.qr_in_fence_margin_m:
                res.append(p)
        return res

    def check_limits(self):
        c, d = self.cfg, self.drone
        if self.home is not None:
            dist = math.hypot(d.lx - self.home[0], d.ly - self.home[1])
            if dist > c.max_dist_from_home_m:
                self.abnormal(f"{dist:.1f} m from the take-off point (max {c.max_dist_from_home_m} m)")
        on_lanes = self.state in QR_STATES or (self.state == WP and self.wp_i < len(self.plan.wps)
                                               and self.plan.wps[self.wp_i].search)
        if on_lanes:
            out = outside_dist((d.lx, d.ly), self.plan.fence)
            if out > c.fence_margin_m:
                self.abnormal(f"{out:.1f} m outside the fence (max {c.fence_margin_m} m)")

    def throttle_warning(self):
        c, now = self.cfg, time.time()
        if now - self._thr_warn_t < THROTTLE_WARN_S:
            return
        pwm = self.throttle()
        if pwm is None or not c.throttle_centre_min_pwm <= pwm <= c.throttle_centre_max_pwm:
            self._thr_warn_t = now
            self.log.warning(f"RC throttle {'unknown' if pwm is None else pwm}: put it at CENTRE, so a switch to "
                             f"POSHOLD holds the altitude")

    def start_check(self):
        """QR_CHECK: only votes from here on count (fresh matcher history)."""
        self.vision.ver = HM.Verifier(self.vision.ref)
        self.est, self.misses = None, self.cfg.lost_results
        self.set_state(QR_CHECK, f"over the QR at N {self.qr_target[0]:.2f} E {self.qr_target[1]:.2f} - "
                                 f"matching {self.cfg.check_s} s")

    def reject(self, why):
        self.rejected.append(self.qr_target)
        self.checks_done += 1
        self.trig, self.trig_n = None, 0
        self.set_state(RETURN, f"WRONG QR ({why}) - ignored from now on, back to the lane "
                               f"({self.checks_done}/{self.cfg.max_checks} checks)")

    def same_qr(self):
        return not self.lost() and not self.ref_seen_again()

    # ------------------------------------------------------------ state machine
    def step(self, dt, new):
        c, d = self.cfg, self.drone
        self.check_limits()
        self.throttle_warning()
        if d.heading is None:
            self.zero("heading unknown - holding")
            return False

        off = self.gimbal.off_for() if self.gimbal is not None and self.uses_vision() else 0.0
        if off > 0:
            if off > c.gimbal_lost_abort_s:
                self.abnormal(f"camera not looking down for {off:.1f} s (pitch {self.gimbal.pitch:.1f} deg)")
            self.est, self.misses = None, c.lost_results
            self.zero(f"camera not looking down (pitch {self.gimbal.pitch:.1f} deg): holding, re-commanding")
            return False

        if self.state == START_HOVER:
            self.zero(f"hover {self.elapsed():.1f} / {c.start_hover_s} s")
            if self.elapsed() >= c.start_hover_s:
                self.wp_i = 1
                self.set_state(WP, f"hovered {c.start_hover_s} s - to point 2 (reference QR), "
                                   f"{c.point2_fr_m[0]:+.1f} m forward {c.point2_fr_m[1]:+.1f} m right")
            return False

        if self.state == WP:
            return self.step_wp(dt, new)

        if self.state == REGISTER:
            # hold position (not only zero velocity: GPS drift would carry the drone away) over point 2, then over
            # the reference QR once it is centred, until the reference is taken - nothing else happens before that
            self.goto(self.reg_hold or self.reg_point, REGISTER_HOLD_SPEED, dt)
            if self.elapsed() < c.register_settle_s:
                self.note = f"settling {self.elapsed():.1f} / {c.register_settle_s} s before registering"
                return False
            now = time.time()
            if self.reg_phase is None:              # 1) CENTRE over the reference QR
                self.reg_phase, self.reg_t0 = "centre", now
                self.vision.set_mode("locate")
                self.log.info(f"REGISTER: hovered {c.register_settle_s} s at {d.rel_alt:.1f} m over point 2 - "
                              f"centring over the reference QR (within {c.register_centre_radius_m} m)")
            waited = now - self.reg_t0
            if self.reg_phase == "centre":
                if new:
                    self.update_centre()
                if self.reg_hold is None:
                    why = "looking for the reference QR (none located yet) - holding over point 2"
                else:
                    err = math.hypot(self.reg_hold[0] - d.lx, self.reg_hold[1] - d.ly)
                    why = f"centring over the QR: {err:.2f} m ({self.reg_centred}/{c.register_centre_results})"
                if self.reg_centred >= c.register_centre_results:
                    self.reg_phase = "views"                     # 2) VIEWS of the centred QR
                    self.vision.set_mode("register")
                    self.log.info(f"REGISTER: centred over the reference QR after {waited:.1f} s - taking "
                                  f"{HM.REG_SHOTS} sharp views of it (the QR nearest the image centre)")
                    return False
            elif self.vision.ref is None:
                why = (self.out.note if self.out is not None and self.out.note else "waiting for views")
            else:
                why = ""
            if self.vision.ref is None:
                self.note = why
                if now - self._reg_log_t >= 2.0:
                    self._reg_log_t = now
                    self.log.info(f"REGISTER {waited:.0f} / {c.register_timeout_s} s: {why}")
                if waited > c.register_timeout_s:
                    return self.land(f"REFERENCE QR NOT TAKEN in {c.register_timeout_s} s ({why}) - landing in place")
                return False
            self.save_reference()
            if self.ref_ned is None and self.reg_hold is not None:
                self.ref_ned = self.reg_hold        # no pose on the last view: the centred position is the QR's
                self.log.info(f"reference QR position from the centring: N {self.ref_ned[0]:.2f} E {self.ref_ned[1]:.2f}")
            self.vision.exclude = self.excluded     # the registered QR and the rejected ones never take part
            self.vision.set_mode("clear")           # matching only once the reference is out of view
            self.cleared, self.clear_t, self.clear_wait_t = False, None, None
            self.log.warning(f"REFERENCE QR TAKEN ({self.vision.ref.n}x{self.vision.ref.n} modules) - "
                             f"WP {self.wp_i}: transit to lane 1, matching starts once it is out of view")
            self.set_state(WP, "reference taken")
            return False

        if self.state == STOPPING:
            self.zero(f"QR seen - stopping {self.elapsed():.1f} / {c.stop_s} s")
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR confirmed: fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
            elif self.elapsed() >= c.stop_s:
                self.set_state(APPROACH, f"flying over the QR at N {self.qr_target[0]:.2f} E {self.qr_target[1]:.2f}")
            return False

        if self.state == APPROACH:
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR confirmed: fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return False
            if new:                                 # follow the QR's measured spot
                near = [p for p in self.seen_ned()
                        if math.hypot(p[0] - self.qr_target[0], p[1] - self.qr_target[1]) < c.trigger_radius_m]
                if near:
                    p = min(near, key=lambda q: math.hypot(q[0] - self.qr_target[0], q[1] - self.qr_target[1]))
                    self.qr_target = (0.5 * self.qr_target[0] + 0.5 * p[0], 0.5 * self.qr_target[1] + 0.5 * p[1])
            if self.elapsed() > c.approach_timeout_s:
                self.reject(f"not reached in {c.approach_timeout_s} s")
                return False
            dist = self.goto(self.qr_target, c.approach_speed, dt)
            self.note = f"approach QR: {dist:.2f} m"
            if dist < c.approach_radius_m:
                self.zero()
                self.start_check()
            return False

        if self.state == QR_CHECK:
            self.zero(f"checking QR {self.elapsed():.1f} / {c.check_s} s")
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR: fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
            elif self.elapsed() >= c.check_s:
                self.reject(f"no match in {c.check_s} s")
            return False

        if self.state == RETURN:
            if self.elapsed() > c.return_timeout_s:
                self.abnormal(f"not back on the lane in {c.return_timeout_s} s")
            dist = self.goto(self.resume, c.return_speed, dt)
            self.note = f"back to the lane: {dist:.2f} m"
            if dist < c.return_tol_m:
                self.set_state(WP, f"back on the lane - WP {self.wp_i}")
            return False

        if self.state == SEARCH:                    # re-MATCH: the QR must be confirmed as the SAME QR again
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR re-confirmed at fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return False
            if self.elapsed() > c.search_timeout_s:
                self.abnormal(f"same QR lost and not re-confirmed in {c.search_timeout_s} s")
            self.zero("QR lost: hovering, re-matching it against the reference")
            return False

        if self.state in (ALIGN, DROP_HOLD):
            if self.lost():
                self.set_state(SEARCH, f"QR lost during {self.state} - hovering, it must be re-confirmed as the "
                                       f"same QR within {c.search_timeout_s} s")
                return False
            if self.state == ALIGN and self.elapsed() > c.align_timeout_s:
                self.abnormal(f"align timeout {c.align_timeout_s} s")
            if self.misses:
                self.zero("QR missed this frame, holding")
                return False
            self.send(*self.control(dt))
            if not new:
                return False
            e = self.err()
            if self.state == ALIGN:
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
                if self.aligned_count >= c.align_results:
                    self.set_state(DROP_HOLD, f"within {c.align_radius_m} m for {self.aligned_count} frames "
                                              f"(error {e:.2f} m) at {d.rel_alt:.1f} m - holding {c.drop_hold_s} s")
            elif e > c.realign_radius_m:
                self.set_state(ALIGN, f"error {e:.2f} m > {c.realign_radius_m} m - re-align")
            elif self.elapsed() >= c.drop_hold_s:
                return self.deliver(f"held {c.drop_hold_s} s over the QR at {d.rel_alt:.2f} m")
            return False

        return False

    def step_wp(self, dt, new):
        c, d, wps = self.cfg, self.drone, self.plan.wps
        if self.wp_i >= len(wps):
            return self.rtl("all lanes searched - the same QR was not found")
        wp = wps[self.wp_i]
        if wp.leg not in ("takeoff", "register") and self.vision.ref is None:
            return self.land("no reference QR - never flying on without it, landing in place")   # cannot happen
        self.update_clear(new)

        if wp.search and not self.cleared:          # matching has not started yet: fly on, it starts once the
            self.clear_wait_t = self.clear_wait_t or time.time()     # reference is out of view (whatever is
            waited = time.time() - self.clear_wait_t                 # passed meanwhile is still in view behind)
            if waited > c.clear_timeout_s:
                self.abnormal(f"reference QR still in view {c.clear_timeout_s} s after the start of {wp.leg}")

        if wp.search and self.cleared:
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR confirmed on {wp.leg}: fwd {self.est[0]:+.2f} m, "
                                      f"right {self.est[1]:+.2f} m")
                return False
            if new and self.checks_done < c.max_checks:
                seen = self.seen_ned()
                if seen:
                    p = min(seen, key=lambda q: math.hypot(q[0] - d.lx, q[1] - d.ly))
                    if self.trig is not None and math.hypot(p[0] - self.trig[0], p[1] - self.trig[1]) < c.trigger_radius_m:
                        self.trig_n += 1
                        self.trig = (0.5 * (self.trig[0] + p[0]), 0.5 * (self.trig[1] + p[1]))
                    else:
                        self.trig, self.trig_n = p, 1
                else:
                    self.trig, self.trig_n = None, 0
                if self.trig_n >= c.trigger_results:
                    self.resume, self.qr_target = (d.lx, d.ly), self.trig
                    self.trig, self.trig_n = None, 0
                    self.set_state(STOPPING, f"QR seen on {wp.leg} at N {self.qr_target[0]:.2f} "
                                             f"E {self.qr_target[1]:.2f} - stopping to check it")
                    return False

        dist = math.hypot(wp.n - d.lx, wp.e - d.ly)
        if dist < (c.wp_arrive_m if wp.stop else c.wp_accept_m):
            self.wp_i += 1
            self.wp_t0 = time.time()
            if wp.stop:
                self.log.info(f"WP {self.wp_i - 1}: end of {wp.leg} reached")
            if wp.leg == "register" and wp.stop:    # WP 1: nothing else happens before the reference is taken
                self.zero()
                self.reg_point = (wp.n, wp.e)
                self.reg_hold, self.reg_phase, self.reg_centred = None, None, 0
                self.set_state(REGISTER, f"WP {self.wp_i - 1} = point 2 (reference QR) - holding over it "
                                         f"{c.register_settle_s} s, then taking the reference QR below")
            return False
        speed = c.lane_speed if wp.search else c.transit_speed
        # time allowed for this waypoint: wp_timeout_s plus 1.5 x the time its leg takes (a long leg between two of
        # the 6 points takes longer than wp_timeout_s by itself)
        prev = wps[self.wp_i - 1]
        allowed = c.wp_timeout_s + 1.5 * math.hypot(wp.n - prev.n, wp.e - prev.e) / speed
        if time.time() - self.wp_t0 > allowed:
            self.abnormal(f"WP {self.wp_i} ({wp.leg}) not reached in {allowed:.0f} s ({dist:.2f} m to go)")
        # slow down only before the stop waypoint at the end of the leg, not at every 1 m waypoint
        to_stop, j = dist, self.wp_i
        while not wps[j].stop:
            to_stop += math.hypot(wps[j + 1].n - wps[j].n, wps[j + 1].e - wps[j].e)
            j += 1
        self.goto((wp.n, wp.e), speed, dt, slow_dist=to_stop)
        self.note = f"WP {self.wp_i}/{len(wps) - 1} {wp.leg}: {dist:.2f} m"
        return False

    def alt_hold_target(self):
        return None if self.state in (RTL,) else self.cfg.alt

    def uses_vision(self):
        return self.state not in (PAYLOAD_DELIVERY, RTL)

    # ------------------------------------------------------------ payload / end
    def deliver(self, reason):
        c = self.cfg
        self.zero()
        self.set_state(PAYLOAD_DELIVERY, f"{reason} - lowering {c.lower_time_s} s, settling {c.settle_s} s, "
                                         f"retracting {c.raise_time_s} s at {self.drone.rel_alt:.1f} m")
        self.spool.deliver(self.delivery_interlock, self.delivery_tick)
        self.log.info("payload delivered, rope retracted")
        return self.rtl("payload delivered")

    def rtl(self, reason):
        self.zero()
        self.set_state(RTL, f"{reason} - RTL")
        self.drone.rtl()
        return True

    def emergency(self, reason):
        """Abnormal / Ctrl-C / error: spool neutral, zero velocity, POSHOLD for the pilot. Only while WE own the
        vehicle (GUIDED + armed): a mode the pilot or the FC chose is never overridden."""
        c, d, log = self.cfg, self.drone, self.log
        if self.spool is not None:
            self.spool.stop()
        log.error(f"ABORT: {reason}")
        if d is None:
            return
        try:
            d.pump()
            if d.flightmode != "GUIDED" or not d.armed():
                log.info(f"mode {d.flightmode}, armed={d.armed()} - not commanding anything")
                return
            for _ in range(3):
                d.send_body_velocity(0.0, 0.0, 0.0, 0.0)
                time.sleep(0.05)
            if self.to_poshold():
                pwm = self.throttle()
                log.warning(f"POSHOLD - PILOT TAKE OVER (RC throttle {'unknown' if pwm is None else pwm}; "
                            f"centre = hold altitude)")
            elif c.poshold_fail_action == "land":
                log.error("POSHOLD refused - commanding LAND")
                d.command_mode("LAND")
            else:
                log.error("POSHOLD refused - holding in GUIDED (setpoints stopped): pilot must take over")
        except Exception as exc:
            log.error(f"emergency command failed: {exc}")

    def to_poshold(self, timeout=3.0):
        d = self.drone
        d.expected_mode = None
        t0, last = time.time(), 0.0
        while time.time() - t0 < timeout:
            if time.time() - last >= 0.5:           # re-sent: one packet can be lost on the HM30 link
                d.command_mode("POSHOLD")
                last = time.time()
            d.pump()
            if d.flightmode == "POSHOLD":
                return True
            if d.flightmode != "GUIDED":            # the pilot / FC chose a mode meanwhile: keep it
                self.log.warning(f"mode is now {d.flightmode} - not changing it")
                return True
            time.sleep(0.05)
        return False

    def show(self):
        if self.state == "PREFLIGHT" and self.drone is not None and self.out is not None:
            now = time.time()                       # waiting for GO: the flight loop does not write the CSV yet
            if now - self._tick_t >= 1.0 / self.cfg.loop_hz:
                self._tick_t = now
                self.log_row(now, now - self.out.ts, False)
        if self.plan is not None and self.state in (WP, STOPPING, APPROACH, QR_CHECK, RETURN) and not self.note:
            self.note = f"WP {self.wp_i}/{len(self.plan.wps) - 1}   rejected QRs {len(self.rejected)}"
        super().show()


# =====================================================================
# --plan-only / --camera-test
# =====================================================================
def plan_only(cfg, log):
    lat, lon, heading = dry_start(cfg)
    plan = build_plan(cfg, lat, lon, 0.0, 0.0, (0.0, 0.0), heading)
    for n in plan.notes:
        log.info(f"plan: {n}")
    log.info(f"take-off (simulated) at {lat:.7f}, {lon:.7f}, heading {heading:.1f} deg")
    for i, w in enumerate(plan.wps):
        la, lo = plan.ll(w.n, w.e)
        log.info(f"  WP {i:3d} {w.leg:9s} N {w.n:+6.2f} E {w.e:+6.2f}  {la:.7f} {lo:.7f}"
                 f"{'  stop' if w.stop else ''}{'  search' if w.search else ''}")
    if plan.errors:
        for e in plan.errors:
            log.error(f"PLAN CHECK: {e}")
        log.error("PLAN CHECK FAILED")
        return 1
    write_plan(cfg, plan, log)
    log.info("PLAN CHECK PASSED")
    return 0


def camera_test(cfg, log):
    """Gimbal down, live picture with the QR boxes and their solvePnP height. No drone link."""
    set_gimbal_pitch(cfg, log)
    vision = Vision(cfg, None, log)
    cam = CameraStream(cfg.camera, cfg.frame_width, cfg.frame_height, loop=cfg.loop_video)
    if not cam.wait_first_frame(cfg.preflight_camera_timeout):
        log.error(f"camera: no frame in {cfg.preflight_camera_timeout} s ({cam.error})")
        return 1
    log.info("camera test: q in the window = quit")
    last = 0.0
    try:
        while True:
            frame, ts = cam.read()
            if frame is None or ts == last:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last = ts
            t0 = time.perf_counter()
            boxes, confs = vision.detect(frame)
            ms = 1000 * (time.perf_counter() - t0)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            K = vision.pnp.K(w, h)
            img = frame.copy()
            if hasattr(HM, "find_tags"):            # run_mission.py target 'apriltag': every tag read + its ID
                t0 = time.perf_counter()
                tags = HM.find_tags(gray, boxes)
                ms += 1000 * (time.perf_counter() - t0)
                boxes = [t["box"] for t in tags]
                for t in tags:
                    pose = vision.pnp.solve(t["quad"], w, h)
                    col = GREEN if t["id"] is not None else AMBER
                    txt = (f"id {t['id']}" if t["id"] is not None else "YOLO box, no ID") + \
                          f"  {HM.quad_side(t['quad']):.0f}px"
                    if pose is not None:
                        fwd, right, down = cam_to_body(pose["t"], cfg.gimbal_pitch_deg, cfg.image_rotated_180)
                        txt += f"  height {down:.2f} m  fwd {fwd:+.2f} right {right:+.2f}"
                    cv2.polylines(img, [t["quad"].astype(np.int32)], True, col, 2)
                    put(img, txt, (int(t["box"][0]), max(20, int(t["box"][1]) - 8)), col, 0.6)
                confs = []
            for b, cf in zip(boxes, confs):
                x1, y1, x2, y2 = [int(v) for v in b]
                quad, _ = HM.get_quad(gray, b)
                pose = vision.pnp.solve(quad, w, h) if quad is not None else None
                txt = f"{cf:.2f}  {x2 - x1}px"
                if pose is not None:
                    fwd, right, down = cam_to_body(pose["t"], cfg.gimbal_pitch_deg, cfg.image_rotated_180)
                    txt += f"  height {down:.2f} m  fwd {fwd:+.2f} right {right:+.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), GREEN if pose is not None else AMBER, 2)
                put(img, txt, (x1, max(20, y1 - 8)), GREEN if pose is not None else AMBER, 0.6)
            cv2.drawMarker(img, (int(K[0, 2]), int(K[1, 2])), (0, 0, 0), cv2.MARKER_CROSS, 90, 5)
            put(img, f"CAMERA TEST  {w}x{h}  cam {cam.fps:.1f} fps  age {1000 * cam.age():.0f} ms  vision {ms:.0f} ms",
                (15, 32), WHITE, 0.7)
            put(img, f"{len(boxes)} QR   a {cfg.qr_size_m} m QR at {cfg.alt} m = {cfg.qr_size_m * K[0, 0] / cfg.alt:.0f} px"
                     f"   q = quit", (15, 62), WHITE if len(boxes) else RED, 0.7)
            cv2.imshow("qr_lane_mission camera test", fit_display(img))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
    return 0


# =====================================================================
# MAIN
# =====================================================================
def main():
    mode = None
    for flag in ("--plan-only", "--camera-test"):
        if flag in sys.argv:
            sys.argv.remove(flag)
            mode = flag
    cfg = base.parse_config(LaneConfig, __doc__)
    log = setup_logging(cfg.log_dir, LaneMission.NAME)
    if mode == "--plan-only":
        sys.exit(plan_only(cfg, log))
    if mode == "--camera-test":
        sys.exit(camera_test(cfg, log))
    log.info("config: " + json.dumps(asdict(cfg)))
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    m = LaneMission(cfg, log)
    try:
        if m.run() is False:
            log.info("quit before takeoff - nothing was flown")
        else:
            log.info("mission finished")
    except PilotTookOver as e:
        log.warning(f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
    except Abort as e:
        m.emergency(str(e))
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
    finally:
        m.close()


if __name__ == "__main__":
    main()
