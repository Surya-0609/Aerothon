#!/usr/bin/env python3
"""
run_mission.py  --  SAE AeroTHON 2026, Team VaanYukthi.   THE FINAL MISSION.  THE ONLY FILE YOU RUN.

Start it early: it loads everything ONCE (YOLO + CUDA warm-up, camera, gimbal, MAVLink link, GPS, spool, the SkyScan
field), checks, and then waits:

    >>> READY. Type GO to ARM AND FLY (--fly), Q to quit:          (RC THROTTLE DOWN; centre it after take-off)

     1. TAKEOFF      GUIDED, arm, take off to 5 m. HOME = where the drone is powered / armed (ArduPilot HOME, RTL)
     2. REFERENCE    fly ref_dist_m (1 m) along the nose, hold there and take 8 sharp views of the QR nearest the
                     picture centre (no centring, no hold)
     3. GREEN        green GROUND board (entry corridor): camera straight ahead, 45 deg down (never turned), 1 m
                     diagonally forward-left (nose kept forward), then 3.5 m forward, looking for it during both;
                     slide sideways until the board is ahead of the nose, straight
                     down to 2 m, fly 7 m forward through the first corridor.
                     NOT found / not aligned: corridor SKIPPED - at 5 m straight to the start of lane 1, climb there
     4. CLIMB        up to the search altitude (10 m), camera straight down
     5. ZIGZAG       SkyScan lanes over the field (fields.json, generated automatically), flown by the Pixhawk in
                     AUTO at 1.5 m/s (uploaded before GO; AUTO refused -> GUIDED lanes). Every frame:
                       QR seen    -> GUIDED: stop, fly over it, compare with the reference
                                       same  -> centre (0.25 m) at 10 m, straight down to 5 m, centre again,
                                                drop the payload, climb back to 10 m
                                       wrong -> back to where it stopped, AUTO again (that QR is ignored)
                       RED ZONE on the path -> GUIDED: stop 0.75 m before it, dash straight across at 4.5 m/s,
                                               1 m past it AUTO again (no SkyScan bypass / re-plan)
                       picture lost         -> GUIDED hover, AUTO again when it is back
     6. CORNER 4     to the end of the final lane, then fence corner 4 (3 m inside), down to 5 m
     7. BLUE         blue GROUND board (exit corridor): nose back to the take-off heading, then the same as the green
                     one, then 7 m forward. NOT found / not aligned: corridor SKIPPED, RTL at once
     8. RTL

No failsafes in the script (Mission Planner / ArduPilot have them). It still:
  * stops sending at once if the pilot switches mode on the RC or the radio failsafe triggers;
  * HOVERS while the camera picture is lost or old, and carries on when it comes back (also telemetry). An old
    vision RESULT (slow processing) only holds the drone while it centres over the QR; everywhere else it flies to
    ground positions and keeps going;
  * on Ctrl-C / q / an error: stops and hovers in GUIDED (no mode change) - take over on the RC.
Something not found (reference QR, a banner, the right QR) -> that step is skipped and the mission goes on.

    python run_mission.py --plan-only                 # field + zigzag waypoints, writes plan/, exits
    python run_mission.py --camera-test qr            # nadir camera, QR boxes + height        (also: green, blue)
    python run_mission.py                             # DRY-RUN: simulated drone, real camera, type GO
    python run_mission.py --camera test.mp4 --loop-video
    python run_mission.py --fly                       # REAL FLIGHT
Settings: config/mission_config.json, config/fields.json, drone_config.json (link, spool).
"""
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from dataclasses import field as dc_field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "skyscan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qr_pnp_align as base  # noqa: E402
from qr_pnp_align import (ALIGN, HM, SEARCH, Display, Vision, VisionOut, cam_to_body, put, recent_messages,  # noqa: E402
                          setup_logging)
from banner_detector import AMBER, GREEN, RED, WHITE  # noqa: E402
from drone_control import (DO_CHANGE_SPEED, FRAME_REL_ALT, NAV_LOITER_UNLIM, NAV_WAYPOINT, DroneConfig,  # noqa: E402
                           PilotTookOver, mission_item)
import final_qr_mission as FQ  # noqa: E402
from final_qr_mission import REGISTER, FinalConfig, FinalMission  # noqa: E402
from green_banner_align import Abort, clamp, slew  # noqa: E402
import qr_lane_mission as QL  # noqa: E402
import tag_matcher as TM  # noqa: E402
from qr_lane_mission import (APPROACH, QR_CHECK, RETURN, STOPPING, LaneMission, LaneVision, Waypoint,  # noqa: E402
                             ll_to_ne, ne_to_ll, outside_dist)
import green_banner_side as GB  # noqa: E402
from spool_servo import PWM_NEUTRAL, SpoolError, SpoolServo  # noqa: E402
import config as SKY  # noqa: E402  (skyscan/config.py: defaults, overridden from the JSON files below)
import geo_utils as G  # noqa: E402
import path_planner as PP  # noqa: E402
import redzone as RZ  # noqa: E402
from camera import Camera as SkyCamera, Pose as SkyPose  # noqa: E402

CONFIG_FILE = os.path.join(HERE, "config", "mission_config.json")
FIELDS_FILE = os.path.join(HERE, "config", "fields.json")
DASH_MAX_SPEED = 5.0        # m/s, hard limit of the red-zone dash (every other state: base.HARD_MAX_SPEED)
CLIMB_MAX = 1.0             # m/s, hard limit of a commanded climb
NADIR = (0.0, -90.0)        # (look_left_deg, pitch_deg) for the QR / zigzag / red zone

START_HOVER, REF_MOVE, CLIMB, ROUTE, RED_STOP, RED_DASH = "START_HOVER", "REF_MOVE", "CLIMB", "ROUTE", "RED_STOP", "RED_DASH"
DROP_DESCEND, DROP_ALIGN, DROP_HOLD, PAYLOAD, DROP_CLIMB, RTL = (
    "DROP_DESCEND", "DROP_ALIGN", "DROP_HOLD", "PAYLOAD_DELIVERY", "DROP_CLIMB", "RTL")
AUTO_LANE, AUTO_HOLD = "AUTO_LANE", "AUTO_HOLD"
TO_LANES = "TO_LANES"       # green board not found: at 5 m straight to the start of lane 1 (no entry corridor)
# corridor by GPS waypoints (green_corridor / blue_corridor): descend before it, AUTO through it, a little past the end
CORR_DOWN, CORR_AUTO, CORR_GUIDED, CORR_EXIT = "CORRIDOR_DOWN", "CORRIDOR_AUTO", "CORRIDOR_GUIDED", "CORRIDOR_EXIT"
CORR_LOOK, CORR_MOVE = "CORRIDOR_LOOK", "CORRIDOR_MOVE"     # minimal alignment: measure the board, to the corrected WP1
CORRIDOR_BLIND = (CORR_MOVE, CORR_DOWN, CORR_AUTO, CORR_GUIDED, CORR_EXIT)    # flown without the camera
CORRIDOR_STATES = (CORR_LOOK,) + CORRIDOR_BLIND
CORRIDOR_MAX_DIST_M = 300.0     # a corridor waypoint farther than this from the take-off point = wrong coordinates
CORRIDOR_ARRIVE_M = 0.5         # AUTO corridor: at the last waypoint when this close (it holds there: NAV_LOITER_UNLIM)
CORRIDOR_HOLD_WAIT_S = 10.0     # ...or this long after the last waypoint was reached
FC_PARAMS = ("WPNAV_RADIUS", "PRX1_TYPE", "AVOID_ENABLE", "AVOID_MARGIN", "OA_TYPE", "OA_MARGIN_MAX")   # read + logged
YAW_RATE_MAX = 30.0         # deg/s: turning back to the take-off heading before a board search (AUTO turns the nose)
BATCH_MIN_PX_PER_MODULE = 1.8   # batch reject: a QR smaller than this in the picture is never judged (0.8 m QR at
                                # 10 m on the 1280 px stream: ~2.0 px per module)
FIRST_LANE_SEQ = 2          # uploaded mission: 0 home, 1 DO_CHANGE_SPEED, 2.. the lane waypoints
QR_FLOW = (STOPPING, APPROACH, QR_CHECK, RETURN, ALIGN, SEARCH, DROP_DESCEND, DROP_ALIGN, DROP_HOLD, DROP_CLIMB)
CENTRING = (ALIGN, DROP_ALIGN, DROP_HOLD)      # the only states held when the vision result is old
RED_LOOK = (ROUTE, RED_STOP, RETURN)           # the only states the red-zone detector runs in
# Python switches threads every 5 ms by default: the camera decoder thread then waits behind the vision thread's
# Python work (QR corners, matching) and frames arrive late (flight 2026-10-29: 25 -> 3 fps while a QR was in view)
SWITCH_INTERVAL_S = 0.001


# =====================================================================
# CONFIG
# =====================================================================
@dataclass
class BannerParams:
    """One ground board (green / blue): detector + flight settings (section green_banner / blue_banner)."""
    h_lo: int = 60
    h_hi: int = 82
    s_lo: int = 120
    s_hi: int = 255
    v_lo: int = 40
    v_hi: int = 255
    proc_width: int = 960
    blur: int = 5
    open_k: int = 3
    close_k: int = 11
    min_area_px: int = 40
    min_rectangularity: float = 0.65
    min_solidity: float = 0.80
    board_length_m: float = 3.45            # coloured part of the 11.5 x 1 ft board (136 x 10 in)
    board_width_m: float = 0.254
    size_tol_frac: float = 0.40
    border_check: bool = True
    border_check_min_px: float = 1.5
    min_border_white: float = 0.30
    white_s_max: int = 70
    white_v_min: int = 140
    max_range_m: float = 12.0
    image_rotated_180: bool = False
    look_left_deg: float = 0.0              # search: camera this far LEFT of the nose (0 = straight ahead, no turn)
    gimbal_pitch_deg: float = -45.0
    search_alt_m: float = 5.0
    shift_dist_m: float = 1.0               # before the forward search: move this far diagonally (0 = no move)...
    shift_left_deg: float = 45.0            # ...this many degrees LEFT of the nose (45 = forward-left, 90 = left);
                                            # the nose keeps facing forward, the board is looked for during the move
    search_dist_m: float = 3.5
    search_speed: float = 0.3
    search_end_wait_s: float = 2.0
    stop_s: float = 1.5
    min_measurements: int = 5
    confirm_results: int = 3
    lost_results: int = 5
    same_board_m: float = 1.5
    pos_ema_alpha: float = 0.3
    kp_vy: float = 0.5
    max_vy: float = 0.3
    kp_hold: float = 0.6
    align_tol_m: float = 0.10
    align_frames: int = 10
    align_timeout_s: float = 30.0
    pass_alt: float = 2.0
    descend_speed: float = 0.3
    alt_tol_m: float = 0.10
    forward_dist_m: float = 7.0
    forward_speed: float = 1.0
    arrive_tol_m: float = 0.25
    # --- where / how the board is searched and passed (used for the blue board) ---
    start_latlon: list = dc_field(default_factory=list)   # [lat, lon]: fly there first (current altitude), search
                                                            # from there; [] = the end of the final lane + corner 4
    heading_deg: float = -1.0               # nose during the search and the pass; -1 = the take-off heading
    pass_auto: bool = False                 # after the descent: pass_wps waypoints straight along the nose, flown in
                                            # AUTO (the flight controller's lidar avoidance), instead of forward_dist_m
                                            # in GUIDED. Upload or AUTO refused -> forward_dist_m in GUIDED
    pass_wps: int = 2                       # waypoints, evenly spaced up to the last one:
    pass_end_latlon: list = dc_field(default_factory=list)  # [lat, lon]: the last one HERE (end of the corridor), the
                                            # others on the straight line from the aligned position to it;
                                            # [] = along the nose, the last one forward_dist_m ahead
    pass_max_m: float = 25.0                # never farther ahead than this
    pass_timeout_s: float = 90.0            # AUTO pass not finished -> stop, hover in GUIDED (take over on the RC)

    @classmethod
    def from_dict(cls, data, name):
        p = cls()
        names = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k.startswith("_"):
                continue                            # a note (e.g. "_readme")
            if k not in names:
                raise ValueError(f"unknown key {k!r} in section {name!r} of {CONFIG_FILE}")
            setattr(p, k, type(getattr(p, k))(v))
        errs = []
        if not 0 <= p.h_lo < p.h_hi <= 179:
            errs.append("h_lo / h_hi")
        if not -90.0 <= p.gimbal_pitch_deg <= -20.0:
            errs.append("gimbal_pitch_deg must be -90..-20 (the board lies on the ground)")
        if not 0.0 <= p.look_left_deg <= 90.0:
            errs.append("look_left_deg must be 0..90")
        if not 0.0 <= p.shift_dist_m <= 5.0 or not 0.0 <= p.shift_left_deg <= 90.0:
            errs.append("shift_dist_m must be 0..5 m, shift_left_deg 0..90")
        if not base.HARD_MIN_ALT + 0.5 <= p.pass_alt < p.search_alt_m <= base.HARD_MAX_ALT:
            errs.append("need 1.5 <= pass_alt < search_alt_m <= 12")
        for k in ("search_speed", "forward_speed", "max_vy"):
            if not 0 < getattr(p, k) <= base.HARD_MAX_SPEED:
                errs.append(f"{k} must be 0..{base.HARD_MAX_SPEED} m/s")
        if not 0 < p.descend_speed <= base.HARD_MAX_DESCENT:
            errs.append(f"descend_speed must be 0..{base.HARD_MAX_DESCENT} m/s")
        if p.start_latlon and (len(p.start_latlon) != 2 or not -90 <= p.start_latlon[0] <= 90
                               or not -180 <= p.start_latlon[1] <= 180):
            errs.append("start_latlon must be [] or [lat, lon]")
        if p.pass_end_latlon and (len(p.pass_end_latlon) != 2 or not -90 <= p.pass_end_latlon[0] <= 90
                                  or not -180 <= p.pass_end_latlon[1] <= 180):
            errs.append("pass_end_latlon must be [] or [lat, lon]")
        if p.heading_deg != -1.0 and not 0.0 <= p.heading_deg < 360.0:
            errs.append("heading_deg must be -1 (take-off heading) or 0..360")
        if not 1 <= p.pass_wps <= 5 or not 0 < p.forward_dist_m <= p.pass_max_m <= 40.0 \
                or not 10.0 <= p.pass_timeout_s <= 300.0:
            errs.append("pass_wps must be 1..5, 0 < forward_dist_m <= pass_max_m <= 40, pass_timeout_s 10..300")
        if errs:
            raise ValueError(f"section {name!r}: " + "; ".join(errs))
        return p


@dataclass
class CorridorParams:
    """One corridor (section green_corridor / blue_corridor), flown through its GPS waypoints instead of looking for the
    ground board: no alignment. 1 m before the start (on the corridor axis start -> last waypoint) the drone descends
    to alt_m, then the Pixhawk flies the waypoints in AUTO; its lidar avoidance (PRX / AVOID / OA, set in Mission
    Planner) keeps it off the walls. enabled false = the ground-board detection + alignment (green_banner /
    blue_banner) instead."""
    enabled: bool = True
    waypoints: list = dc_field(default_factory=list)      # [[lat, lon], ...] in flying order, WP1 first
    start_latlon: list = dc_field(default_factory=list)   # corridor start [lat, lon]; [] = WP1
    entry_before_m: float = 1.0             # descend this far BEFORE the start, on the corridor axis
    alt_m: float = 1.65                     # corridor altitude above HOME (1.5 .. 1.8 m)
    speed: float = 0.7                      # m/s in the corridor (AUTO: DO_CHANGE_SPEED)
    wp_radius_m: float = 2.25               # written into every corridor waypoint. ArduCopter uses WPNAV_RADIUS
                                            # (set it in Mission Planner: 200 .. 250 cm)
    descend_speed: float = 0.3
    exit_extra_m: float = 1.0               # after the last waypoint: this far straight on, then climb / RTL
    timeout_s: float = 120.0                # corridor not finished in this long -> stop, hover in GUIDED, take over
    # minimal alignment (the waypoints may be approximate): over the start, camera straight down, measure the ground
    # board; its centre is on the corridor centre line -> every waypoint is shifted SIDEWAYS by the board's offset
    align: bool = True
    look_start_m: float = 8.0               # the board is looked for (camera straight down) during the flight to the
                                            # start, from this far before it; measured by the arrival -> straight on
    look_alt_m: float = 0.0                 # not measured by the arrival: hover and look at this height (0 = stay at
                                            # the arrival height: green 5 m, blue 10 m)
    look_timeout_s: float = 10.0            # board not measured in this long -> waypoints as typed
    max_shift_m: float = 2.0                # a larger sideways offset is not trusted -> waypoints as typed
    board_offset_m: float = 0.0             # board centre this far RIGHT of the corridor centre line (0 = on it)

    @classmethod
    def from_dict(cls, data, name):
        p = cls()
        names = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k.startswith("_"):
                continue                            # a note (e.g. "_readme")
            if k not in names:
                raise ValueError(f"unknown key {k!r} in section {name!r} of {CONFIG_FILE}")
            setattr(p, k, [list(map(float, q)) for q in v] if k == "waypoints" else
                    [float(q) for q in v] if k == "start_latlon" else type(getattr(p, k))(v))
        errs = []
        if p.enabled:
            if len(p.waypoints) < 2 or any(len(q) != 2 for q in p.waypoints):
                errs.append("waypoints must be at least 2 [lat, lon] points")
            elif any(not (-90 <= q[0] <= 90 and -180 <= q[1] <= 180) for q in p.waypoints):
                errs.append("a waypoint latitude / longitude is out of range")
            if p.start_latlon and len(p.start_latlon) != 2:
                errs.append("start_latlon must be [] or [lat, lon]")
        if not 1.2 <= p.alt_m <= 3.0:
            errs.append("alt_m must be 1.2..3 m")
        if not 0 < p.speed <= base.HARD_MAX_SPEED:
            errs.append(f"speed must be 0..{base.HARD_MAX_SPEED} m/s")
        if not 0 < p.descend_speed <= base.HARD_MAX_DESCENT:
            errs.append(f"descend_speed must be 0..{base.HARD_MAX_DESCENT} m/s")
        if not 0.5 <= p.wp_radius_m <= 5.0 or not 0.0 <= p.entry_before_m <= 5.0 or not 0.0 <= p.exit_extra_m <= 5.0:
            errs.append("wp_radius_m must be 0.5..5, entry_before_m and exit_extra_m 0..5 m")
        if p.timeout_s < 10.0:
            errs.append("timeout_s must be >= 10 s")
        if not (p.look_alt_m == 0.0 or 3.0 <= p.look_alt_m <= base.HARD_MAX_ALT) or not 3.0 <= p.look_timeout_s <= 60.0:
            errs.append(f"look_alt_m must be 0 (arrival height) or 3..{base.HARD_MAX_ALT} m, look_timeout_s 3..60 s")
        if not 0.0 <= p.look_start_m <= 30.0:
            errs.append("look_start_m must be 0..30 m")
        if not 0.0 <= p.max_shift_m <= 5.0 or not -5.0 <= p.board_offset_m <= 5.0:
            errs.append("max_shift_m must be 0..5 m, board_offset_m -5..5 m")
        if errs:
            raise ValueError(f"section {name!r}: " + "; ".join(errs))
        return p


@dataclass
class AeroConfig(FinalConfig):
    # --- mission ---
    model: str = os.path.join(HERE, "best.pt")
    calib: str = os.path.join(HERE, "a8mini_calib.json")
    log_dir: str = os.path.join(HERE, "logs")
    alt: float = 5.0                        # take-off altitude
    qr_size_m: float = 0.80
    gimbal_pitch_deg: float = -90.0         # QR maths: camera straight down
    start_hover_s: float = 3.0
    normal_speed: float = 1.0               # every leg that is not a banner / QR manoeuvre
    climb_speed: float = 0.7
    dry_run_heading_deg: float = -1.0       # < 0 = along the lanes
    # camera / telemetry lost: hover until it is back (no abort)
    camera_lost_abort_s: float = 1e9
    vision_lost_abort_s: float = 1e9
    link_lost_abort_s: float = 1e9
    # --- start ---
    require_throttle_low: bool = True
    throttle_channel: int = 3
    throttle_low_max_pwm: int = 1150
    throttle_centre_min_pwm: int = 1400
    throttle_centre_max_pwm: int = 1600
    max_start_dist_m: float = 100.0
    # --- gimbal ---
    siyi_yaw_positive_left: bool = False
    gimbal_check_s: float = 1.0
    gimbal_tol_deg: float = 5.0
    gimbal_switch_timeout_s: float = 10.0
    # --- reference QR ---
    ref_dist_m: float = 1.0                 # (only without ref_latlon) reference QR this far along the nose
    ref_latlon: list = dc_field(default_factory=list)   # [lat, lon] of the reference QR: flown to after take-off
    corridors: bool = True                  # false = no GPS-waypoint corridors (green_corridor / blue_corridor off)
    green_skip: bool = False                # true = no green part at all: reference -> 10 m -> lanes
    blue_skip: bool = False                 # true = no blue part at all: drop / last lane -> RTL
    ref_settle_s: float = 1.0
    register_timeout_s: float = 20.0
    exclude_radius_m: float = 1.5
    # --- zigzag (SkyScan field + lanes) ---
    field: str = "old"
    lane_start_edge: str = "point1"         # "point1" = lanes along the long side from the short edge at corner 1;
                                            # "0".."3" = lanes across from fence edge i (corner i+1 -> corner i+2)
    lane_start_corner: str = "LEFT"         # edge "0".."3" only: lane 1 at this end of it, facing into the field
    lane_count: int = 0                     # lanes over the field; 0 = as few as the camera allows
    search_alt_m: float = 10.0
    lane_speed: float = 1.5
    fence_buffer_m: float = 3.0
    lane_overlap: float = 0.25
    camera_usable_fraction: float = 0.9
    wp_accept_m: float = 0.5
    wp_arrive_m: float = 0.3
    corner4_inset_m: float = 3.0
    plan_dir: str = os.path.join(HERE, "plan")
    # --- red zone ---
    red_enabled: bool = True
    red_zone_profile: str = "competition"
    red_lookahead_m: float = 8.0
    red_stop_before_m: float = 0.75
    red_dash_speed: float = 4.5
    red_decel: float = 2.0
    red_clear_after_m: float = 1.0
    red_every: int = 2                      # red-zone detector on every n-th vision frame (lanes only)
    # --- QR on the lanes ---
    target: str = "qr"                      # "qr" (qr_hybrid_matcher_fast) or "apriltag" (tag_matcher: same ID)
    tag_family: str = "36h11"               # apriltag: family of the boards (photos 2026-10-30: 36h11)
    tag_reject_frames: int = 2              # apriltag: another ID read this often at one spot -> wrong, no stop
    vision_max_boxes: int = 3               # QR boxes (most confident first) given corners / position / matching
    # batch reject: at the end of a check (no match), every OTHER QR in view that was read clearly and scored low is
    # marked wrong too (no own stop for it). Never one that scored >= the match threshold (0.90) in any frame.
    batch_reject_grid: float = 0.70         # "low": data-module agreement with the reference below this
    batch_reject_min_frames: int = 5        # read clearly (fixed patterns readable) in at least this many frames...
    batch_reject_frac: float = 0.8          # ...and low in at least this fraction of them
    align_lost_s: float = 3.0               # centring: no confirmed sighting for this long -> QR lost (re-match)
    trigger_results: int = 2
    trigger_radius_m: float = 1.5
    qr_in_fence_margin_m: float = 0.5
    stop_s: float = 1.0
    approach_speed: float = 0.5
    approach_radius_m: float = 0.4
    approach_timeout_s: float = 20.0
    check_s: float = 4.0
    reject_radius_m: float = 1.5
    max_checks: int = 10
    return_speed: float = 1.0
    return_tol_m: float = 0.4
    align_radius_m: float = 0.25
    align_timeout_s: float = 40.0
    realign_radius_m: float = 0.5
    search_timeout_s: float = 10.0
    max_speed: float = 0.5
    accel: float = 0.5
    # --- drop ---
    drop_alt_m: float = 5.0
    drop_descend_speed: float = 0.4
    drop_hold_s: float = 2.0

    UNUSED = FinalConfig.UNUSED + (
        "ref", "register_dist_m", "register_settle_s", "check_dist_m", "retry_dist_m", "checks", "forward_speed",
        "move_timeout_s", "descend_speed", "alt_tol_m", "descend_timeout_s", "hover_s", "bench_forward_camera",
        "abort_action", "camera_lost_abort_s", "vision_lost_abort_s", "link_lost_abort_s", "wait_go", "ref_latlon")
    SECTIONS = ("mission", "start", "gimbal", "reference", "zigzag", "red_zone", "qr", "drop")
    PATHS = ("model", "calib", "log_dir", "plan_dir")

    @classmethod
    def from_file(cls, path=CONFIG_FILE):
        cfg = cls()
        drone = DroneConfig.load()
        cfg.conn, cfg.hb_timeout, cfg.pos_timeout = drone.conn, drone.hb_timeout, drone.pos_timeout
        with open(path) as f:
            data = json.load(f)
        names = {f.name for f in fields(cls)} - set(cls.FROM_SPOOL + cls.FROM_DRONE) - {"dry_run"}
        for sec in cls.SECTIONS:
            for k, v in data.get(sec, {}).items():
                if k.startswith("_"):
                    continue                        # a note (e.g. "_readme")
                if k not in names:
                    raise ValueError(f"unknown key {k!r} in section {sec!r} of {path}")
                setattr(cfg, k, type(getattr(cfg, k))(v))
        for k in cls.PATHS:
            v = getattr(cfg, k)
            if v and not os.path.isabs(v):
                setattr(cfg, k, os.path.normpath(os.path.join(HERE, v)))
        cfg.green = BannerParams.from_dict(data.get("green_banner", {}), "green_banner")
        cfg.blue = BannerParams.from_dict(data.get("blue_banner", dict(h_lo=100, h_hi=135)), "blue_banner")
        cfg.green_c = CorridorParams.from_dict(data.get("green_corridor", dict(enabled=False)), "green_corridor")
        cfg.blue_c = CorridorParams.from_dict(data.get("blue_corridor", dict(enabled=False)), "blue_corridor")
        return cfg

    def check(self):
        errs = super().check()
        with open(FIELDS_FILE) as f:
            if self.field not in json.load(f):
                errs.append(f"field {self.field!r} is not in {FIELDS_FILE}")
        if self.lane_start_edge not in ("point1", "0", "1", "2", "3") or self.lane_start_corner not in ("LEFT", "RIGHT"):
            errs.append("lane_start_edge must be 'point1' or '0'..'3', lane_start_corner 'LEFT' or 'RIGHT'")
        if not 0 <= self.lane_count <= 10:
            errs.append("lane_count must be 0..10 (0 = automatic)")
        if self.ref_latlon and (len(self.ref_latlon) != 2
                                or not (-90 <= self.ref_latlon[0] <= 90 and -180 <= self.ref_latlon[1] <= 180)):
            errs.append("ref_latlon must be [] or [lat, lon]")
        if self.red_zone_profile not in SKY.RED_ZONES:
            errs.append(f"red_zone_profile must be one of {list(SKY.RED_ZONES)}")
        if not 3.0 <= self.search_alt_m <= base.HARD_MAX_ALT:
            errs.append(f"search_alt_m {self.search_alt_m} outside 3..{base.HARD_MAX_ALT} m")
        if not base.HARD_MIN_ALT < self.drop_alt_m <= self.search_alt_m:
            errs.append("drop_alt_m must be > 1 m and <= search_alt_m")
        for k in ("normal_speed", "lane_speed", "approach_speed", "return_speed"):
            if not 0 < getattr(self, k) <= base.HARD_MAX_SPEED:
                errs.append(f"{k} {getattr(self, k)} outside 0..{base.HARD_MAX_SPEED} m/s")
        if not 0 < self.red_dash_speed <= DASH_MAX_SPEED:
            errs.append(f"red_dash_speed {self.red_dash_speed} outside 0..{DASH_MAX_SPEED} m/s")
        if not 0.3 <= self.red_stop_before_m <= 3.0:
            errs.append("red_stop_before_m must be 0.3..3 m")
        if not 1 <= self.red_every <= 10 or not 1 <= self.vision_max_boxes <= 10:
            errs.append("red_every and vision_max_boxes must be 1..10")
        if self.target not in ("qr", "apriltag"):
            errs.append(f"target must be 'qr' or 'apriltag', not {self.target!r}")
        if self.tag_family not in TM.FAMILIES or not 1 <= self.tag_reject_frames <= 10:
            errs.append(f"tag_family must be one of {list(TM.FAMILIES)}, tag_reject_frames 1..10")
        if not 0.5 <= self.align_lost_s <= 30.0:
            errs.append("align_lost_s must be 0.5..30 s")
        if not 0.0 <= self.batch_reject_grid < HM.ACCEPT or not 0.5 <= self.batch_reject_frac <= 1.0 \
                or self.batch_reject_min_frames < 1:
            errs.append(f"batch_reject_grid must be 0..{HM.ACCEPT}, batch_reject_frac 0.5..1, "
                        f"batch_reject_min_frames >= 1")
        if not 0 < self.climb_speed <= CLIMB_MAX or not 0 < self.drop_descend_speed <= base.HARD_MAX_DESCENT:
            errs.append(f"climb_speed must be 0..{CLIMB_MAX}, drop_descend_speed 0..{base.HARD_MAX_DESCENT} m/s")
        if not 900 <= self.throttle_low_max_pwm < self.throttle_centre_min_pwm < self.throttle_centre_max_pwm <= 2100:
            errs.append("throttle pwm limits out of order")
        return errs

    def sdk_yaw(self, look_left_deg):
        return look_left_deg if self.siyi_yaw_positive_left else -look_left_deg


def use_matcher(cfg, log):
    """target 'apriltag': tag_matcher replaces the QR matcher (HM) in every module that uses it (same interface)."""
    global HM
    if cfg.target != "apriltag":
        log.info("target: QR code (qr_hybrid_matcher_fast)")
        return
    TM.configure(cfg.tag_family)
    for mod in (base, FQ, QL):
        mod.HM = TM
    HM = TM
    log.info(f"target: AprilTag {cfg.tag_family} (tag_matcher) - the board with the reference ID, "
             f"{cfg.qr_size_m} m black square")


def cam_dir(bp):
    side = "straight ahead" if bp.look_left_deg == 0.0 else f"{bp.look_left_deg:g} deg left"
    return f"{side} / {bp.gimbal_pitch_deg:g} deg"


def apply_field(cfg):
    """skyscan config module <- fields.json profile + mission_config.json values. Returns (sky, Field)."""
    with open(FIELDS_FILE) as f:
        prof = json.load(f)[cfg.field]
    S = SKY
    S.FIELD = cfg.field
    for k in ("HOME_LAT", "HOME_LON", "FENCE_INPUT", "FENCE_LOCAL_M", "FENCE", "HOME_LOCAL_M", "FIELD_X_HEADING_DEG"):
        setattr(S, k, prof[k])
    S.START_EDGE, S.RETURN_VIA_SAFE_EXIT, S.COVERAGE_REGION = "point1", False, "FENCE"
    if cfg.lane_start_edge != "point1":             # lanes across the field, from that fence edge
        S.START_EDGE, S.START_CORNER = int(cfg.lane_start_edge), cfg.lane_start_corner
        S.SWEEP_DIRECTION = "L->R" if S.START_CORNER == "LEFT" else "R->L"
    S.SEARCH_ALT_M, S.QR_SIZE_M = cfg.search_alt_m, cfg.qr_size_m
    S.SEARCH_SPEED_MS = S.TRANSIT_SPEED_MS = S.RETURN_SPEED_MS = cfg.lane_speed
    S.FENCE_BUFFER_M = cfg.fence_buffer_m
    S.LANE_COUNT = cfg.lane_count
    S.BYPASS_FENCE_BUFFER_M = min(S.BYPASS_FENCE_BUFFER_M, cfg.fence_buffer_m)
    S.LANE_OVERLAP, S.CAMERA_USABLE_FRACTION = cfg.lane_overlap, cfg.camera_usable_fraction
    S.GIMBAL_PITCH_DEG, S.GIMBAL_STABILIZED = -90.0, True
    S.CALIBRATION_DIR = os.path.join(HERE, "skyscan", "calibration")
    S.OUTPUT_DIR = cfg.plan_dir
    rz = S.RED_ZONES[cfg.red_zone_profile]
    for k, v in rz.items():
        setattr(S, k, v)
    S.RED_ZONE = cfg.red_zone_profile
    S.RED_ZONE_SIZE_M = S.RED_ZONE_SIZE_FT * S.FT_TO_M
    S.RED_BORDER_M = S.RED_BORDER_FT * S.FT_TO_M
    os.makedirs(cfg.plan_dir, exist_ok=True)
    return S, PP.Field(S)


def lane_plan(fld, sky, start_local):
    """SkyScan lanes (no red zones known: no bypass) from start_local -> [(LOCAL point, kind)]; last lane end."""
    res = PP.plan_from(fld, np.asarray(start_local, float), PP.Resume(0, fld.lane_start_s(0, 1), 1, True), [], sky,
                       first_kind="transit")
    pts, last_end = [], None
    for leg in res.legs:
        if leg.kind == "exit":
            continue
        for k, p in enumerate(leg.pts[1:], 1):
            pts.append((np.asarray(p, float), leg.kind, k == len(leg.pts) - 1))
        if leg.kind == "lane":
            last_end = np.asarray(leg.pts[-1], float)
    return pts, last_end, res


def corner4(fld, inset):
    c4 = fld.fence_input_order[3]
    poly = G.inset_convex(fld.fence, inset)
    return poly[int(np.argmin(np.linalg.norm(poly - c4, axis=1)))]


# =====================================================================
# VISION: QR (YOLO + matcher, as qr_lane_mission) + red zones (SkyScan) + ground boards (green_banner_side)
# =====================================================================
class AeroVision(LaneVision):
    """One pass per frame. Modes: idle (YOLO boxes only) / register (8 views of the QR nearest the picture centre)
    / match (every box: corners ONCE, position, the reference + rejected QRs dropped, the rest matched).
    out.seen = [(fwd, right, down, (n, e))]: (n, e) from the drone position when the frame was processed, so a
    slow result still gives the right ground point while the drone moves. out.at = that (n, e, heading)."""

    def __init__(self, cfg, cam, log, mission):
        super().__init__(cfg, cam, log)
        self.m = mission
        self.board_det = None                       # BoardDetector while a banner phase runs (no YOLO then)
        self.red = None                             # RedZoneDetector, set once the field is known
        self.red_on = False
        self._red_n = 0

    def _process(self, frame, ts):
        bd = self.board_det
        if bd is not None:
            h, w = frame.shape[:2]
            K = self.pnp.K(w, h)
            view = self.m.board_view()
            out = VisionOut(0, ts, frame, np.zeros((0, 4)), {"cands": []}, K=K)
            acc, rej = bd.detect(frame, view, K, self.pnp.dist)
            out.board, out.view, out.rejects, out.seen, out.red = (acc[0] if acc else None), view, rej, [], None
            out.res = {"cands": [dict(quad=a["quad"], label=a["label"], grid=a["score"]) for a in acc[:3]]}
            out.timing = ""
            return out
        out = self.qr_pass(frame, ts)
        out.board, out.red = None, None
        t = time.perf_counter()
        if self.red_on and self.red is not None and self.m.state in RED_LOOK:
            self._red_n += 1
            if self._red_n % self.cfg.red_every == 0:
                pose = self.m.red_pose()
                if pose is not None:
                    out.red = self.red.detect(frame, pose)[0]
        out.timing += f", red {1000 * (time.perf_counter() - t):.0f}"
        return self.draw_ref(out)

    def body_of(self, pose):
        c = self.cfg
        fwd, right, down = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
        return fwd + c.cam_offset_fwd_m, right + c.cam_offset_right_m, down

    def qr_pass(self, frame, ts):
        c, m = self.cfg, self.m
        t0 = time.perf_counter()
        boxes, confs = Vision.detect(self, frame)
        if len(boxes) > c.vision_max_boxes:
            boxes = boxes[np.argsort(-confs)[:c.vision_max_boxes]]
        t1 = time.perf_counter()
        h, w = frame.shape[:2]
        out = VisionOut(0, ts, frame, boxes, {"cands": []}, K=self.pnp.K(w, h))
        out.seen, out.at = [], m.pose_now()
        out.timing = f"yolo {1000 * (t1 - t0):.0f}"
        self.excluded = 0
        mode = self.mode
        if mode == "idle" or (mode == "register" and self.ref is not None):
            return out
        if c.target == "apriltag":                  # the tag decoder also reads tags YOLO did not box
            return self.tag_pass(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), boxes, out, t1)
        if not len(boxes):
            if mode == "register":
                out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: no QR in view"
            return out
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if mode == "register":                      # the QR nearest the picture centre, no centring
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2.0
            box = boxes[int(np.argmin(np.hypot(centres[:, 0] - w / 2, centres[:, 1] - h / 2)))]
            quad, _ = HM.get_quad(gray, box)
            ref, msg = self.reg.add(gray, box, quad)
            out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: {msg}"
            if ref is not None:
                pose = self.pnp.solve(quad, w, h) if quad is not None else None
                if pose is not None:
                    self.ref_pose = self.body_of(pose)[:2]
                self.ref_frame = frame.copy()
                self.ref = ref                      # last: the mission polls this
            out.timing += f", register {1000 * (time.perf_counter() - t1):.0f}"
            return out

        # match: corners + position of every box ONCE; the reference / rejected QRs are dropped before matching
        keep, quads, nes, downs = [], [], [], []
        for i, b in enumerate(boxes):
            quad, _ = HM.get_quad(gray, b)
            pose = self.pnp.solve(quad, w, h) if quad is not None else None
            ne = down = None
            if pose is not None and pose["reproj"] <= c.max_reproj_px:
                fwd, right, down = self.body_of(pose)
                ne = m.at_ned(out.at, fwd, right)
                if ne is not None and m.excluded_ned(ne):
                    self.excluded += 1
                    continue
                out.seen.append((fwd, right, down, ne))
            keep.append(i)                          # no position: kept, the matcher decides
            quads.append(quad)
            nes.append(ne)
            downs.append(down)
        boxes = boxes[keep]
        out.boxes = boxes
        t2 = time.perf_counter()
        out.timing += f", corners {1000 * (t2 - t1):.0f} ({len(boxes)}+{self.excluded} excl)"
        if self.ver is None or self.ref is None:
            return out
        res = self.ver.update(gray, boxes, quads)
        for cand in res["cands"]:                   # ground point + height of every matched QR (batch reject)
            cand["ne"], cand["down"] = nes[cand["i"]], downs[cand["i"]]
        out.res = res
        out.timing += f", match {1000 * (time.perf_counter() - t2):.0f}"
        return self.confirmed_pose(out, res, w, h)

    def tag_pass(self, gray, boxes, out, t1):
        """AprilTag target: every tag in the frame (whole-frame decoder + the YOLO boxes it missed) -> ID, corners,
        ground point. out.seen entries get the ID as 5th element (None = YOLO box without a readable tag)."""
        c, m = self.cfg, self.m
        h, w = gray.shape
        tags = HM.find_tags(gray, boxes)
        t2 = time.perf_counter()
        out.timing += f", tags {1000 * (t2 - t1):.0f}"
        out.boxes = np.array([t["box"] for t in tags], float).reshape(-1, 4)
        if self.mode == "register":                 # the readable tag nearest the picture centre
            readable = [t for t in tags if t["id"] is not None]
            if not readable:
                out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: no tag ID readable"
                return out
            t = min(readable, key=lambda t: math.hypot(*(t["quad"].mean(axis=0) - (w / 2, h / 2))))
            ref, msg = self.reg.add(gray, t["box"], t["quad"], t["id"])
            out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: {msg}"
            if ref is not None:
                pose = self.pnp.solve(t["quad"], w, h)
                if pose is not None:
                    self.ref_pose = self.body_of(pose)[:2]
                self.ref_frame = out.frame.copy()
                self.ref = ref                      # last: the mission polls this
            return out

        keep, quads, ids, nes, downs = [], [], [], [], []
        for t in tags:
            pose = self.pnp.solve(t["quad"], w, h)
            ne = down = None
            if pose is not None and pose["reproj"] <= c.max_reproj_px:
                fwd, right, down = self.body_of(pose)
                ne = m.at_ned(out.at, fwd, right)
                if ne is not None and m.excluded_ned(ne):
                    self.excluded += 1
                    continue
                out.seen.append((fwd, right, down, ne, t["id"]))
            keep.append(t["box"])
            quads.append(t["quad"])
            ids.append(t["id"])
            nes.append(ne)
            downs.append(down)
        out.boxes = np.array(keep, float).reshape(-1, 4)
        out.timing += f", pose {1000 * (time.perf_counter() - t2):.0f} ({len(keep)}+{self.excluded} excl)"
        if self.ver is None or self.ref is None:
            return out
        res = self.ver.update(gray, out.boxes, quads, ids)
        for cand in res["cands"]:
            cand["ne"], cand["down"] = nes[cand["i"]], downs[cand["i"]]
        out.res = res
        return self.confirmed_pose(out, res, w, h)

    def confirmed_pose(self, out, res, w, h):
        """The confirmed target (QR or tag) -> out.pose (fwd, right, height from solvePnP)."""
        c = self.cfg
        if not res["confirmed"]:
            return out
        best = res["cands"][0]
        pose = self.pnp.solve(best["quad"], w, h)
        if pose is None:
            out.note = "solvePnP failed"
        elif pose["reproj"] > c.max_reproj_px:
            out.note = f"pose rejected: reprojection {pose['reproj']:.1f} px"
        else:
            fwd, right, down = self.body_of(pose)
            pose.update(fwd=fwd, right=right, height=down, quad=best["quad"], score=best["grid"], sift=best["sift"])
            out.pose = pose
        return out

    def draw_ref(self, out):
        """The registered reference grid top right of the picture (screen / overlay video)."""
        ref = self.ref
        if ref is None:
            return out
        if self._ref_img is None or self._ref_img[0] is not ref:
            self._ref_img = (ref, cv2.cvtColor(ref.image(self.REF_PX), cv2.COLOR_GRAY2BGR))
        img = out.frame.copy()                      # never draw into the camera's own frame
        h, w = img.shape[:2]
        if h > self.REF_PX + 20 and w > self.REF_PX + 20:
            img[10:10 + self.REF_PX, w - 10 - self.REF_PX:w - 10] = self._ref_img[1]
            put(img, "REF", (w - 10 - self.REF_PX, 10 + self.REF_PX + 22), GREEN, 0.6)
        out.frame = img
        return out


# =====================================================================
# MISSION
# =====================================================================
class AeroMission(base.Mission):
    NAME = "final_aerothon"

    # borrowed unchanged (none of these uses super())
    goto = LaneMission.goto
    throttle = LaneMission.throttle
    throttle_warning = LaneMission.throttle_warning
    request_rc = LaneMission.request_rc
    _on_msg = LaneMission._on_msg
    start_check = LaneMission.start_check
    reject = LaneMission.reject
    same_qr = LaneMission.same_qr
    to_ned = FinalMission.to_ned
    is_reference = FinalMission.is_reference
    save_reference = FinalMission.save_reference
    delivery_interlock = FinalMission.delivery_interlock
    delivery_tick = FinalMission.delivery_tick

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.spool = self.gimbal = None
        self.pos_ll, self.rc, self._thr_warn_t, self._tick_t = None, None, 0.0, 0.0
        self.home = None
        self.ref_ned = None
        self.target_view, self.view = NADIR, NADIR
        self.hold_alt = cfg.alt                     # altitude the altitude-hold keeps (None = vz commanded)
        self.hold_pt = None                         # (n, e) held while hovering / changing altitude
        # field / plan
        self.sky = self.fld = self.anchor = None
        self.fence_ned = None
        self.zones = None                           # SkyScan ZoneMap (LOCAL)
        self.route, self.route_name, self.wp_i, self.wp_t0 = [], "", 0, time.time()
        self.last_lane_end = None
        self.lane_pts, self.lane_items = [], []     # lane waypoints (LOCAL) and the mission uploaded for AUTO
        self.auto_failed = False                    # AUTO refused by the FC: lanes flown in GUIDED instead
        # reference
        self.reg_point = None
        self.reg_phase, self.reg_t0, self._reg_log_t = None, 0.0, 0.0
        # QR on the lanes
        self.trig, self.trig_n, self.qr_target, self.resume = None, 0, None, None
        self.qr_ned, self.qr_seen_t = None, 0.0     # ground point of the confirmed QR (centring), last sighting
        self.check_seen = []                        # QR_CHECK: every QR read in view [{ne, n, low, best}]
        self._slow_log_t = 0.0
        self.rejected, self.checks_done, self.dropped = [], 0, False
        self.wrong_seen = []                        # apriltag: other IDs read, by ground point [{id, ne, n}]
        # red-zone dash
        self.red_dir = self.red_stop = self.red_end = self.red_start = None
        self.dashes = 0
        # banners
        self.bp, self.bname, self.after_banner, self.banner_missed = None, "", None, None
        self.yaw_cmd = 0.0                          # rad/s sent with every velocity setpoint (0 = hold the heading)
        self.home_heading = None                    # heading at take-off: the boards are searched along it
        self.board, self.bhits, self.bmiss, self.measured = None, 0, 0, 0
        self.goal = self.wait_t = None
        self.aligned = 0
        self.banner_found = False
        # corridors by GPS waypoints
        self.corr, self.corr_name, self.corr_after = None, "", None
        self.corr_seg = {}                          # "GREEN" / "BLUE" -> mission seq of first / last waypoint, loiter
        self.corr_ned, self.corr_i, self.corr_goal, self.corr_end_t = [], 0, None, None
        self.corr_shift = {}                        # "GREEN" / "BLUE" -> (dn, de) sideways shift from the board
        self.corr_upload_failed = False             # shifted corridor not uploaded: flown in GUIDED instead
        self.fc_params = {}

    # ------------------------------------------------------------ vision / gimbal / geometry
    def make_vision(self):
        return AeroVision(self.cfg, self.cam, self.log, self)

    def start_vision(self):
        self.vision.start()

    def setup_vision(self, frame):
        super().setup_vision(frame)
        self.start_recording()                      # raw + overlay video from camera open
        self.log.info("recording from now on (pre-flight, wait for GO, flight)")

    def board_view(self):
        """(alt, look_left_deg, pitch_deg) for the board projection. Gimbal on target: the target angles. Off target
        but settled (flight 2026-10-29: yaw reported 38.9 for 45): the angles the gimbal reports. Still turning: None."""
        d, g = self.drone, self.gimbal
        if d is None or self.view is None:
            return None
        if g is None or g.on:
            return d.rel_alt, self.view[0], self.view[1]
        att = g.att
        if att is None or time.time() - g.changed < 2.0:
            return None
        return d.rel_alt, (att[0] if self.cfg.siyi_yaw_positive_left else -att[0]), att[1]

    def point_gimbal(self, look_left, pitch):
        if self.target_view == (look_left, pitch) and self.view is not None:
            return
        self.view, self.target_view = None, (look_left, pitch)
        if self.gimbal is not None:
            self.gimbal.set_target(self.cfg.sdk_yaw(look_left), pitch)
        self._gimbal_t0 = time.time()

    def gimbal_ready(self):
        """True once the gimbal reports the target angles (or after gimbal_switch_timeout_s: carry on anyway)."""
        if self.view is not None:
            return True
        if self.gimbal is None or self.gimbal.on:
            self.view = self.target_view
            return True
        if time.time() - self._gimbal_t0 > self.cfg.gimbal_switch_timeout_s:
            self.log.warning(f"gimbal not reported at {self.target_view} after {self.cfg.gimbal_switch_timeout_s} s "
                             f"(reported {self.gimbal.att}) - carrying on")
            self.view = self.target_view
            return True
        return False

    def nadir_ok(self):
        return self.view == NADIR and (self.gimbal is None or self.gimbal.on or self.gimbal.att is None)

    def make_geo(self):
        """Anchor the field: GPS position + LOCAL_POSITION_NED at the same moment (dry run: the field's HOME)."""
        c, d = self.cfg, self.drone
        if self.sky is None:
            self.sky, self.fld = apply_field(c)
            self.zones = RZ.ZoneMap(self.sky)
            if c.red_enabled:
                cam = SkyCamera.load(self.sky.CALIBRATION_DIR)
                self.vision.red = RZ.RedZoneDetector(self.sky, cam, self.fld.frame)
                self.vision.red.set_fence(self.fld.fence)
        if c.dry_run:
            lat, lon = self.fld.frame.local_to_latlon(self.fld.home)
            if d.heading is None or not self.anchor:
                d.heading = c.dry_run_heading_deg if c.dry_run_heading_deg >= 0 else self.fld.yaw_deg
        else:
            end = time.time() + 5.0
            while self.pos_ll is None or time.time() - self.pos_ll[2] > 1.0:
                if time.time() > end:
                    raise Abort("no fresh GLOBAL_POSITION_INT (lat / lon)")
                d.pump()
                time.sleep(0.05)
            lat, lon = self.pos_ll[0], self.pos_ll[1]
        self.anchor = (float(lat), float(lon), d.lx, d.ly)
        self.fence_ned = [self.local_to_ned(p) for p in self.fld.fence]
        here = self.ned_to_local((d.lx, d.ly))
        return max(0.0, float(G.signed_distance_convex(self.fld.fence, here)))

    def local_to_ned(self, p):
        lat, lon = self.fld.frame.local_to_latlon(np.asarray(p, float))
        lat0, lon0, n0, e0 = self.anchor
        dn, de = ll_to_ne(float(lat), float(lon), lat0, lon0)
        return n0 + dn, e0 + de

    def ned_to_local(self, ne):
        lat0, lon0, n0, e0 = self.anchor
        lat, lon = ne_to_ll(ne[0] - n0, ne[1] - e0, lat0, lon0)
        return self.fld.frame.latlon_to_local(np.array([lat, lon]))

    def pose_now(self):
        """Vision thread: (n, e, heading) of the drone now (= when the frame is processed), or None."""
        d = self.drone
        if d is None or d.heading is None:
            return None
        return d.lx, d.ly, d.heading

    @staticmethod
    def at_ned(at, fwd, right):
        """Body offset (fwd, right) seen from the drone pose `at` (n, e, heading) -> (n, e)."""
        if at is None:
            return None
        n, e, hdg = at
        h = math.radians(hdg)
        return n + fwd * math.cos(h) - right * math.sin(h), e + fwd * math.sin(h) + right * math.cos(h)

    def excluded_ned(self, p):
        """Vision thread: True for the registered QR and every rejected QR (they never take part in a match)."""
        c = self.cfg
        if self.ref_ned is not None and math.dist(p, self.ref_ned) < c.exclude_radius_m:
            return True
        return any(math.dist(p, r) < c.reject_radius_m for r in list(self.rejected))

    def red_pose(self):
        d = self.drone
        if self.anchor is None or d is None or d.heading is None or not self.nadir_ok() or d.rel_alt < 1.0:
            return None
        x, y = self.ned_to_local((d.lx, d.ly))
        return SkyPose(time.time(), float(x), float(y), d.rel_alt, 0.0, 0.0, math.radians(d.heading))

    # ------------------------------------------------------------ preflight / GO / takeoff
    def preflight(self):
        c = self.cfg
        want = c.set_gimbal
        c.set_gimbal = False                        # the base would only set the pitch: done below (yaw + pitch)
        try:
            super().preflight()                     # YOLO, camera, recording, drone link, GPS
        finally:
            c.set_gimbal = want
        d = self.drone
        self.spool = SpoolServo(d, servo_num=c.servo_num, lower_time_s=c.lower_time_s, settle_s=c.settle_s,
                                raise_time_s=c.raise_time_s)
        self.spool.request_output()
        try:
            self.spool.set_pwm(PWM_NEUTRAL)
        except SpoolError as exc:
            raise Abort(f"spool servo check failed: {exc}")
        if hasattr(d, "listeners"):
            d.listeners.append(self._on_msg)
            self.request_rc()
        if want and str(c.camera).startswith("rtsp"):
            self.gimbal = GB.GimbalKeeper(0.0, -90.0, c.gimbal_check_s, c.gimbal_tol_deg, self.log)
            ok = GB.confirm_gimbal(self.gimbal, 8.0)
            self.log.info(f"gimbal {'confirmed' if ok else 'NOT confirmed'} straight down (reported {self.gimbal.att})")
        dist = self.make_geo()
        pts, last_end, res = lane_plan(self.fld, self.sky, self.fld.home)
        self.log.info(f"field {c.field!r}: {len(self.fld.lanes)} lanes {self.fld.lane_spacing:.1f} m apart at "
                      f"{c.search_alt_m} m, {len(pts)} waypoints; take-off point {dist:.1f} m from the fence")
        self.check_corridors()
        if hasattr(d, "listeners") and (c.green_c.enabled or c.blue_c.enabled):
            self.read_fc_params()
        self.upload_lanes(pts, last_end)

    # ------------------------------------------------------------ corridors by GPS waypoints
    def latlon_to_ned(self, lat, lon):
        lat0, lon0, n0, e0 = self.anchor
        dn, de = ll_to_ne(float(lat), float(lon), lat0, lon0)
        return n0 + dn, e0 + de

    def corridor_points(self, cp, name=None):
        """(entry point, [waypoints]) in LOCAL_POSITION_NED. Entry = entry_before_m before the start (start_latlon,
        default WP1) on the corridor axis start -> last waypoint (WP1 -> WP2 alone can point elsewhere). With name:
        shifted by that corridor's alignment (corr_shift), if it was measured."""
        sn, se = self.corr_shift.get(name, (0.0, 0.0)) if name else (0.0, 0.0)
        wps = [(p[0] + sn, p[1] + se) for p in (self.latlon_to_ned(lat, lon) for lat, lon in cp.waypoints)]
        start = self.latlon_to_ned(*cp.start_latlon) if cp.start_latlon else self.latlon_to_ned(*cp.waypoints[0])
        start = (start[0] + sn, start[1] + se)
        ax = (wps[-1][0] - start[0], wps[-1][1] - start[1])
        L = math.hypot(*ax)
        u = (ax[0] / L, ax[1] / L) if L > 0.1 else (0.0, 0.0)
        return (start[0] - u[0] * cp.entry_before_m, start[1] - u[1] * cp.entry_before_m), wps

    def check_corridors(self):
        """Pre-flight: the reference QR point and every enabled corridor must be near the take-off point (wrong
        coordinates / wrong field)."""
        lat0, lon0 = self.anchor[0], self.anchor[1]
        if self.cfg.ref_latlon:
            far = math.hypot(*ll_to_ne(self.cfg.ref_latlon[0], self.cfg.ref_latlon[1], lat0, lon0))
            self.log.info(f"reference point {self.cfg.ref_latlon[0]:.7f}, {self.cfg.ref_latlon[1]:.7f}: {far:.1f} m "
                          f"from the take-off point")
            if far > CORRIDOR_MAX_DIST_M:
                raise Abort(f"reference point is {far:.0f} m from the take-off point (max {CORRIDOR_MAX_DIST_M:.0f} m)"
                            f": wrong coordinates?")
        for what, ll in (("blue search point", self.cfg.blue.start_latlon),
                         ("blue pass end", self.cfg.blue.pass_end_latlon)):
            if ll and not self.cfg.blue_skip:
                far = math.hypot(*ll_to_ne(ll[0], ll[1], lat0, lon0))
                self.log.info(f"{what} {ll[0]:.7f}, {ll[1]:.7f}: {far:.1f} m from the take-off point")
                if far > CORRIDOR_MAX_DIST_M:
                    raise Abort(f"{what} is {far:.0f} m from the take-off point (max {CORRIDOR_MAX_DIST_M:.0f} m): "
                                f"wrong coordinates?")
        for name, cp in (("green", self.cfg.green_c), ("blue", self.cfg.blue_c)):
            if not cp.enabled:
                self.log.info(f"{name} corridor: waypoints off - ground-board detection + alignment instead")
                continue
            far = max(math.hypot(*ll_to_ne(lat, lon, lat0, lon0)) for lat, lon in cp.waypoints)
            entry, wps = self.corridor_points(cp)
            length = sum(math.dist(wps[i], wps[i - 1]) for i in range(1, len(wps)))
            lat_e, lon_e = ne_to_ll(entry[0] - self.anchor[2], entry[1] - self.anchor[3], lat0, lon0)
            self.log.info(f"{name} corridor: {len(wps)} waypoints, {length:.1f} m, at {cp.alt_m} m, {cp.speed} m/s; "
                          f"descends at {lat_e:.7f}, {lon_e:.7f} ({cp.entry_before_m} m before the start); "
                          f"farthest waypoint {far:.0f} m from the take-off point")
            if far > CORRIDOR_MAX_DIST_M:
                raise Abort(f"{name} corridor waypoints are {far:.0f} m from the take-off point (max "
                            f"{CORRIDOR_MAX_DIST_M:.0f} m): wrong coordinates, or wrong field in mission_config.json?")

    def read_fc_params(self):
        """Read and log the flight controller's waypoint radius and lidar-avoidance parameters (set in Mission
        Planner; nothing is changed). Warnings only."""
        d, log = self.drone, self.log

        def on(msg):
            if msg.get_type() == "PARAM_VALUE":
                pid = msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode("ascii", "ignore")
                self.fc_params[pid.rstrip("\x00")] = msg.param_value

        d.listeners.append(on)
        try:
            for _ in range(3):
                missing = [n for n in FC_PARAMS if n not in self.fc_params]
                if not missing:
                    break
                for n in missing:
                    d.m.mav.param_request_read_send(d.m.target_system, d.m.target_component, n.encode(), -1)
                end = time.time() + 2.0
                while time.time() < end and any(n not in self.fc_params for n in FC_PARAMS):
                    d.pump()
                    time.sleep(0.05)
        finally:
            d.listeners.remove(on)
        p = self.fc_params
        log.info("FC: " + ", ".join(f"{n} {p[n]:g}" if n in p else f"{n} ?" for n in FC_PARAMS))
        r = p.get("WPNAV_RADIUS")
        if r is not None and not 200 <= r <= 250:
            log.warning(f"WPNAV_RADIUS is {r:g} cm: the corridor waypoint radius (2-2.5 m) is WPNAV_RADIUS on ArduCopter "
                        f"- set it to 200..250 in Mission Planner (it also applies to the lanes)")
        if not p.get("PRX1_TYPE"):
            log.warning("PRX1_TYPE is 0 / unknown: no proximity (lidar) sensor configured - no wall avoidance")
        if not p.get("OA_TYPE"):
            log.warning("OA_TYPE is 0 / unknown: no object avoidance in AUTO (BendyRuler = 1)")

    def start_green(self):
        c = self.cfg
        if c.green_skip:                            # straight up to the search altitude, then the lanes
            self.log.info("green part off - climbing to the lanes")
            return self.after_green()
        if c.green_c.enabled:
            return self.start_corridor(c.green_c, "GREEN", self.after_green)
        return self.start_banner(c.green, "GREEN", self.after_green, self.green_missed)

    def start_corridor(self, cp, name, after):
        """Fly (current altitude, red-zone dash on the way) to the entry point before the corridor, descend there to
        alt_m (route_done), then the corridor (corridor_auto), then after()."""
        self.corr, self.corr_name, self.corr_after = cp, name, after
        self.vision.board_det = None
        self.point_gimbal(*NADIR)
        entry, _ = self.corridor_points(cp)
        self.set_route(f"to {name.lower()} corridor", [(self.ned_to_local(entry), f"{name.lower()} corridor entry", True)],
                       search_kinds=())
        return False

    def corridor_auto(self):
        """At alt_m before the corridor: its waypoints in AUTO (AUTO refused -> flown in GUIDED)."""
        d, cp, name = self.drone, self.corr, self.corr_name
        _, self.corr_ned = self.corridor_points(cp, name)
        self.corr_end_t, self.corr_i = None, 0
        self.hold_alt = cp.alt_m
        seg = self.corr_seg.get(name)
        if seg is not None and not self.auto_failed and not self.corr_upload_failed:
            try:
                d.mission_reached = None
                d.set_mission_current(seg["first"])
                d.set_mode("AUTO")
                d.set_mission_current(seg["first"])     # again: with MIS_RESTART = 1 AUTO restarts at item 1
                d.change_speed(cp.speed)                # AUTO starts at WPNAV_SPEED otherwise
                self.set_state(CORR_AUTO, f"{name.lower()} corridor in AUTO: {len(cp.waypoints)} waypoints at "
                                          f"{cp.alt_m} m, {cp.speed} m/s (walls: the flight controller's lidar avoidance)")
                return False
            except RuntimeError as exc:
                self.auto_failed = True
                self.log.error(f"AUTO not possible ({exc}) - flying the corridor in GUIDED instead")
                if d.flightmode != "GUIDED":
                    d.set_mode("GUIDED")
        self.set_state(CORR_GUIDED, f"{name.lower()} corridor in GUIDED: {len(cp.waypoints)} waypoints at {cp.alt_m} m")
        return False

    def board_on(self):
        """Start looking for the corridor's ground board (camera straight down). Called during the flight to the start
        (look_start_m before it); the sightings collected on the way count."""
        if self.vision.board_det is not None:
            return
        bp = self.cfg.green if self.corr_name == "GREEN" else self.cfg.blue
        self.bp, self.bname = bp, self.corr_name
        self.board, self.bhits, self.bmiss, self.measured = None, 0, 0, 0
        self.point_gimbal(*NADIR)
        self.vision.board_det = GB.BoardDetector(bp)        # board colour / size / border from green_banner / blue_banner
        self.log.info(f"{self.corr_name.lower()} corridor: looking for the {self.corr_name.lower()} board on the way "
                      f"(camera straight down)")

    def board_measured(self):
        return self.board is not None and self.measured >= self.bp.min_measurements

    def start_look(self):
        """At the start and the board not measured yet: hover (look_alt_m, 0 = arrival height) and keep measuring."""
        cp, d = self.corr, self.drone
        self.board_on()
        self.look_alt = cp.look_alt_m or self.hold_alt or d.rel_alt
        self.hold_pt = (d.lx, d.ly)
        self.set_state(CORR_LOOK, f"{self.corr_name.lower()} corridor: at the start, board not measured yet "
                                  f"({self.measured}/{self.bp.min_measurements}) - hovering at {self.look_alt:.1f} m, "
                                  f"camera straight down")
        return False

    def finish_look(self):
        """Board measured (or not): shift the corridor sideways (max max_shift_m), upload it, fly to the new start."""
        c, cp, name = self.cfg, self.corr, self.corr_name
        self.vision.board_det = None
        _, wps = self.corridor_points(cp)               # as typed (no shift yet)
        start = self.latlon_to_ned(*cp.start_latlon) if cp.start_latlon else wps[0]
        ax = (wps[-1][0] - start[0], wps[-1][1] - start[1])
        L = math.hypot(*ax)
        shift = (0.0, 0.0)
        if self.board is None or self.measured < self.bp.min_measurements:
            self.log.warning(f"{name} board not measured in {cp.look_timeout_s} s - corridor waypoints as typed")
        elif L > 0.1:
            u = (ax[0] / L, ax[1] / L)
            right = (-u[1], u[0])                       # right of the corridor direction (north / east frame)
            b = (self.board[0] - start[0], self.board[1] - start[1])
            side = b[0] * right[0] + b[1] * right[1] - cp.board_offset_m
            along = b[0] * u[0] + b[1] * u[1]
            if abs(side) > cp.max_shift_m:
                self.log.warning(f"{name} board {side:+.2f} m sideways of the corridor line (max {cp.max_shift_m} m): "
                                 f"not trusted - corridor waypoints as typed")
            else:
                shift = (side * right[0], side * right[1])
                self.log.warning(f"{name} board measured: {side:+.2f} m right of the corridor line ({along:+.2f} m along "
                                 f"it, not corrected) - corridor shifted {side:+.2f} m sideways")
        self.corr_shift[name] = shift
        if shift != (0.0, 0.0) and name in self.corr_seg and not self.auto_failed:
            self.upload_shifted(name)
        entry, _ = self.corridor_points(cp, name)
        self.corr_goal = entry
        self.set_state(CORR_MOVE, f"{name.lower()} corridor: to the start ({math.dist(entry, (self.drone.lx, self.drone.ly)):.2f} m)")
        return False

    def upload_shifted(self, name):
        """The corridor's mission items moved by corr_shift[name], uploaded again (the drone hovers meanwhile)."""
        d, seg = self.drone, self.corr_seg[name]
        sn, se = self.corr_shift[name]
        for seq in range(seg["first"], seg["loiter"] + 1):
            it = dict(self.lane_items[seq])
            lat0, lon0 = it.get("lat_typed", it["lat"]), it.get("lon_typed", it["lon"])
            it["lat_typed"], it["lon_typed"] = lat0, lon0
            it["lat"], it["lon"] = ne_to_ll(sn, se, lat0, lon0)
            n, e = self.latlon_to_ned(lat0, lon0)
            it["ne"] = (n + sn, e + se)
            self.lane_items[seq] = it
        self.send(0.0, 0.0)
        try:
            d.upload_mission(self.lane_items)
            d.mission_reached = None
            self.log.info(f"{name.lower()} corridor: shifted waypoints uploaded to the Pixhawk")
        except RuntimeError as exc:
            self.corr_upload_failed = True
            self.log.error(f"{name.lower()} corridor: upload of the shifted waypoints failed ({exc}) - flying it in GUIDED")

    def corridor_exit(self):
        """After the last waypoint: exit_extra_m straight on (last leg's direction) at alt_m, then after()."""
        cp, P = self.corr, self.corr_ned
        last, prev = P[-1], P[-2]
        L = math.dist(last, prev)
        u = ((last[0] - prev[0]) / L, (last[1] - prev[1]) / L) if L > 0.05 else (0.0, 0.0)
        self.corr_goal = (last[0] + u[0] * cp.exit_extra_m, last[1] + u[1] * cp.exit_extra_m)
        self.set_state(CORR_EXIT, f"{self.corr_name.lower()} corridor: last waypoint - {cp.exit_extra_m} m straight on")
        return False

    def step_corridor(self, dt):
        c, d, cp, s = self.cfg, self.drone, self.corr, self.state
        name = self.corr_name.lower()
        if s in (CORR_AUTO, CORR_GUIDED) and self.elapsed() > cp.timeout_s:
            raise Abort(f"{name} corridor not finished in {cp.timeout_s} s (blocked by the walls?) - stopping, "
                        f"take over on the RC")
        if s == CORR_LOOK:                          # camera straight down over the start: measure the board
            self.track_board(new)
            at_alt = self.vmove(self.look_alt, cp.descend_speed, dt, self.hold_pt)
            ready = self.gimbal_ready()
            if not (at_alt and ready):
                self.state_t0 = time.time()         # the look time counts from look_alt_m
                return False
            b = getattr(self.out, "board", None)
            self.note = (f"{name} board: {self.measured}/{self.bp.min_measurements} measurements"
                         + (f" ({b['label']})" if b else " (not in view)"))
            if self.board_measured() or self.elapsed() > cp.look_timeout_s:
                return self.finish_look()
            return False
        if s == CORR_MOVE:                          # to the (corrected) start at the look altitude
            dist = self.goto(self.corr_goal, c.normal_speed, dt)
            self.note = f"{name} corridor: {dist:.2f} m to the start"
            if dist < c.wp_arrive_m:
                self.hold_pt = (d.lx, d.ly)
                self.set_state(CORR_DOWN, f"over the {name} corridor start - straight down to {cp.alt_m} m")
            return False
        if s == CORR_DOWN:
            if self.vmove(cp.alt_m, cp.descend_speed, dt, self.hold_pt):
                return self.corridor_auto()
            return False
        if s == CORR_AUTO:                          # the Pixhawk flies; it holds at the last waypoint (LOITER_UNLIM)
            seg = self.corr_seg[self.corr_name]
            dist = math.dist((d.lx, d.ly), self.corr_ned[-1])
            if self.corr_end_t is None and ((d.mission_reached is not None and d.mission_reached >= seg["last"])
                                            or (d.mission_seq is not None and d.mission_seq >= seg["loiter"])):
                self.corr_end_t = time.time()
                self.log.info(f"{name} corridor: last waypoint reached (radius) - {dist:.1f} m to it")
            if self.corr_end_t is not None and (dist < CORRIDOR_ARRIVE_M
                                                or time.time() - self.corr_end_t > CORRIDOR_HOLD_WAIT_S):
                self.leave_auto()
                return self.corridor_exit()
            seq = d.mission_seq
            wp = "-" if seq is None else max(1, min(len(cp.waypoints), seq - seg["first"] + 1))
            self.note = f"{name} corridor AUTO: WP {wp}/{len(cp.waypoints)}, {dist:.1f} m to the last, alt {d.rel_alt:.2f} m"
            return False
        if s == CORR_GUIDED:
            P = self.corr_ned
            if self.corr_i >= len(P):
                return self.corridor_exit()
            last = self.corr_i == len(P) - 1
            dist = self.goto(P[self.corr_i], cp.speed, dt)
            if dist < (c.wp_arrive_m if last else cp.wp_radius_m):
                self.corr_i += 1
            self.note = f"{name} corridor GUIDED: WP {self.corr_i + 1}/{len(P)} {dist:.1f} m"
            return False
        if s == CORR_EXIT:
            dist = self.goto(self.corr_goal, cp.speed, dt)
            self.note = f"{name} corridor exit: {dist:.2f} m to go"
            if dist < c.wp_arrive_m:
                self.log.info(f"{name} corridor done")
                return self.corr_after()
            return False
        return False

    def upload_lanes(self, pts, last_end):
        """The lanes as an AUTO mission on the Pixhawk: 0 home (placeholder), 1 DO_CHANGE_SPEED lane_speed,
        2.. one NAV_WAYPOINT per lane point at search_alt_m. Replaces the mission on the Pixhawk."""
        c, d, fld = self.cfg, self.drone, self.fld
        lat0, lon0 = (self.pos_ll[0], self.pos_ll[1]) if self.pos_ll else fld.frame.local_to_latlon(fld.home)
        items = [mission_item(NAV_WAYPOINT, FRAME_REL_ALT, lat=float(lat0), lon=float(lon0), ne=(d.lx, d.ly)),
                 mission_item(DO_CHANGE_SPEED, p1=1.0, p2=c.lane_speed, p3=-1.0)]
        for p, kind, stop in pts:
            lat, lon = fld.frame.local_to_latlon(p)
            items.append(mission_item(NAV_WAYPOINT, FRAME_REL_ALT, lat=float(lat), lon=float(lon), alt=c.search_alt_m,
                                      ne=self.local_to_ned(p)))
        # every segment ends with a LOITER_UNLIM at its last point: AUTO holds there instead of flying on into the
        # next segment (the corridors are at 1.65 m) before the script has switched to GUIDED
        lat, lon = fld.frame.local_to_latlon(pts[-1][0])
        items.append(mission_item(NAV_LOITER_UNLIM, FRAME_REL_ALT, lat=float(lat), lon=float(lon), alt=c.search_alt_m,
                                  ne=self.local_to_ned(pts[-1][0])))
        self.corr_seg = {}
        for name, cp in (("GREEN", c.green_c), ("BLUE", c.blue_c)):
            if not cp.enabled:
                continue
            first = len(items)
            for lat, lon in cp.waypoints:
                items.append(mission_item(NAV_WAYPOINT, FRAME_REL_ALT, p2=cp.wp_radius_m, lat=lat, lon=lon, alt=cp.alt_m,
                                          ne=self.latlon_to_ned(lat, lon)))
            lat, lon = cp.waypoints[-1]
            items.append(mission_item(NAV_LOITER_UNLIM, FRAME_REL_ALT, lat=lat, lon=lon, alt=cp.alt_m,
                                      ne=self.latlon_to_ned(lat, lon)))
            self.corr_seg[name] = dict(first=first, last=len(items) - 2, loiter=len(items) - 1)
        try:
            d.upload_mission(items)
        except RuntimeError as exc:
            raise Abort(f"lane mission upload failed: {exc}")
        d.mission_reached = None
        self.lane_pts, self.lane_items, self.last_lane_end = pts, items, last_end
        self.log.info(f"AUTO lane mission uploaded to the Pixhawk: {len(pts)} waypoints at {c.search_alt_m} m, "
                      f"{c.lane_speed} m/s (items {FIRST_LANE_SEQ}..{FIRST_LANE_SEQ + len(pts) - 1})"
                      + "".join(f"; {n.lower()} corridor items {s['first']}..{s['last']}" for n, s in self.corr_seg.items()))

    def gimbal_problem(self):
        g = self.gimbal
        return "" if g is None or g.on else f"gimbal not straight down (reported {g.att})"

    def recheck(self):
        bad = super().recheck()
        c = self.cfg
        if not c.dry_run:
            self.request_rc()
        pwm = self.throttle()
        if c.require_throttle_low:
            if pwm is None:
                bad.append(f"RC throttle unknown (no RC_CHANNELS ch{c.throttle_channel}) - is the transmitter on?")
            elif pwm > c.throttle_low_max_pwm:
                bad.append(f"RC throttle at {pwm} us: put the throttle stick DOWN (<= {c.throttle_low_max_pwm})")
        if self.drone.heading is None:
            bad.append("heading unknown (no GLOBAL_POSITION_INT hdg)")
        else:
            try:
                dist = self.make_geo()
                if dist > c.max_start_dist_m:
                    bad.append(f"take-off point is {dist:.0f} m from field {c.field!r} (max {c.max_start_dist_m} m): "
                               f"wrong field in mission_config.json?")
            except Abort as exc:
                bad.append(str(exc))
        n = self.drone.fc_mission_count()           # Mission Planner may have written another mission since
        if n != len(self.lane_items):
            self.log.warning(f"the Pixhawk has {n} mission items, the lane mission {len(self.lane_items)}: "
                             f"uploading the lanes again")
            try:
                self.drone.upload_mission(self.lane_items)
                self.drone.mission_reached = None
            except RuntimeError as exc:
                bad.append(f"lane mission upload failed: {exc}")
        return bad

    def takeoff(self):
        self.make_geo()
        self.home = (self.drone.lx, self.drone.ly)
        self.home_heading = self.drone.heading
        super().takeoff()

    def on_airborne(self):
        self.hold_pt = (self.drone.lx, self.drone.ly)
        self.set_state(START_HOVER, f"airborne at {self.drone.rel_alt:.1f} m, hovering {self.cfg.start_hover_s} s")

    # ------------------------------------------------------------ commands
    def send(self, vx, vy, vz=0.0, fast=False):
        """Velocity setpoint (body frame, vz + = down). Horizontal clamp HARD_MAX_SPEED (DASH_MAX_SPEED in the dash),
        climb up to CLIMB_MAX, descent up to HARD_MAX_DESCENT; vz 0 = altitude hold on hold_alt."""
        lim = DASH_MAX_SPEED if fast else base.HARD_MAX_SPEED
        sp = math.hypot(vx, vy)
        if sp > lim:
            vx, vy = vx * lim / sp, vy * lim / sp
        vz = clamp(vz, -CLIMB_MAX, base.HARD_MAX_DESCENT)
        if vz == 0.0:
            vz = self.alt_hold_vz()
        ok, why = self.drone.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)
        if not ok:
            vx = vy = vz = 0.0
            self.note = why
        self.vx, self.vy, self.vz = vx, vy, vz
        self.drone.send_body_velocity(vx, vy, vz, self.yaw_cmd)

    def turn_to(self, heading_deg):
        """Set the yaw rate (used by the next send) towards heading_deg. True once within 3 deg."""
        err = (heading_deg - self.drone.heading + 180.0) % 360.0 - 180.0
        self.yaw_cmd = 0.0 if abs(err) <= 3.0 else math.radians(clamp(1.0 * err, -YAW_RATE_MAX, YAW_RATE_MAX))
        return abs(err) <= 3.0

    def alt_hold_target(self):
        return None if self.state in (RTL, "LAND") else self.hold_alt

    def uses_vision(self):
        # camera picture lost / old -> the base loop hovers (zero velocity) until it is back, in every state except
        # the red-zone dash (never stop over the red zone) and the payload / RTL
        # (AUTO_LANE: the Pixhawk flies; a lost picture is handled in step_auto: GUIDED hover, then AUTO again)
        # (corridors: flown by GPS waypoints + the flight controller's lidar avoidance, the camera is not needed)
        return self.state not in (RED_DASH, PAYLOAD, RTL, AUTO_LANE, "GREEN_AUTO", "BLUE_AUTO") + CORRIDOR_BLIND

    def uses_results(self):
        # an old vision RESULT (slow processing, the picture itself is fine) only holds the drone while it centres
        # over the QR. Everywhere else it flies to ground points (waypoints, the QR spot, the lane) and keeps going:
        # flight 2026-10-29 stopped every 0.6 s on the lanes while a QR was in view
        return self.state in CENTRING

    def body(self, p):
        d = self.drone
        h = math.radians(d.heading)
        dn, de = p[0] - d.lx, p[1] - d.ly
        return dn * math.cos(h) + de * math.sin(h), -dn * math.sin(h) + de * math.cos(h)

    def ahead(self, dist, left_deg=0.0):
        """Point dist metres from the drone, left_deg to the LEFT of the nose (0 = straight ahead)."""
        d = self.drone
        h = math.radians(d.heading - left_deg)
        return d.lx + dist * math.cos(h), d.ly + dist * math.sin(h)

    def hold_vel(self, p, dt, kp=0.6, along_only=False, vmax=0.3):
        f, r = self.body(p)
        a = self.cfg.accel * dt
        vx = slew(self.vx, clamp(kp * f, -vmax, vmax), a)
        vy = 0.0 if along_only else slew(self.vy, clamp(kp * r, -vmax, vmax), a)
        return vx, vy

    def vmove(self, target_alt, down_speed, dt, hold=None):
        """Change altitude to target_alt (climb at climb_speed, descend at down_speed) holding position over `hold`.
        True when there."""
        c, d = self.cfg, self.drone
        err = d.rel_alt - target_alt                 # + = too high
        vx, vy = self.hold_vel(hold or self.hold_pt or (d.lx, d.ly), dt)
        if abs(err) <= 0.15:
            self.hold_alt = target_alt
            self.send(vx, vy)
            return True
        self.hold_alt = None
        vz = clamp(0.6 * err, 0.05, down_speed) if err > 0 else -clamp(-0.6 * err, 0.05, c.climb_speed)
        self.send(vx, vy, vz)
        self.note = f"altitude {d.rel_alt:.1f} -> {target_alt:.1f} m"
        return False

    def set_state(self, new, reason):
        super().set_state(new, reason)
        self.yaw_cmd = 0.0                          # every state starts holding the heading
        if new in (ROUTE, RETURN, STOPPING):        # a new QR (or none): forget the last ground point
            self.qr_ned = None
        if new in CENTRING:                         # each centring (10 m, then 5 m) counts from 0
            self.aligned_count = 0
        if new == QR_CHECK:
            self.check_seen = []
        if new == ROUTE:
            self.wp_t0 = time.time()
        elif new == SEARCH:                         # a QR lost while aligning must be re-confirmed (fresh votes)
            self.vision.ver = HM.Verifier(self.vision.ref)
            self.est, self.misses = None, self.cfg.lost_results

    # ------------------------------------------------------------ the confirmed QR as a ground point
    def update_track(self, out):
        """Base: est (body offset, smoothed) + misses. Here also qr_ned: the QR's ground point, from the drone pose
        when the frame was processed. Centring flies to qr_ned, so a missed or slow result never stops the drone."""
        timing = getattr(out, "timing", "")
        if timing and out.ms > 300 and time.time() - self._slow_log_t > 2.0:
            self._slow_log_t = time.time()
            self.log.info(f"vision slow {out.ms:.0f} ms: {timing} ms")
        super().update_track(out)
        p = out.pose
        if p is None or self.misses:
            return
        q = self.at_ned(getattr(out, "at", None), p["fwd"], p["right"]) or self.to_ned(p["fwd"], p["right"])
        a = self.cfg.ema_alpha
        if self.qr_ned is None or math.dist(q, self.qr_ned) > self.cfg.trigger_radius_m:
            self.qr_ned = q
        else:
            self.qr_ned = (a * q[0] + (1 - a) * self.qr_ned[0], a * q[1] + (1 - a) * self.qr_ned[1])
        self.qr_seen_t = time.time()

    def sighted(self, new):
        """True for a new vision result that confirmed the QR (counts towards 'centred')."""
        return new and self.out is not None and self.out.pose is not None and not self.misses

    def qr_lost(self):
        return self.qr_ned is None or time.time() - self.qr_seen_t > self.cfg.align_lost_s

    def err(self):
        if self.qr_ned is not None and self.drone is not None and self.state in CENTRING + (SEARCH, DROP_DESCEND):
            return math.dist(self.qr_ned, (self.drone.lx, self.drone.ly))
        return super().err()

    def centre_vel(self, dt):
        return self.hold_vel(self.qr_ned, dt, kp=self.cfg.kp, vmax=self.cfg.max_speed)

    def ref_seen_again(self):
        c = self.cfg
        return self.qr_ned is not None and self.ref_ned is not None and math.dist(self.qr_ned, self.ref_ned) < c.exclude_radius_m

    # ------------------------------------------------------------ routes
    def set_route(self, name, local_pts, search_kinds=("lane",)):
        """local_pts: [(LOCAL point, kind, stop)] -> NED waypoints, flown with goto at normal / lane speed."""
        self.route = [Waypoint(*self.local_to_ned(p), kind, kind in search_kinds, stop) for p, kind, stop in local_pts]
        self.route_name, self.wp_i = name, 0
        self.set_state(ROUTE, f"{name}: {len(self.route)} waypoints")

    def route_done(self):
        c = self.cfg
        if self.route_name == "zigzag":
            self.log.info("zigzag finished" + ("" if self.dropped else " - the same QR was not found, no drop"))
            return self.go_corner4()
        if self.route_name in ("to corner 4", "to blue search"):
            self.vision.red_on = False
            return self.start_banner(c.blue, "BLUE", self.finish, self.blue_missed)
        if self.route_name in ("to green corridor", "to blue corridor"):
            self.vision.red_on = False
            self.hold_pt = (self.drone.lx, self.drone.ly)
            if self.corr.align:                     # measured on the way -> straight on to the waypoints
                return self.finish_look() if self.vision.board_det is not None and self.board_measured() \
                    else self.start_look()
            self.corr_shift[self.corr_name] = (0.0, 0.0)
            self.set_state(CORR_DOWN, f"before the {self.corr_name.lower()} corridor - straight down to "
                                      f"{self.corr.alt_m} m")
        return False

    def go_corner4(self):
        """After the drop or the last lane: the blue corridor by its waypoints (then RTL), or - blue_corridor off -
        the blue board's search point (blue_banner start_latlon) or the end of the final lane + corner 4, then the
        blue board. blue_skip: RTL at once."""
        c = self.cfg
        if c.blue_skip:
            self.log.info("blue part off")
            return self.finish()
        if c.blue_c.enabled:
            return self.start_corridor(c.blue_c, "BLUE", self.finish)
        if c.blue.start_latlon:
            p = self.latlon_to_ned(*c.blue.start_latlon)
            self.set_route("to blue search", [(self.ned_to_local(p), "blue search point", True)], search_kinds=())
            return False
        d = self.drone
        here = self.ned_to_local((d.lx, d.ly))
        pts = []
        if self.last_lane_end is not None and np.linalg.norm(here - self.last_lane_end) > 0.5:
            pts.append((self.last_lane_end, "final lane", True))
        pts.append((corner4(self.fld, self.cfg.corner4_inset_m), "corner 4", True))
        self.set_route("to corner 4", pts, search_kinds=())
        return False

    def red_ahead(self, target):
        """(entry_m, exit_m, unit dir) of the nearest red zone (red + white border) on the path to target, or None."""
        c, d = self.cfg, self.drone
        if not c.red_enabled or self.zones is None or not self.zones.zones:
            return None
        p = np.array([d.lx, d.ly])
        v = np.asarray(target, float) - p
        L = float(np.linalg.norm(v))
        if L < 0.05:
            return None
        u = v / L
        far = L + 30.0
        best = None
        for outer in self.zones.outers():
            poly = G.ensure_ccw(np.array([self.local_to_ned(q) for q in outer]))
            r = G.clip_segment_convex(p, p + u * far, poly)
            if r is None:
                continue
            entry, exit_ = r[0] * far, r[1] * far
            if entry <= min(L, c.red_lookahead_m) and (best is None or entry < best[0]):
                best = (entry, exit_)
        return None if best is None else (best[0], best[1], u)

    def check_red(self, target):
        """Red zone on the path: go to the stop point (or dash at once if already there). True if the state changed."""
        hit = self.red_ahead(target)
        if hit is None:
            return False
        self.leave_auto()                           # the stop + dash are flown in GUIDED
        c, d = self.cfg, self.drone
        entry, exit_, u = hit
        p = np.array([d.lx, d.ly])
        self.red_dir, self.red_start = u, p
        self.red_stop = p + u * max(0.0, entry - c.red_stop_before_m)
        self.red_end = p + u * (exit_ + c.red_clear_after_m)
        self.trig, self.trig_n = None, 0
        if entry - c.red_stop_before_m <= 0.3:
            self.set_state(RED_DASH, f"red zone {entry:.1f} m ahead - dashing across at {c.red_dash_speed} m/s")
        else:
            self.set_state(RED_STOP, f"red zone {entry:.1f} m ahead (crossing {exit_ - entry:.1f} m) - stopping "
                                     f"{c.red_stop_before_m} m before it")
        return True

    # ------------------------------------------------------------ zigzag lanes in AUTO
    def start_auto(self, i, reason):
        """Fly the lanes in AUTO from lane waypoint i (mission item FIRST_LANE_SEQ + i) at lane_speed.
        AUTO refused by the FC -> the rest of the lanes in GUIDED (as before)."""
        c, d = self.cfg, self.drone
        self.route_name = "zigzag"
        if i >= len(self.route):
            self.log.info("zigzag finished" + ("" if self.dropped else " - the same QR was not found, no drop"))
            return self.go_corner4()
        self.wp_i = i
        if not self.auto_failed:
            try:
                d.mission_reached = None                # (a corridor's last waypoint has a higher seq than the lanes')
                d.set_mission_current(FIRST_LANE_SEQ + i)
                d.set_mode("AUTO")
                d.set_mission_current(FIRST_LANE_SEQ + i)   # again: with MIS_RESTART = 1 AUTO restarts at item 1
                d.change_speed(c.lane_speed)            # AUTO starts at WPNAV_SPEED otherwise
                self.hold_alt = c.search_alt_m
                self.set_state(AUTO_LANE, f"{reason} (lane waypoint {i + 1}/{len(self.route)}, {c.lane_speed} m/s)")
                return False
            except RuntimeError as exc:
                self.auto_failed = True
                self.log.error(f"AUTO not possible ({exc}) - flying the lanes in GUIDED instead")
                if d.flightmode != "GUIDED":
                    d.set_mode("GUIDED")
        self.set_state(ROUTE, f"{reason} [AUTO refused: GUIDED lanes from waypoint {i + 1}/{len(self.route)}]")
        return False

    def leave_auto(self):
        """AUTO -> GUIDED (the Pixhawk brakes and holds). Remembers the lane waypoint AUTO was flying to."""
        d = self.drone
        if d.flightmode != "AUTO":
            return
        lanes = self.state == AUTO_LANE             # (a corridor in AUTO is not a lane)
        if lanes and d.mission_seq is not None and d.mission_seq >= FIRST_LANE_SEQ:
            self.wp_i = min(d.mission_seq - FIRST_LANE_SEQ, len(self.route) - 1)
        d.set_mode("GUIDED")
        self.vx = self.vy = 0.0
        self.hold_pt = (d.lx, d.ly)
        self.send(0.0, 0.0)
        self.log.info(f"AUTO -> GUIDED at lane waypoint {self.wp_i + 1}/{len(self.route)}" if lanes else
                      f"AUTO -> GUIDED ({self.corr_name.lower()} corridor)")

    def step_auto(self, new):
        """AUTO_LANE: the Pixhawk flies the lanes. Here only: red zone ahead -> GUIDED stop + dash; QR seen ->
        GUIDED stop + check; picture lost -> GUIDED hover; last lane waypoint reached -> corner 4."""
        c, d = self.cfg, self.drone
        last = FIRST_LANE_SEQ + len(self.route) - 1
        if d.mission_reached is not None and d.mission_reached >= last:
            self.leave_auto()
            self.wp_i = len(self.route)
            return self.start_auto(self.wp_i, "last lane waypoint reached")
        if d.mission_seq is not None and d.mission_seq >= FIRST_LANE_SEQ:
            self.wp_i = min(d.mission_seq - FIRST_LANE_SEQ, len(self.route) - 1)
        wp = self.route[self.wp_i]
        lost = ("camera picture lost" if self.cam.age() > c.max_frame_age else
                "camera not straight down" if not self.nadir_ok() else "")
        if lost:
            self.leave_auto()
            self.set_state(AUTO_HOLD, f"{lost} - hovering in GUIDED until it is back")
            return False
        if self.check_red((wp.n, wp.e)):
            return False
        if wp.search and self.qr_active():
            if self.same_qr():
                self.leave_auto()
                self.set_state(ALIGN, f"SAME QR confirmed on the lane: fwd {self.est[0]:+.2f} m, "
                                      f"right {self.est[1]:+.2f} m")
                return False
            if new and self.qr_trigger():
                self.leave_auto()
                return False
        self.note = (f"AUTO lane WP {self.wp_i + 1}/{len(self.route)} ({wp.leg}) "
                     f"{math.hypot(wp.n - d.lx, wp.e - d.ly):.1f} m")
        return False

    def follow(self, dt, new):
        c, d = self.cfg, self.drone
        if self.wp_i >= len(self.route):
            return self.route_done()
        wp = self.route[self.wp_i]
        if not self.nadir_ok():
            self.zero("waiting for the camera to look straight down")
            return False
        if self.check_red((wp.n, wp.e)):
            return False
        if wp.search and self.qr_active():
            if self.same_qr():
                self.set_state(ALIGN, f"SAME QR confirmed on the lane: fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return False
            if new and self.qr_trigger():
                return False
        dist = math.hypot(wp.n - d.lx, wp.e - d.ly)
        if dist < (c.wp_arrive_m if wp.stop else c.wp_accept_m):
            self.wp_i += 1
            return False
        to_stop, j = dist, self.wp_i
        while not self.route[j].stop and j + 1 < len(self.route):
            to_stop += math.hypot(self.route[j + 1].n - self.route[j].n, self.route[j + 1].e - self.route[j].e)
            j += 1
        self.goto((wp.n, wp.e), c.lane_speed if wp.search else c.normal_speed, dt, slow_dist=to_stop)
        self.note = f"{self.route_name} WP {self.wp_i + 1}/{len(self.route)} ({wp.leg}) {dist:.1f} m"
        return False

    # ------------------------------------------------------------ QR on the lanes
    def qr_active(self):
        return self.vision.ref is not None and not self.dropped and self.checks_done < self.cfg.max_checks

    def seen_ned(self):
        c, d = self.cfg, self.drone
        res = []
        ref = self.vision.ref
        for s in getattr(self.out, "seen", None) or []:
            fwd, right, down = s[:3]
            if len(s) > 4 and s[4] is not None and ref is not None and s[4] != ref.id:
                continue                            # apriltag: another ID, already known wrong (note_wrong_tags)
            if d.rel_alt > 0.5 and abs(down - d.rel_alt) > c.max_height_err * d.rel_alt:
                continue
            p = s[3] if len(s) > 3 and s[3] is not None else self.to_ned(fwd, right)   # ground point at frame time
            if self.excluded_ned(p):                # the reference / a rejected QR (vision drops them too)
                continue
            if outside_dist(p, self.fence_ned) <= c.qr_in_fence_margin_m:
                res.append(p)
        return res

    def qr_trigger(self):
        c, d = self.cfg, self.drone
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
            self.set_state(STOPPING, f"QR seen at N {self.qr_target[0]:.2f} E {self.qr_target[1]:.2f} - checking it")
            return True
        return False

    def note_wrong_tags(self, out):
        """AprilTag: a tag read with another ID than the reference is a wrong board. Read tag_reject_frames times at
        one ground point, it is marked wrong at once: no stop, no check. A stop / check already running for it ends
        (back to the lane)."""
        c, d, ref = self.cfg, self.drone, self.vision.ref
        for s in getattr(out, "seen", None) or []:
            if len(s) < 5 or s[3] is None or s[4] is None or s[4] == ref.id:
                continue
            _, _, down, ne, tid = s
            if d.rel_alt > 0.5 and abs(down - d.rel_alt) > c.max_height_err * d.rel_alt:
                continue                            # implausible pose: position not trusted
            if self.excluded_ned(ne) or outside_dist(ne, self.fence_ned) > c.qr_in_fence_margin_m:
                continue
            g = next((g for g in self.wrong_seen if g["id"] == tid and math.dist(g["ne"], ne) < c.reject_radius_m),
                     None)
            if g is None:
                g = dict(id=tid, ne=ne, n=0)
                self.wrong_seen.append(g)
            k = g["n"]
            g["ne"] = ((g["ne"][0] * k + ne[0]) / (k + 1), (g["ne"][1] * k + ne[1]) / (k + 1))
            g["n"] += 1
            if g["n"] >= c.tag_reject_frames:
                self.wrong_seen.remove(g)
                self.rejected.append(g["ne"])
                self.log.warning(f"WRONG TAG id {tid} at N {g['ne'][0]:.2f} E {g['ne'][1]:.2f} (reference id "
                                 f"{ref.id}) - ignored from now on, no stop for it")
        if self.state in (STOPPING, APPROACH, QR_CHECK) and self.qr_target is not None and \
                any(math.dist(self.qr_target, r) < c.reject_radius_m for r in self.rejected):
            self.reject("its tag ID is not the reference ID")

    def note_check(self, out):
        """QR_CHECK, every new result: score every clearly read QR in view, grouped by its ground point."""
        c, d, ref = self.cfg, self.drone, self.vision.ref
        for cand in (out.res or {}).get("cands", []):
            ne, down = cand.get("ne"), cand.get("down")
            if ne is None or down is None or ref is None or cand["fixed"] < HM.MIN_FIXED:
                continue                            # no position / fixed patterns not readable: never judged
            if cand["side"] < BATCH_MIN_PX_PER_MODULE * ref.n:
                continue                            # too small to read its data modules reliably
            if d.rel_alt > 0.5 and abs(down - d.rel_alt) > c.max_height_err * d.rel_alt:
                continue                            # implausible pose (wrong corners): its position is not trusted
            g = next((s for s in self.check_seen if math.dist(s["ne"], ne) < c.reject_radius_m), None)
            if g is None:
                g = dict(ne=ne, n=0, low=0, best=0.0)
                self.check_seen.append(g)
            k = g["n"]
            g["ne"] = ((g["ne"][0] * k + ne[0]) / (k + 1), (g["ne"][1] * k + ne[1]) / (k + 1))
            g["n"] += 1
            g["low"] += cand["grid"] < c.batch_reject_grid
            g["best"] = max(g["best"], cand["grid"])

    def batch_reject(self):
        """End of a check without a match: also mark as wrong every OTHER QR read clearly and low enough."""
        c = self.cfg
        for g in self.check_seen:
            if math.dist(g["ne"], self.qr_target) < c.reject_radius_m:
                continue                            # the checked QR itself (rejected by reject())
            if any(math.dist(g["ne"], r) < c.reject_radius_m for r in self.rejected):
                continue
            ok = (g["n"] >= c.batch_reject_min_frames and g["low"] >= c.batch_reject_frac * g["n"]
                  and g["best"] < HM.ACCEPT)
            if ok:
                self.rejected.append(g["ne"])
                self.log.warning(f"WRONG QR also at N {g['ne'][0]:.2f} E {g['ne'][1]:.2f} (checked in the same view: "
                                 f"{g['low']}/{g['n']} frames below {c.batch_reject_grid}, best {g['best']:.2f}) - "
                                 f"ignored from now on, no stop for it")
            else:
                self.log.info(f"QR at N {g['ne'][0]:.2f} E {g['ne'][1]:.2f} not judged ({g['low']}/{g['n']} frames "
                              f"below {c.batch_reject_grid}, best {g['best']:.2f}) - it gets its own check")

    # ------------------------------------------------------------ banners (green_banner_side logic)
    def start_banner(self, bp, name, after, missed):
        """after(): board aligned -> 2 m -> corridor done. missed(why): board not found / not aligned -> the corridor
        is skipped (flying it unaligned at 2 m, below the 8 ft walls, could hit a wall)."""
        self.bp, self.bname, self.after_banner, self.banner_missed = bp, name, after, missed
        self.board, self.bhits, self.bmiss, self.measured = None, 0, 0, 0
        self.goal, self.wait_t, self.aligned, self.banner_found = None, None, 0, False
        self.pass_seg = self.pass_end = self.pass_end_t = self.pass_len = None
        self.vision.red_on = False
        self.vision.board_det = GB.BoardDetector(bp)
        self.point_gimbal(bp.look_left_deg, bp.gimbal_pitch_deg)
        self.hold_pt = (self.drone.lx, self.drone.ly)
        self.set_state(f"{name}_PREP", f"{name.lower()} board: to {bp.search_alt_m} m, camera {cam_dir(bp)}")
        return False

    def track_board(self, new):
        if not new or self.out is None:
            return
        bp, b = self.bp, getattr(self.out, "board", None)
        if b is None or not b["full"] or getattr(self.out, "view", None) is None:
            self.bhits, self.bmiss = 0, self.bmiss + 1
            return
        p = self.to_ned(*b["centre"])
        if self.board is not None and math.dist(p, self.board) > bp.same_board_m:
            self.bhits, self.bmiss = 0, self.bmiss + 1
            return
        a = bp.pos_ema_alpha
        self.board = p if self.board is None else (a * p[0] + (1 - a) * self.board[0], a * p[1] + (1 - a) * self.board[1])
        self.bhits, self.bmiss = self.bhits + 1, 0
        self.measured += 1

    def start_board_search(self):
        bp = self.bp
        self.goal = self.ahead(bp.search_dist_m)
        self.set_state(f"{self.bname}_SEARCH", f"flying {bp.search_dist_m} m forward, camera {cam_dir(bp)} - "
                                               f"looking for the {self.bname.lower()} board")

    def banner_skip_align(self, why):
        self.log.warning(f"{self.bname} board: {why} - not aligned, SKIPPING the corridor")
        self.vision.board_det = None
        self.hold_pt = (self.drone.lx, self.drone.ly)
        return self.banner_missed(why)

    def green_missed(self, why):
        """Green board not found / not aligned: at the search altitude (5 m) straight to the start of lane 1, there
        straight up to the lane altitude, then the AUTO lanes (as after the corridor)."""
        self.goal = self.local_to_ned(self.lane_pts[0][0])
        self.hold_alt = self.bp.search_alt_m
        self.point_gimbal(*NADIR)
        self.set_state(TO_LANES, f"{why} - at {self.hold_alt} m straight to the start of lane 1 "
                                 f"({math.dist(self.goal, (self.drone.lx, self.drone.ly)):.1f} m)")
        return False

    def blue_missed(self, why):
        """Blue board not found / not aligned: no exit corridor, RTL at once (RTL climbs to RTL_ALT first)."""
        return self.finish()

    def upload_pass(self, board_ahead):
        """Aligned (board board_ahead m in front): pass_wps waypoints at pass_alt + LOITER_UNLIM at the last one,
        uploaded as the AUTO mission (the lanes are flown already). pass_end_latlon set: the last one there, the others
        evenly on the straight line from here; otherwise straight along the nose, the last one forward_dist_m ahead. Upload failed -> pass_seg None: the same line in GUIDED. False = the end point is more than
        pass_max_m away (wrong coordinates?): no pass."""
        bp, d = self.bp, self.drone
        self.send(0.0, 0.0)
        here = (d.lx, d.ly)
        if bp.pass_end_latlon:
            end = self.latlon_to_ned(*bp.pass_end_latlon)
            total = math.dist(here, end)
            if total > bp.pass_max_m:
                self.log.error(f"{self.bname.lower()} pass: the end point is {total:.1f} m away (max pass_max_m "
                               f"{bp.pass_max_m} m) - wrong coordinates? no pass")
                return False
            pts = [(here[0] + (end[0] - here[0]) * (i + 1) / bp.pass_wps,
                    here[1] + (end[1] - here[1]) * (i + 1) / bp.pass_wps) for i in range(bp.pass_wps)]
            how = (f"straight to the end point {bp.pass_end_latlon[0]:.7f}, {bp.pass_end_latlon[1]:.7f} "
                   f"({total:.1f} m, bearing {math.degrees(math.atan2(end[1] - here[1], end[0] - here[0])) % 360:.0f} deg)")
        else:
            total = bp.forward_dist_m
            pts = [self.ahead(total * (i + 1) / bp.pass_wps) for i in range(bp.pass_wps)]
            how = f"along the nose ({d.heading:.0f} deg), {total:.1f} m ahead (board {board_ahead:+.1f} m ahead)"
        self.pass_len, self.pass_end = total, pts[-1]     # (also the GUIDED line if AUTO is not possible)
        lat0, lon0, n0, e0 = self.anchor
        items = [dict(self.lane_items[0]), mission_item(DO_CHANGE_SPEED, p1=1.0, p2=bp.forward_speed, p3=-1.0)]
        for n, e in pts:
            lat, lon = ne_to_ll(n - n0, e - e0, lat0, lon0)
            items.append(mission_item(NAV_WAYPOINT, FRAME_REL_ALT, lat=float(lat), lon=float(lon), alt=bp.pass_alt,
                                      ne=(n, e)))
        items.append(mission_item(NAV_LOITER_UNLIM, FRAME_REL_ALT, lat=items[-1]["lat"], lon=items[-1]["lon"],
                                  alt=bp.pass_alt, ne=pts[-1]))
        try:
            d.upload_mission(items)
        except RuntimeError as exc:
            self.log.error(f"{self.bname.lower()} pass: upload failed ({exc}) - the same line in GUIDED")
            return True
        self.pass_seg = (2, len(items) - 2, len(items) - 1)
        self.log.info(f"{self.bname.lower()} pass uploaded: {bp.pass_wps} waypoints {how} at {bp.pass_alt} m: " +
                      ", ".join(f"{it['lat']:.7f} {it['lon']:.7f}" for it in items[2:-1]))
        return True

    def start_pass_auto(self):
        """At pass_alt: the uploaded pass in AUTO. False = AUTO refused (forward_dist_m in GUIDED instead)."""
        bp, d, name = self.bp, self.drone, self.bname
        first = self.pass_seg[0]
        self.vision.board_det = None
        try:
            d.mission_reached = None
            d.set_mission_current(first)
            d.set_mode("AUTO")
            d.set_mission_current(first)            # again: with MIS_RESTART = 1 AUTO restarts at item 1
            d.change_speed(bp.forward_speed)        # AUTO starts at WPNAV_SPEED otherwise
        except RuntimeError as exc:
            self.log.error(f"{name.lower()} pass: AUTO not possible ({exc}) - {self.pass_len:.1f} m forward in GUIDED")
            if d.flightmode != "GUIDED":
                d.set_mode("GUIDED")
            self.pass_seg = None
            return False
        self.set_state(f"{name}_AUTO", f"{name.lower()} pass in AUTO: {bp.pass_wps} waypoints at {bp.pass_alt} m, "
                                       f"{bp.forward_speed} m/s (walls: the flight controller's lidar avoidance)")
        return True

    def step_banner(self, dt, new, sub):
        bp, d = self.bp, self.drone
        name = self.bname
        self.track_board(new)

        if sub == "PREP":
            ready = self.gimbal_ready()
            hdg = bp.heading_deg if bp.heading_deg >= 0.0 else self.home_heading     # nose: set heading / take-off
            facing = hdg is None or self.turn_to(hdg)
            if self.vmove(bp.search_alt_m, bp.descend_speed, dt) and ready and facing:
                self.yaw_cmd = 0.0
                self.board, self.bhits = None, 0
                if bp.shift_dist_m > 0.0:
                    self.goal = self.ahead(bp.shift_dist_m, bp.shift_left_deg)
                    self.set_state(f"{name}_SHIFT", f"{bp.shift_dist_m} m diagonally, {bp.shift_left_deg:g} deg left "
                                                    f"of the nose (nose kept forward), camera {cam_dir(bp)} - "
                                                    f"looking for the {name.lower()} board already")
                else:
                    self.start_board_search()
            return False

        if sub in ("SHIFT", "SEARCH") and self.bhits >= bp.confirm_results and self.board is not None:
            self.measured, self.hold_pt = self.bhits, (d.lx, d.ly)
            f, r = self.body(self.board)
            self.set_state(f"{name}_STOP", f"board confirmed {f:+.2f} m fwd, {r:+.2f} m right - measuring it")
            return False

        if sub == "SHIFT":                          # the diagonal move; a confirmed board stops it (above)
            if self.bmiss >= bp.lost_results:
                self.board = None
            cand = getattr(self.out, "board", None)
            seen = cand is not None and cand["full"]
            dist = self.goto(self.goal, 0.0 if seen else bp.search_speed, dt)
            self.note = f"{name.lower()} diagonal move: {dist:.2f} m to go" + ("  (candidate)" if seen else "")
            if dist < bp.arrive_tol_m or self.elapsed() > 5.0 + 3.0 * bp.shift_dist_m / bp.search_speed:
                self.start_board_search()           # (time limit: a candidate that never confirms pauses the move)
            return False

        if sub == "SEARCH":
            if self.bmiss >= bp.lost_results:
                self.board = None
            dist = math.dist((d.lx, d.ly), self.goal)
            if dist < bp.arrive_tol_m or self.wait_t is not None:
                self.wait_t = self.wait_t or time.time()
                self.send(*self.hold_vel(self.goal, dt))
                if time.time() - self.wait_t > bp.search_end_wait_s:
                    return self.banner_skip_align(f"not seen within {bp.search_dist_m} m")
                return False
            cand = getattr(self.out, "board", None)
            seen = cand is not None and cand["full"]
            self.goto(self.goal, 0.0 if seen else bp.search_speed, dt)
            self.note = f"{name.lower()} search {bp.search_dist_m - dist:.2f} / {bp.search_dist_m} m" + \
                ("  (candidate)" if seen else "")
            return False

        if sub == "STOP":
            self.send(*self.hold_vel(self.hold_pt, dt))
            if self.bmiss >= bp.lost_results:
                self.set_state(f"{name}_SEARCH", "board lost while measuring - searching on")
                return False
            if self.elapsed() >= bp.stop_s and self.measured >= bp.min_measurements:
                f, r = self.body(self.board)
                self.log.info(f"{name} board at N {self.board[0]:.2f} E {self.board[1]:.2f}: {f:+.2f} m fwd, {r:+.2f} m right")
                self.banner_found = True
                if bp.look_left_deg == 0.0:         # camera already straight ahead: no turn
                    self.bhits, self.bmiss, self.aligned = 0, 0, 0
                    self.set_state(f"{name}_ALIGN", f"sliding sideways until the board is ahead ({r:+.2f} m right)")
                    return False
                self.point_gimbal(0.0, bp.gimbal_pitch_deg)
                self.set_state(f"{name}_TURN", "camera straight ahead")
            elif self.elapsed() > 10.0:
                return self.banner_skip_align("board not measured in 10 s")
            return False

        if sub == "TURN":
            self.send(*self.hold_vel(self.hold_pt, dt))
            if self.elapsed() >= 0.5 and self.gimbal_ready():
                self.bhits, self.bmiss, self.aligned = 0, 0, 0
                self.set_state(f"{name}_ALIGN", f"sliding sideways until the board is ahead "
                                                f"({self.body(self.board)[1]:+.2f} m right)")
            return False

        if sub == "ALIGN":
            f, r = self.body(self.board)
            if self.elapsed() > bp.align_timeout_s:
                return self.banner_skip_align(f"align timeout {bp.align_timeout_s} s ({r:+.2f} m off)")
            vx, _ = self.hold_vel(self.hold_pt, dt, kp=bp.kp_hold, along_only=True)    # keep the distance ahead
            e = 0.0 if abs(r) <= 0.03 else r - math.copysign(0.03, r)
            vy = slew(self.vy, clamp(bp.kp_vy * e, -bp.max_vy, bp.max_vy), self.cfg.accel * dt)
            self.send(vx, vy)
            self.aligned = self.aligned + 1 if abs(r) < bp.align_tol_m else 0
            self.note = f"align: board {f:+.2f} m ahead, {r:+.2f} m right ({self.aligned}/{bp.align_frames})"
            if self.aligned >= bp.align_frames:
                self.hold_pt = (d.lx, d.ly)
                if bp.pass_auto and not self.upload_pass(f):
                    return self.banner_skip_align("pass end point too far")
                self.set_state(f"{name}_DESCEND", f"board straight ahead ({r:+.2f} m) - straight down to {bp.pass_alt} m")
            return False

        if sub == "DESCEND":
            if self.vmove(bp.pass_alt, bp.descend_speed, dt, self.hold_pt):
                if self.pass_seg is not None and self.start_pass_auto():
                    return False
                fwd = self.pass_len or bp.forward_dist_m
                self.goal = self.pass_end if self.pass_end is not None else self.ahead(fwd)
                self.set_state(f"{name}_FORWARD", f"at {d.rel_alt:.2f} m - {fwd:.1f} m forward in GUIDED (corridor)")
            return False

        if sub == "AUTO":                           # the Pixhawk flies the pass; it holds at the last one (LOITER_UNLIM)
            if self.elapsed() > bp.pass_timeout_s:
                raise Abort(f"{name.lower()} pass not finished in {bp.pass_timeout_s} s (blocked?) - stopping, take over "
                            f"on the RC")
            first, last, _ = self.pass_seg
            dist = math.dist((d.lx, d.ly), self.pass_end)
            if self.pass_end_t is None and ((d.mission_reached is not None and d.mission_reached >= last)
                                            or dist < CORRIDOR_ARRIVE_M):
                self.pass_end_t = time.time()
                self.log.info(f"{name.lower()} pass: last waypoint reached - {dist:.1f} m to it")
            if self.pass_end_t is not None and (dist < CORRIDOR_ARRIVE_M
                                                or time.time() - self.pass_end_t > CORRIDOR_HOLD_WAIT_S):
                self.log.info(f"{name.lower()} pass done (AUTO)")
                return self.after_banner()
            seq = d.mission_seq
            wp = "-" if seq is None else max(1, min(bp.pass_wps, seq - first + 1))
            self.note = f"{name.lower()} pass AUTO: WP {wp}/{bp.pass_wps}, {dist:.1f} m to the last, alt {d.rel_alt:.2f} m"
            return False

        if sub == "FORWARD":
            dist = self.goto(self.goal, bp.forward_speed, dt)
            self.note = f"corridor: {dist:.2f} m to go"
            if dist < bp.arrive_tol_m:
                self.vision.board_det = None
                self.log.info(f"{name.lower()} corridor done ({'board aligned' if self.banner_found else 'board not found'})")
                return self.after_banner()
            return False
        return False

    def after_green(self):
        self.hold_pt = (self.drone.lx, self.drone.ly)
        self.point_gimbal(*NADIR)
        self.set_state(CLIMB, f"climbing to {self.cfg.search_alt_m} m, camera straight down")
        return False

    def finish(self):
        self.zero()
        self.set_state(RTL, "mission complete - RTL")
        self.drone.rtl()
        return True

    # ------------------------------------------------------------ state machine
    def step(self, dt, new):
        c, d = self.cfg, self.drone
        self.throttle_warning()
        if d.heading is None:
            self.zero("heading unknown - holding")
            return False
        if new and self.out is not None and getattr(self.out, "red", None) is not None and self.zones is not None:
            for ev in self.zones.update(self.out.red, time.time()):
                self.log.warning(f"RED ZONE: {ev}")
        if new and c.target == "apriltag" and self.out is not None and self.qr_active():
            self.note_wrong_tags(self.out)

        s = self.state
        if s.startswith(("GREEN_", "BLUE_")):
            return self.step_banner(dt, new, s.split("_", 1)[1])
        if s in CORRIDOR_STATES:
            return self.step_corridor(dt)

        if s == START_HOVER:
            self.send(*self.hold_vel(self.hold_pt, dt))
            if self.elapsed() >= c.start_hover_s:
                if c.ref_latlon:                    # the reference QR's GPS point (given by the organisers)
                    self.goal = self.latlon_to_ned(*c.ref_latlon)
                    self.set_state(REF_MOVE, f"to the reference point {c.ref_latlon[0]:.7f}, {c.ref_latlon[1]:.7f} "
                                             f"({math.dist(self.goal, (d.lx, d.ly)):.1f} m)")
                else:
                    self.goal = self.ahead(c.ref_dist_m)
                    self.set_state(REF_MOVE, f"{c.ref_dist_m} m forward to the reference QR")
            return False

        if s == REF_MOVE:
            dist = self.goto(self.goal, c.normal_speed if c.ref_latlon else 0.5, dt)
            if dist < c.wp_arrive_m:
                self.reg_point, self.reg_phase = self.goal, None
                self.set_state(REGISTER, "over the reference point - taking the reference QR")
            return False

        if s == REGISTER:
            return self.step_register(dt, new)

        if s == CLIMB:
            ready = self.gimbal_ready()
            if self.vmove(c.search_alt_m, 0.5, dt) and ready:
                self.route = [Waypoint(*self.local_to_ned(p), kind, kind == "lane", stop)
                              for p, kind, stop in self.lane_pts]
                if self.vision.ref is not None:
                    self.vision.set_mode("match")
                self.vision.red_on = c.red_enabled
                return self.start_auto(0, "zigzag in AUTO")
            return False

        if s == TO_LANES:                           # holds hold_alt (5 m) while flying; camera turns straight down
            dist = self.goto(self.goal, c.normal_speed, dt)
            self.note = f"to the start of lane 1 at {self.hold_alt} m: {dist:.1f} m"
            if dist < c.wp_arrive_m:
                return self.after_green()           # straight up to the lane altitude there, then AUTO
            return False

        if s == AUTO_LANE:
            return self.step_auto(new)

        if s == AUTO_HOLD:                          # runs only while the picture is fresh again (base loop)
            self.send(*self.hold_vel(self.hold_pt, dt))
            if self.elapsed() >= 1.0 and self.nadir_ok():
                return self.start_auto(self.wp_i, "camera picture back - AUTO again")
            return False

        if s == ROUTE:
            if self.route_name in ("to green corridor", "to blue corridor") and self.corr.align and self.route:
                end = self.route[-1]                # the corridor start: look for its board on the way there
                if math.hypot(end.n - d.lx, end.e - d.ly) < self.corr.look_start_m:
                    self.board_on()
                if self.vision.board_det is not None:
                    self.track_board(new)
            return self.follow(dt, new)

        if s == RED_STOP:
            dist = self.goto(tuple(self.red_stop), c.normal_speed, dt)
            self.note = f"red zone: {dist:.2f} m to the stop point"
            if dist < 0.2:
                self.set_state(RED_DASH, f"dashing across the red zone at {c.red_dash_speed} m/s")
            return False

        if s == RED_DASH:
            p = np.array([d.lx, d.ly])
            u = self.red_dir
            rem = float((self.red_end - p) @ u)
            if rem <= 0.3:
                self.dashes += 1
                while self.wp_i < len(self.route) and (np.array([self.route[self.wp_i].n, self.route[self.wp_i].e]) - p) @ u < 0.3:
                    self.wp_i += 1                  # waypoints already passed by the dash
                self.zero()
                if self.route_name == "zigzag":
                    return self.start_auto(self.wp_i, f"red zone crossed ({self.dashes}) - back to AUTO")
                self.set_state(ROUTE, f"red zone crossed ({self.dashes}) - back to {c.normal_speed} m/s")
                return False
            v = min(c.red_dash_speed, max(0.5, math.sqrt(2.0 * c.red_decel * rem)))
            off = p - self.red_start
            cross = off - (off @ u) * u              # sideways error from the dash line
            vel = u * v - 0.8 * cross
            h = math.radians(d.heading)
            fwd = vel[0] * math.cos(h) + vel[1] * math.sin(h)
            right = -vel[0] * math.sin(h) + vel[1] * math.cos(h)
            self.send(fwd, right, fast=True)
            self.note = f"RED DASH {v:.1f} m/s, {rem:.1f} m to go"
            return False

        if s == STOPPING:
            self.zero(f"QR seen - stopping {self.elapsed():.1f} / {c.stop_s} s")
            if self.same_qr():
                self.set_state(ALIGN, "SAME QR confirmed")
            elif self.elapsed() >= c.stop_s:
                self.set_state(APPROACH, f"flying over the QR at N {self.qr_target[0]:.2f} E {self.qr_target[1]:.2f}")
            return False

        if s == APPROACH:
            if self.same_qr():
                self.set_state(ALIGN, "SAME QR confirmed")
                return False
            if new:
                near = [p for p in self.seen_ned() if math.dist(p, self.qr_target) < c.trigger_radius_m]
                if near:
                    p = min(near, key=lambda q: math.dist(q, self.qr_target))
                    self.qr_target = (0.5 * (self.qr_target[0] + p[0]), 0.5 * (self.qr_target[1] + p[1]))
            dist = self.goto(self.qr_target, c.approach_speed, dt)
            if self.elapsed() > c.approach_timeout_s:     # not exactly over it: check it from here (it is in view)
                self.log.warning(f"QR not reached in {c.approach_timeout_s} s ({dist:.2f} m off) - checking it from here")
                self.zero()
                self.start_check()
                return False
            if dist < c.approach_radius_m:
                self.zero()
                self.start_check()
            return False

        if s == QR_CHECK:
            self.zero(f"checking the QR {self.elapsed():.1f} / {c.check_s} s")
            if new and self.out is not None:
                self.note_check(self.out)
            if self.same_qr():
                self.set_state(ALIGN, "SAME QR")
            elif self.elapsed() >= c.check_s:
                self.batch_reject()
                self.reject(f"no match in {c.check_s} s")
            return False

        if s == RETURN:
            dist = self.goto(self.resume, c.return_speed, dt)
            if dist < c.return_tol_m or self.elapsed() > 60.0:
                if self.route_name == "zigzag":
                    return self.start_auto(self.wp_i, "back on the lane - AUTO again")
                self.set_state(ROUTE, "back on the lane")
            return False

        if s == SEARCH:                             # QR lost while centring: hold over its spot, re-confirm it
            if self.same_qr():
                self.set_state(ALIGN if self.hold_alt != c.drop_alt_m else DROP_ALIGN, "SAME QR re-confirmed")
                return False
            if self.qr_ned is not None:
                self.send(*self.centre_vel(dt))
                self.note = "QR lost: holding over its spot, re-matching it"
            else:
                self.zero("QR lost: hovering, re-matching it")
            if self.elapsed() > c.search_timeout_s:
                if self.hold_alt == c.drop_alt_m:
                    return self.deliver("QR not re-confirmed at the drop altitude - dropping here")
                self.set_state(RETURN, "QR not re-confirmed - back to the lane")
            return False

        if s == ALIGN:                              # fly over the QR's ground point; every sighting refines it
            if self.qr_lost():
                self.set_state(SEARCH, f"QR not confirmed for {c.align_lost_s} s while centring")
                return False
            self.send(*self.centre_vel(dt))
            e = self.err()
            if self.sighted(new):
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
            self.note = f"centring: {e:.2f} m to the QR ({self.aligned_count}/{c.align_results})"
            if self.aligned_count >= c.align_results or self.elapsed() > c.align_timeout_s:
                self.hold_pt = self.qr_ned
                self.set_state(DROP_DESCEND, f"centred over the QR (error {e:.2f} m) - straight down to "
                                             f"{c.drop_alt_m} m")
            return False

        if s == DROP_DESCEND:
            if self.vmove(c.drop_alt_m, c.drop_descend_speed, dt, self.qr_ned or self.hold_pt):
                self.est, self.misses = None, c.lost_results
                self.qr_seen_t = time.time()        # the QR gets align_lost_s to be confirmed again down here
                self.set_state(DROP_ALIGN, f"at {d.rel_alt:.1f} m - centring again")
            return False

        if s == DROP_ALIGN:
            if self.elapsed() > c.align_timeout_s:
                return self.deliver(f"align timeout at {c.drop_alt_m} m - dropping here")
            self.send(*self.centre_vel(dt))         # over the spot found from above until a new sighting refines it
            e = self.err()
            if self.qr_lost():
                self.note = f"QR not confirmed at the drop altitude - holding over its spot ({e:.2f} m)"
                if self.elapsed() > c.search_timeout_s:
                    return self.deliver("QR not seen at the drop altitude - dropping here (centred from above)")
                return False
            if self.sighted(new):
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
            self.note = f"centring at {c.drop_alt_m} m: {e:.2f} m ({self.aligned_count}/{c.align_results})"
            if self.aligned_count >= c.align_results:
                self.set_state(DROP_HOLD, f"centred (error {e:.2f} m) - holding {c.drop_hold_s} s")
            return False

        if s == DROP_HOLD:
            self.send(*self.centre_vel(dt))
            if self.elapsed() >= c.drop_hold_s:
                return self.deliver(f"held {c.drop_hold_s} s")
            return False

        if s == DROP_CLIMB:
            if self.vmove(c.search_alt_m, 0.5, dt, self.hold_pt):
                self.log.info("back at the search altitude - to the end of the final lane, then corner 4")
                return self.go_corner4()
            return False
        return False

    def step_register(self, dt, new):
        """Hold over the reference point and take HM.REG_SHOTS (8) sharp views of the QR nearest the picture centre.
        No centring over it and no hold first (they took too long)."""
        c, d = self.cfg, self.drone
        self.goto(self.reg_point, 0.2, dt)
        if self.elapsed() < c.ref_settle_s:
            return False
        now = time.time()
        if self.reg_phase is None:
            self.reg_phase, self.reg_t0 = "views", now
            self.vision.set_mode("register")
            self.log.info(f"REGISTER: taking {HM.REG_SHOTS} sharp views of the QR nearest the picture centre")
        waited = now - self.reg_t0
        if self.vision.ref is None:
            if waited > c.register_timeout_s:
                self.log.warning(f"REFERENCE QR NOT TAKEN in {c.register_timeout_s} s - no QR checks / no drop "
                                 f"this flight")
                self.vision.set_mode("idle")
                return self.start_green()
            self.note = self.out.note if self.out is not None and self.out.note else "waiting for views"
            if now - self._reg_log_t >= 2.0:
                self._reg_log_t = now
                self.log.info(f"REGISTER {waited:.0f} / {c.register_timeout_s} s: {self.note}")
            return False
        self.save_reference()
        if self.ref_ned is None:                    # no pose: the QR was near the picture centre, below the drone
            self.ref_ned = (d.lx, d.ly)
        off = math.dist(self.ref_ned, (d.lx, d.ly))
        if off > c.exclude_radius_m:
            self.log.warning(f"the registered QR is {off:.1f} m from the drone - is that the reference QR?")
        self.vision.set_mode("idle")
        ref = self.vision.ref
        self.log.warning(f"REFERENCE TAKEN in {waited:.1f} s ({getattr(ref, 'label', f'QR {ref.n}x{ref.n} modules')})")
        return self.start_green()

    def deliver(self, reason):
        c = self.cfg
        self.zero()
        self.set_state(PAYLOAD, f"{reason} - lowering {c.lower_time_s} s, settling {c.settle_s} s, retracting "
                                f"{c.raise_time_s} s at {self.drone.rel_alt:.1f} m")
        try:
            self.spool.deliver(self.delivery_interlock, self.delivery_tick)
            self.log.info("payload delivered, rope retracted")
        except SpoolError as exc:
            self.log.error(f"payload: {exc} - carrying on")
        self.dropped = True
        self.hold_pt = (self.drone.lx, self.drone.ly)
        self.set_state(DROP_CLIMB, f"climbing back to {c.search_alt_m} m")
        return False

    # ------------------------------------------------------------ Ctrl-C / error: stop and hover, no mode change
    def emergency(self, reason):
        log, d = self.log, self.drone
        if self.spool is not None:
            self.spool.stop()
        log.error(f"STOPPED: {reason}")
        if d is None:
            return
        try:
            d.pump()
            if d.flightmode == "AUTO" and d.armed():    # the script's own AUTO lanes: stop them, hover in GUIDED
                d.command_mode("GUIDED")
                end = time.time() + 3.0
                while d.flightmode != "GUIDED" and time.time() < end:
                    time.sleep(0.1)
                    d.pump()
            if d.flightmode != "GUIDED" or not d.armed():
                log.info(f"mode {d.flightmode}, armed={d.armed()} - not commanding anything")
                return
            for _ in range(5):
                d.send_body_velocity(0.0, 0.0, 0.0, 0.0)
                time.sleep(0.05)
            log.warning("HOVERING in GUIDED (the drone holds position once commands stop) - take over on the RC")
        except Exception as exc:
            log.error(f"stop command failed: {exc}")

    # ------------------------------------------------------------ display / close
    def show(self):
        c, o, d = self.cfg, self.out, self.drone
        if self.display is not None and self.display.quit:
            raise KeyboardInterrupt("q pressed in the window")
        if self.state == "PREFLIGHT" and d is not None and o is not None:
            now = time.time()
            if now - self._tick_t >= 1.0 / c.loop_hz:
                self._tick_t = now
                self.log_row(now, now - o.ts, False)
        if (not c.display and not c.record) or o is None:
            return
        lines = [(f"STATE {self.state}   mode {d.flightmode if d else '-'}   alt {d.rel_alt if d else 0:.1f} m"
                  f"{'   DRY-RUN' if c.dry_run else ''}", WHITE),
                 (f"reference {'TAKEN' if self.vision.ref is not None else 'none'}   dropped {self.dropped}   "
                  f"checks {self.checks_done}   red zones {len(self.zones.zones) if self.zones else 0}  "
                  f"dashes {self.dashes}", WHITE)]
        b = getattr(o, "board", None)
        if self.vision.board_det is not None:
            lines.append((f"{self.bname} board: " + (f"{b['label']}" if b else "not in view"), GREEN if b else AMBER))
        elif o.pose is not None:
            lines.append((f"SAME QR  fwd {o.pose['fwd']:+.2f} right {o.pose['right']:+.2f} m", GREEN))
        lines.append((f"cmd vx {self.vx:+.2f} vy {self.vy:+.2f} vz {self.vz:+.2f}   vision {o.ms:.0f} ms   "
                      f"loop {self.loop_fps:.1f} Hz   cam {self.cam_fps:.0f} fps", WHITE))
        if self.note:
            lines.append((self.note, RED if self.state == RED_DASH else AMBER))
        if self.display is None:
            cv2.destroyAllWindows()
            self.display = Display(c, self.NAME, self.log)
        self.display.submit(o, lines, self.vision.pnp.dist, self.recording, recent_messages(self.log))

    def close(self):
        if self.gimbal is not None:
            self.gimbal.close()
        super().close()


# =====================================================================
# --plan-only / --camera-test
# =====================================================================
def plan_only(cfg, log):
    sky, fld = apply_field(cfg)
    res = PP.initial_plan(fld, sky)
    problems, pct = PP.check_plan(fld, res, sky, verbose=False)
    problems = [p for p in problems if not p.startswith("stopping budget")]   # SkyScan bypass margin: not used here
    PP.print_plan(fld, res, sky, pct, problems)
    PP.write_files(fld, res, sky)
    try:
        PP.plot_plan(fld, res, sky, "plan.png", title=f"final_aerothon - field {cfg.field!r}")
    except ImportError:
        log.warning("matplotlib not installed - no plan.png")
    c4 = corner4(fld, cfg.corner4_inset_m)
    pts, last_end, _ = lane_plan(fld, sky, fld.home)
    log.info(f"field {cfg.field!r}: {len(fld.lanes)} lanes, {fld.lane_spacing:.2f} m apart at {cfg.search_alt_m} m, "
             f"{len(pts)} waypoints; final lane ends at LOCAL ({last_end[0]:.1f}, {last_end[1]:.1f}), corner 4 point "
             f"({c4[0]:.1f}, {c4[1]:.1f}); files in {cfg.plan_dir}")
    return 0 if not problems else 1


def camera_test(cfg, what, log):
    if what == "qr":
        return QL.camera_test(replace(cfg, alt=cfg.search_alt_m), log)
    bp = cfg.green if what == "green" else cfg.blue
    sc = GB.SideConfig()
    for k in ("camera", "frame_width", "frame_height", "loop_video", "preflight_camera_timeout", "set_gimbal",
              "siyi_yaw_positive_left", "gimbal_check_s", "gimbal_tol_deg", "calib"):
        setattr(sc, k, getattr(cfg, k))
    for f in fields(BannerParams):
        if hasattr(sc, f.name):
            setattr(sc, f.name, getattr(bp, f.name))
    sc.search_look_left_deg, sc.gimbal_pitch_deg, sc.alt = bp.look_left_deg, bp.gimbal_pitch_deg, bp.search_alt_m
    return GB.camera_test(sc, log)


# =====================================================================
# MAIN
# =====================================================================
def main():
    mode, what = None, "qr"
    if "--plan-only" in sys.argv:
        sys.argv.remove("--plan-only")
        mode = "plan"
    if "--camera-test" in sys.argv:
        i = sys.argv.index("--camera-test")
        if i + 1 < len(sys.argv) and sys.argv[i + 1] in ("qr", "green", "blue"):
            what = sys.argv.pop(i + 1)
        sys.argv.remove("--camera-test")
        mode = "camera"
    cfg = base.parse_config(AeroConfig, __doc__)
    if not hasattr(cfg, "green") or not hasattr(cfg, "green_c"):    # parse_config may rebuild the object: keep the
        full = AeroConfig.from_file()                                # banner and corridor sections
        cfg.green, cfg.blue, cfg.green_c, cfg.blue_c = full.green, full.blue, full.green_c, full.blue_c
    if not cfg.corridors:                           # nothing of the corridors: not uploaded, not checked
        cfg.green_c, cfg.blue_c = replace(cfg.green_c, enabled=False), replace(cfg.blue_c, enabled=False)
    log = setup_logging(cfg.log_dir, AeroMission.NAME)
    use_matcher(cfg, log)
    if mode == "plan":
        sys.exit(plan_only(cfg, log))
    if mode == "camera":
        sys.exit(camera_test(cfg, what, log))
    log.info("config: " + json.dumps(asdict(cfg)))
    sys.setswitchinterval(SWITCH_INTERVAL_S)    # the camera decoder thread gets the CPU back quickly
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    m = AeroMission(cfg, log)
    try:
        if m.run() is False:
            log.info("quit before takeoff - nothing was flown")
        else:
            log.info("mission finished")
    except PilotTookOver as e:
        log.warning(f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
    finally:
        m.close()


if __name__ == "__main__":
    main()
