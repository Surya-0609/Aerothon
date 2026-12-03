"""
config.py  --  SkyScan settings for the FINAL mission (copy of skyscan_mission/config.py).
Team VaanYukthi, SAE AeroTHON 2026: zigzag search of the open surface, live red-zone detection + avoidance.

In the final mission this file sets the FIELD (HOME, fence corners), the zigzag (SEARCH_ALT_M, speeds,
lanes), the red zone and the safety limits of the path-following part. Everything else (link, banners,
QR, payload, corner 4) is in ../config/mission_config.json.
NOT used here: CONNECTION_STRING (the link is "drone"."conn" in mission_config.json), END_ACTION (the
final mission continues to fence corner 4 instead of RTL after the zigzag), GIMBAL_CONTROL / GIMBAL_YAW_TOL_DEG
(the final mission points the gimbal itself, gimbal_keeper.py), VIDEO_* (the final mission reads the camera
with common/camera_stream.py: own process, 4 MB buffer, corrupted frames dropped).

Units are in the names (_M metres, _MS metres/second, _DEG degrees, _S seconds, _V volts ...).
The values are checked when this file is imported; a bad value stops everything with a clear message.

After editing:   python ../run_mission.py --plan-only      (prints the plan, writes output/plan.png)
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))

# =====================================================================================
# MAVLink link  (NOT USED by the final mission: see "drone"."conn" in config/mission_config.json)
# =====================================================================================
# SITL default. Real drone through Mission Planner forwarding: "udpin:0.0.0.0:14551"
# (Mission Planner > Ctrl+F > MAVLink > UDP Outbound 127.0.0.1:14551), or directly to the
# SIYI HM30 like set_mode.py:  "udpout:192.168.144.12:19856".
#CONNECTION_STRING = "tcp:127.0.0.1:5763"
CONNECTION_STRING = "udpout:192.168.144.12:19856"

SOURCE_SYSTEM_ID = 254          # our GCS id (Mission Planner is 255, so we never clash with it)

# =====================================================================================
# FIELD  --  pick the field with ONE word. Everything that belongs to a field (HOME, fence corners,
# frame) lives in its profile below, so the values can never get mixed between fields.
# =====================================================================================
FIELD = "small"                 # "small" (15 x 10 m first flight), "old" (40 x 30 m) or "test"

# Corner order (same for every field), as seen from HOME looking into the field:
#      2 ---------- 3
#      |            |
#      1 ---------- 4          1 = start edge, LEFT corner (lane 1 always starts at point 1)
#           HOME
FIELDS = {
    # first field: corners typed in metres (x = North, y = West), HOME 15 m south of the start edge
    "old": dict(
        HOME_LAT=11.07917486, HOME_LON=76.98810920,
        FENCE_INPUT="LOCAL",
        FENCE_LOCAL_M=[(0.0, 30.0), (40.0, 30.0), (40.0, 0.0), (0.0, 0.0)],     # 1 SW, 2 NW, 3 NE, 4 SE
        FENCE=[(11.07931, 76.98797), (11.07967, 76.98797), (11.07967, 76.98824), (11.07931, 76.98824)],
        HOME_LOCAL_M=(-15.0, 15.0),
        FIELD_X_HEADING_DEG=0.0,
    ),
    # small first-flight field: an exact 15 x 10 m rectangle fitted INSIDE the 4 points marked on site
    #   1 (11.0793249, 76.9883774)  2 (11.0793262, 76.9882312)  3 (11.0794302, 76.9882259)  4 (11.0794210, 76.9883707)
    # (that area is ~16 x 11 m and not square; the rectangle is aligned with mark 1 -> 2 and centred in it,
    # 0.1 .. 0.7 m inside the marks). Same HOME as "old". LOCAL frame = the "old" field's (x North, y West),
    # used only for KNOWN_RED_ZONES. Lanes run West (1 -> 2), starting at the East edge (corners 1 / 4).
    # Too narrow to bypass the 10 ft zone; with RED_ZONE = "test5ft" the 5 ft banner can be bypassed.
    "small": dict(
        # 5 ft banner centre = the rectangle's centre (11.07937360, 76.98830095). Plan-checked at 5 m /
        # 0.5 m/s: both lanes bypass it (shift, parallel, return) for a centre 5.75 .. 9.25 m from the East
        # edge on the centre line, i.e. up to 1.75 m East / West of the field centre.
        KNOWN_RED_ZONES=[dict(x=7.12, y=-5.95, rotation_deg=0.0)],
        HOME_LAT=11.0792472, HOME_LON=76.9881132,
        FENCE_INPUT="LATLON",
        FENCE=[(11.07930961, 76.98806343),     # 1  start edge, SE
               (11.07944435, 76.98806343),     # 2  far edge,   SW
               (11.07944435, 76.98815497),     # 3  far edge,   NW
               (11.07930961, 76.98815497)],    # 4  start edge, NE
        FENCE_LOCAL_M=[],
        HOME_LOCAL_M=(-15.0, 15.0),
        FIELD_X_HEADING_DEG=0.0,
    ),
    # test field: an exact 40 x 30 m rectangle fitted INSIDE the area marked on site
    #   1 (11.0767229, 76.9869706)  2 (11.0763149, 76.9870403)  3 (11.0762781, 76.9867587)  4 (11.0766992, 76.9866970)
    # (that area is ~46-47 x 30-31 m and not square; the rectangle starts 3 m in from marks 1-4)
    "test": dict(
        HOME_LAT=11.0768177, HOME_LON=76.9868016,
        FENCE_INPUT="LATLON",
        FENCE=[(11.07670381, 76.98697381),       # 1  start edge, left  (East)
               (11.07634823, 76.98702654),       # 2  far edge,   left  (East)
               (11.07630942, 76.98675479),       # 3  far edge,   right (West)
               (11.07666500, 76.98670206)],      # 4  start edge, right (West)
        FENCE_LOCAL_M=[(0.0, 30.0), (40.0, 30.0), (40.0, 0.0), (0.0, 0.0)],     # same field in its own frame
        HOME_LOCAL_M=(-15.26, 13.21),
        FIELD_X_HEADING_DEG=171.72,
    ),
}
# How to add a NEW field from the organiser's lat/lon sheet: copy the "test" profile, give it a name,
# type HOME_LAT/HOME_LON and the 4 corners into FENCE (order 1-2-3-4 above), keep FENCE_INPUT="LATLON",
# and set FIELD = "<name>". For LATLON fields HOME_LOCAL_M / FIELD_X_HEADING_DEG do NOT change the lanes
# (they are computed from the corners); they only place the LOCAL frame used by KNOWN_RED_ZONES
# (sim / dry-run). (0.0, 0.0) and 0.0 are fine there.

_field = FIELDS[FIELD] if FIELD in FIELDS else {}
HOME_LAT = _field.get("HOME_LAT")                  # take-off point = Mission Planner "Home Location"
HOME_LON = _field.get("HOME_LON")
FENCE_INPUT = _field.get("FENCE_INPUT")            # "LOCAL" (metres) or "LATLON" (degrees)
FENCE_LOCAL_M = _field.get("FENCE_LOCAL_M")        # corners in metres in the LOCAL frame
FENCE = _field.get("FENCE")                        # corners as (lat, lon)
HOME_LOCAL_M = _field.get("HOME_LOCAL_M")          # where HOME is in the LOCAL frame
FIELD_X_HEADING_DEG = _field.get("FIELD_X_HEADING_DEG")   # LOCAL x axis, deg clockwise from North
                                                   # (LOCAL y is 90 deg to the left of x)
# Pre-flight: refuse to fly if the drone is farther than this from HOME (wrong field / SITL start).
HOME_MAX_DISTANCE_M = 10.0
# Lanes, lane changes and routes stay this far inside the fence.
FENCE_BUFFER_M = 3.0
# A red-zone BYPASS line may come this close to the fence (flowchart step 5 "cross boundary").
# Smaller than FENCE_BUFFER_M so a bypass on the fence side is possible and the strip between the
# zone and the fence (where a QR may lie) is still seen. Never closer than GPS error + wind.
BYPASS_FENCE_BUFFER_M = 2.0

# =====================================================================================
# Search pattern
# =====================================================================================
# Where lane 1 starts:
#   "point1" = ALWAYS at FENCE point 1 (the first corner in the list): lanes run along the long side,
#              starting on the short edge that touches point 1, and step away from point 1.
#              START_CORNER is then ignored. HOME's position does not matter.
#   "auto"   = the short (~30 m) edge nearest HOME, at START_CORNER
#   0..3     = fence edge index (edge i joins corner i and corner i+1 of the list), at START_CORNER
START_EDGE = "point1"
# Only for START_EDGE "auto" / index: corner of the start edge, standing on it facing into the field.
START_CORNER = "LEFT"
# Derived: starting at the left corner means the lanes step left-to-right.
SWEEP_DIRECTION = "L->R" if START_CORNER == "LEFT" else "R->L"
# Region every QR must be seen in: "FENCE" (the whole field, safest) or "INSET" (fence minus buffer).
# 5 m TEST (small field, 5 ft banner): "FENCE" makes the planner fly 2 lanes (zigzag + lane change + a
# bypass on each lane). At 5 m the view ends ~1.7 m ahead/behind, so the ~1.3 m strips at both lane ends
# are not seen -> 80 % -> minimum lowered to 75 for this test. COMPETITION (10 m): "FENCE" and 95.0.
COVERAGE_REGION = "FENCE"
COVERAGE_MIN_PCT = 75.0         # plan / flight fails loudly below this. COMPETITION: 95.0

TAKEOFF_ALT_M = 5.0             # GUIDED take-off height above HOME
SEARCH_ALT_M = 5.0              # zigzag height above HOME (sets the camera footprint). COMPETITION: 10.0
CLIMB_RATE_MS = 0.7             # vertical speed when changing from take-off to search height

# Horizontal speed limits. Search, transit, detour and return speeds must all lie in this range.
# 5 m TEST: the zone is seen only ~2 m ahead at 5 m, so the search / bypass legs fly at 0.5 m/s to stop
# in time. COMPETITION (10 m): SPEED_MIN_MS 1.0, SEARCH / DETOUR / AVOID_VY 1.0.
SPEED_MIN_MS = 0.5
SPEED_MAX_MS = 1.5
SEARCH_SPEED_MS = 0.5           # along the lanes (1.2 leaves no stopping margin at 10 m with the measured 0.30 s video delay)
TRANSIT_SPEED_MS = 1.5          # HOME -> lane 1 and lane-change legs
DETOUR_SPEED_MS = 0.5           # parallel leg beside the red zone
RETURN_SPEED_MS = 1.2           # last lane -> safe exit point
AVOID_VY_MS = 0.5               # "small" sideways speed for the bypass shift (and shift back)

# =====================================================================================
# Red zone (one square banner, position unknown before the flight)
# =====================================================================================
# Pick the banner with ONE word (its size, the size filter and the clearance belong together):
#   "competition" = the 10 x 10 ft zone of the event.          ALWAYS this one at the competition.
#   "test5ft"     = our 5 x 5 ft practice banner: half the size, half the clearance, so a bypass also fits
#                   in the 15 x 10 m "small" field. NEVER fly the event with it: a 10 ft zone (9.3 m2) is
#                   bigger than its 3.5 m2 limit and would be IGNORED.
RED_ZONE = "test5ft"
RED_ZONES = {
    "competition": dict(RED_ZONE_SIZE_FT=10.0, REDZONE_MIN_FULL_AREA_M2=6.0, REDZONE_MAX_AREA_M2=14.0,
                        REDZONE_SAFETY_MARGIN_M=3.0, REDZONE_ABORT_DISTANCE_M=1.5),
    # clearance 1.2 m (not 1.5): at 5 m height the zone is seen only ~2 m ahead; 1.2 m still stops in time
    "test5ft": dict(RED_ZONE_SIZE_FT=5.0, REDZONE_MIN_FULL_AREA_M2=1.5, REDZONE_MAX_AREA_M2=3.5,
                    REDZONE_SAFETY_MARGIN_M=1.2, REDZONE_ABORT_DISTANCE_M=0.6),
}
_rz = RED_ZONES[RED_ZONE] if RED_ZONE in RED_ZONES else {}
RED_ZONE_SIZE_FT = _rz.get("RED_ZONE_SIZE_FT")      # red square side (10 ft = 3.048 m, 5 ft = 1.524 m)
RED_BORDER_FT = 0.5             # white border around the red square (0 if none)
# #FF0000 in OpenCV HSV (H 0..179). Red wraps around 0, so two hue bands.
# S/V lower limits are loose because sun and shadow shift the colour.
RED_HSV_RANGES = [
    ((0, 120, 60), (8, 255, 255)),
    ((170, 120, 60), (179, 255, 255)),
]
# AND red must dominate green and blue: R >= RED_MIN_RATIO * max(G, B).
# #FF0000 banner: 2.7 (washed out by sun) .. 4+ (shadow); skin ~1.3-1.5, orange/brown ~1.5. 1 = off.
RED_MIN_RATIO = 1.8
REDZONE_MIN_FULL_AREA_M2 = _rz.get("REDZONE_MIN_FULL_AREA_M2")   # fully visible blob: ground area in
REDZONE_MAX_AREA_M2 = _rz.get("REDZONE_MAX_AREA_M2")             #   [min, max] (10 ft: 9.29 m2, 5 ft: 2.32 m2)
REDZONE_MIN_PARTIAL_AREA_M2 = 0.05  # smallest edge-of-frame sliver that is considered at all
REDZONE_PARTIAL_CONFIRM_AREA_M2 = 0.25  # a partial blob needs this much visible area to confirm ...
REDZONE_PARTIAL_CONFIRM_CHORD_M = 0.95  # ... and this much length along the image edge (a real 3 m square
                                        # showing >= 0.25 m2 always shows >= 1.0 m; shirts/bags do not)
REDZONE_MIN_SOLIDITY = 0.85         # area / convex-hull area
REDZONE_MAX_ASPECT = 1.4            # long side / short side of a fully visible blob
REDZONE_SIZE_TOL = 0.15             # visible extent may exceed the known size by this fraction
CONFIRM_FRAMES = 3                  # consecutive accepted frames before a zone is believed
REDZONE_SAFETY_MARGIN_M = _rz.get("REDZONE_SAFETY_MARGIN_M")     # path never comes closer than this to red + border
REDZONE_ABORT_DISTANCE_M = _rz.get("REDZONE_ABORT_DISTANCE_M")   # closer than this in flight -> HOLD_MODE
DETOUR_EXTRA_M = 0.5                # detour lines are placed this much outside the keep-out
CLEAR_EXTRA_M = 0.5                 # "cleared" = this far past the keep-out along the lane
AVOID_CENTRE_BAND_M = 0.5           # |zone offset from lane| below this counts as CENTRE
# Known zone centres -- ONLY for sim_test.py and dry-runs, never used to plan a real flight.
# LOCAL frame metres; rotation_deg turns the square (0 = sides along x / y).
# A field profile may bring its own ("KNOWN_RED_ZONES" key); otherwise this one.
KNOWN_RED_ZONES = _field.get("KNOWN_RED_ZONES", [
    dict(x=24.0, y=20.0, rotation_deg=10.0),
])

# =====================================================================================
# Camera (SIYI A8 mini, gimbal pointing straight down, image-up = drone forward)
# =====================================================================================
CALIBRATION_DIR = _os.path.join(_HERE, "calibration")   # a8mini_calib.json, else K.npy / dist.npy / img_size.npy
CAMERA_RTSP_URL = "rtsp://192.168.144.25:8554/main.264"
VIDEO_BACKEND = "pyav"              # "pyav" (pip install av) or "opencv"; "auto" = pyav if installed. Both use the
                                    # FFmpeg low-delay options in video.py. Measured on this A8 mini (1080p25 HEVC):
                                    # opencv 328 ms (max 375), pyav 320 ms (max 563 spikes), old reader 859 ms.
                                    # pyav because only it can see (and drop) frames corrupted by lost packets.
VIDEO_JITTER_S = 0.10               # wait up to this long for a late / out-of-order radio packet before a frame is
                                    # decoded without it (0 = never wait: every late packet smears a frame).
                                    # Adds delay ONLY when a packet is late.
VIDEO_DROP_CORRUPT = True           # drop frames the decoder marks corrupt (pyav): never shown, never detected on
VIDEO_RTSP_TRANSPORT = "udp"        # "udp" = lowest latency, and a lost radio packet only smears a frame;
                                    # "tcp" re-sends lost packets but a slow reader then FREEZES the SIYI stream
VIDEO_READER_PROCESS = True         # True: the video reader runs in its own process, so detection / display /
                                    # MAVLink can never starve it (a starved reader froze the stream in the
                                    # 27-10 QR flights). False only to debug the reader in this process.
# Gimbal: this ONE angle is both what the gimbal is commanded to and what the ground projection uses.
GIMBAL_PITCH_DEG = -90.0            # -90 = straight down (nadir); A8 mini range +25 .. -90
GIMBAL_CONTROL = "siyi"             # "siyi" = SIYI SDK over UDP (no FC needed), "mavlink" = via the FC
                                    # (MNT1_TYPE=8), "none" = do not command, point it yourself
GIMBAL_IP = "192.168.144.25"        # SIYI SDK address (the camera)
GIMBAL_PORT = 37260
GIMBAL_TOL_DEG = 5.0                # measured PITCH must be within this of the command (pre-flight + in flight)
GIMBAL_YAW_TOL_DEG = 10.0           # measured YAW (relative to the drone) within this. In follow mode the gimbal
                                    # lags the drone's yaw swings by 5-6 deg (flight 28-10: frames ignored at
                                    # +5.9). At nadir a yaw error only rotates the picture: <= 0.35 m sideways
                                    # for a zone first seen 2 m ahead, <= 0.6 m at the edge of the usable view.
GIMBAL_STABILIZED = True            # True: the gimbal cancels drone roll/pitch (3-axis gimbal)
PROCESS_WIDTH_PX = 960              # frames are resized to this width for detection (K is scaled)
VIDEO_LATENCY_S = 0.30              # frame shown at t was taken at t - latency (pose buffer lookup);
                                    # measure it: python fly_mission.py --latency-test
CAMERA_LOST_S = 2.0                 # no frame for longer than this -> hover / fallback
CAMERA_RECOVER_WAIT_S = 5.0         # then hover up to this long for the stream before HOLD_MODE (0 = at once)
CAMERA_USABLE_FRACTION = 0.90       # trust only this central fraction of the image for coverage
LANE_OVERLAP = 0.25                 # sidelap between neighbouring lanes (0 .. 0.5)
QR_SIZE_M = 1.0                     # QR side length
DETECT_FPS_EXPECTED = 15.0          # used only for the stopping-distance budget printout
FC_DECEL_MS2 = 2.0                  # assumed braking deceleration (stopping budget printout)

# =====================================================================================
# Waypoints / control
# =====================================================================================
CONTROL_RATE_HZ = 10.0              # velocity commands per second (GUIDED needs > 0.33 Hz)
WP_ACCEPT_RADIUS_M = 0.5            # waypoint reached when closer than this ...
WP_ACCEPT_SPEED_MS = 0.5            # ... and slower than this
WP_HOLD_S = 0.0                     # hold time at each waypoint
WP_TIMEOUT_FACTOR = 2.5             # leg timeout = leg time * factor + extra, then HOLD_MODE
WP_TIMEOUT_EXTRA_S = 15.0
STOP_SPEED_MS = 0.3                 # "stopped" = groundspeed below this
END_ACTION = "RTL"                  # only RTL is supported
# False: RTL straight from the end of the last lane (only if that RTL line clears the red zone;
#        otherwise it automatically flies to a safe exit point first).
# True:  always fly to the fence edge nearest HOME first, then RTL.
RETURN_VIA_SAFE_EXIT = False

# =====================================================================================
# Safety limits
# =====================================================================================
# Battery: NO check in this script. The flight controller's battery failsafe (BATT_LOW_VOLT /
# BATT_FS_LOW_ACT, set in Mission Planner) handles it; pre-flight refuses to fly if BATT_FS_LOW_ACT is 0.
# When the FC switches mode (failsafe RTL / LAND) the script sees it and stops commanding at once.
HOLD_MODE = "POSHOLD"               # mode the script switches to on an abort / Ctrl+C, so the pilot takes over
                                    # with the sticks. "POSHOLD" or "LOITER" (must be on your RC mode switch too)
MAX_DISTANCE_FROM_HOME_M = 80.0     # in flight beyond this -> HOLD_MODE
MAX_ALT_M = 20.0                    # in flight above this -> HOLD_MODE
MIN_SATELLITES = 10
MAX_HDOP = 1.5

# =====================================================================================
# Output
# =====================================================================================
OUTPUT_DIR = _os.path.join(_HERE, "output")


# =====================================================================================
# Validation (runs on import -- do not edit below this line)
# =====================================================================================
import math  # noqa: E402

FT_TO_M = 0.3048


class ConfigError(ValueError):
    pass


def _validate():
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    def is_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    need(isinstance(CONNECTION_STRING, str) and ":" in CONNECTION_STRING,
         f"CONNECTION_STRING looks wrong: {CONNECTION_STRING!r}")
    if FIELD not in FIELDS:
        raise ConfigError(f"FIELD = {FIELD!r} is not one of the profiles in FIELDS: {', '.join(FIELDS)}")
    for k in ("HOME_LAT", "HOME_LON", "FENCE_INPUT", "FENCE_LOCAL_M", "FENCE", "HOME_LOCAL_M", "FIELD_X_HEADING_DEG"):
        if k not in FIELDS[FIELD]:
            raise ConfigError(f"field profile {FIELD!r} is missing {k}")
    need(-90 <= HOME_LAT <= 90 and -180 <= HOME_LON <= 180, "HOME_LAT/HOME_LON out of range")
    need(len(HOME_LOCAL_M) == 2 and all(is_num(v) for v in HOME_LOCAL_M), "HOME_LOCAL_M must be (x, y)")
    need(FENCE_INPUT in ("LOCAL", "LATLON"), f"FENCE_INPUT must be 'LOCAL' or 'LATLON', not {FENCE_INPUT!r}")
    pts = FENCE_LOCAL_M if FENCE_INPUT == "LOCAL" else FENCE
    need(len(pts) >= 3, "the fence needs at least 3 corners")
    need(all(len(p) == 2 and all(is_num(v) for v in p) for p in pts), "every fence corner must be 2 numbers")
    if FENCE_INPUT == "LATLON":
        need(all(-90 <= p[0] <= 90 and -180 <= p[1] <= 180 for p in FENCE), "FENCE has an invalid lat/lon")
        need(all(abs(p[0] - HOME_LAT) < 0.01 and abs(p[1] - HOME_LON) < 0.01 for p in FENCE),
             "FENCE corners are more than ~1 km from HOME -- typo in a lat/lon?")
    need(0.0 <= FENCE_BUFFER_M <= 10.0, "FENCE_BUFFER_M must be 0..10 m")
    need(1.0 <= BYPASS_FENCE_BUFFER_M <= FENCE_BUFFER_M,
         "BYPASS_FENCE_BUFFER_M must be 1.0 .. FENCE_BUFFER_M (GPS error + wind)")
    need(START_EDGE in ("point1", "auto") or (isinstance(START_EDGE, int) and 0 <= START_EDGE < len(pts)),
         "START_EDGE must be 'point1', 'auto' or a fence edge index")
    need(START_CORNER in ("LEFT", "RIGHT"), "START_CORNER must be 'LEFT' or 'RIGHT'")
    need(SWEEP_DIRECTION in ("L->R", "R->L"), "SWEEP_DIRECTION must be 'L->R' or 'R->L'")
    need(COVERAGE_REGION in ("FENCE", "INSET"), "COVERAGE_REGION must be 'FENCE' or 'INSET'")
    need(50.0 <= COVERAGE_MIN_PCT <= 100.0, "COVERAGE_MIN_PCT must be 50..100")

    need(2.0 <= TAKEOFF_ALT_M <= MAX_ALT_M, f"TAKEOFF_ALT_M must be 2..MAX_ALT_M ({MAX_ALT_M})")
    need(3.0 <= SEARCH_ALT_M <= MAX_ALT_M, f"SEARCH_ALT_M must be 3..MAX_ALT_M ({MAX_ALT_M})")
    need(0.2 <= CLIMB_RATE_MS <= 2.0, "CLIMB_RATE_MS must be 0.2..2.0")
    need(0.5 <= SPEED_MIN_MS < SPEED_MAX_MS <= 5.0, "need 0.5 <= SPEED_MIN_MS < SPEED_MAX_MS <= 5")
    for name in ("SEARCH_SPEED_MS", "TRANSIT_SPEED_MS", "DETOUR_SPEED_MS", "RETURN_SPEED_MS", "AVOID_VY_MS"):
        v = globals()[name]
        need(is_num(v) and SPEED_MIN_MS <= v <= SPEED_MAX_MS,
             f"{name} = {v} must lie in SPEED_MIN_MS..SPEED_MAX_MS ({SPEED_MIN_MS}..{SPEED_MAX_MS})")

    if RED_ZONE not in RED_ZONES:
        raise ConfigError(f"RED_ZONE = {RED_ZONE!r} is not one of: {', '.join(RED_ZONES)}")
    need(1.0 <= RED_ZONE_SIZE_FT <= 40.0, "RED_ZONE_SIZE_FT must be 1..40")
    need(0.0 <= RED_BORDER_FT <= 5.0, "RED_BORDER_FT must be 0..5")
    need(1.0 <= RED_MIN_RATIO <= 2.5, "RED_MIN_RATIO must be 1.0..2.5 (above 2.5 a sun-washed banner is lost)")
    need(len(RED_HSV_RANGES) >= 1 and all(len(lo) == 3 and len(hi) == 3 for lo, hi in RED_HSV_RANGES),
         "RED_HSV_RANGES must be a list of ((h,s,v), (h,s,v)) pairs")
    for lo, hi in RED_HSV_RANGES:
        need(0 <= lo[0] <= hi[0] <= 179 and all(0 <= lo[i] <= hi[i] <= 255 for i in (1, 2)),
             f"bad HSV range {lo}..{hi} (H is 0..179 in OpenCV, S/V 0..255)")
    size2 = (RED_ZONE_SIZE_FT * FT_TO_M) ** 2
    need(0 < REDZONE_MIN_FULL_AREA_M2 < size2 < REDZONE_MAX_AREA_M2,
         f"need REDZONE_MIN_FULL_AREA_M2 < {size2:.2f} m2 (zone area) < REDZONE_MAX_AREA_M2")
    need(0 < REDZONE_MIN_PARTIAL_AREA_M2 <= REDZONE_PARTIAL_CONFIRM_AREA_M2 < REDZONE_MIN_FULL_AREA_M2,
         "need 0 < REDZONE_MIN_PARTIAL_AREA_M2 <= REDZONE_PARTIAL_CONFIRM_AREA_M2 < REDZONE_MIN_FULL_AREA_M2")
    need(0.0 <= REDZONE_PARTIAL_CONFIRM_CHORD_M <= 2.0 * math.sqrt(REDZONE_PARTIAL_CONFIRM_AREA_M2),
         "REDZONE_PARTIAL_CONFIRM_CHORD_M must be 0 .. 2*sqrt(REDZONE_PARTIAL_CONFIRM_AREA_M2) "
         "(a larger value could reject the corner of a real zone)")
    need(0.5 <= REDZONE_MIN_SOLIDITY <= 1.0, "REDZONE_MIN_SOLIDITY must be 0.5..1")
    need(1.0 <= REDZONE_MAX_ASPECT <= 3.0, "REDZONE_MAX_ASPECT must be 1..3")
    need(0.0 <= REDZONE_SIZE_TOL <= 0.5, "REDZONE_SIZE_TOL must be 0..0.5")
    need(isinstance(CONFIRM_FRAMES, int) and 1 <= CONFIRM_FRAMES <= 20, "CONFIRM_FRAMES must be 1..20")
    need(1.0 <= REDZONE_SAFETY_MARGIN_M <= 10.0, "REDZONE_SAFETY_MARGIN_M must be 1..10 m")
    need(0.0 < REDZONE_ABORT_DISTANCE_M < REDZONE_SAFETY_MARGIN_M,
         "REDZONE_ABORT_DISTANCE_M must be > 0 and < REDZONE_SAFETY_MARGIN_M")
    need(0.1 <= DETOUR_EXTRA_M <= 3.0 and 0.0 <= CLEAR_EXTRA_M <= 3.0, "DETOUR_EXTRA_M / CLEAR_EXTRA_M out of range")
    need(0.0 <= AVOID_CENTRE_BAND_M <= 3.0, "AVOID_CENTRE_BAND_M must be 0..3 m")
    for z in KNOWN_RED_ZONES:
        need(isinstance(z, dict) and "x" in z and "y" in z, f"KNOWN_RED_ZONES entry needs x and y: {z}")

    need(-90.0 <= GIMBAL_PITCH_DEG <= -45.0, "GIMBAL_PITCH_DEG must be -90..-45 (camera looking down)")
    need(GIMBAL_CONTROL in ("siyi", "mavlink", "none"), "GIMBAL_CONTROL must be 'siyi', 'mavlink' or 'none'")
    need(1.0 <= GIMBAL_TOL_DEG <= 10.0, "GIMBAL_TOL_DEG must be 1..10")
    need(1.0 <= GIMBAL_YAW_TOL_DEG <= 15.0, "GIMBAL_YAW_TOL_DEG must be 1..15")
    need(isinstance(GIMBAL_PORT, int) and 0 < GIMBAL_PORT < 65536, "GIMBAL_PORT must be a UDP port")
    need(VIDEO_BACKEND in ("auto", "pyav", "opencv"), "VIDEO_BACKEND must be 'auto', 'pyav' or 'opencv'")
    need(VIDEO_RTSP_TRANSPORT in ("udp", "tcp"), "VIDEO_RTSP_TRANSPORT must be 'udp' or 'tcp'")
    need(isinstance(VIDEO_READER_PROCESS, bool), "VIDEO_READER_PROCESS must be True or False")
    need(0.0 <= VIDEO_JITTER_S <= 0.5, "VIDEO_JITTER_S must be 0..0.5 s")
    need(isinstance(VIDEO_DROP_CORRUPT, bool), "VIDEO_DROP_CORRUPT must be True or False")
    need(160 <= PROCESS_WIDTH_PX <= 1920, "PROCESS_WIDTH_PX must be 160..1920")
    need(0.0 <= VIDEO_LATENCY_S <= 1.0, "VIDEO_LATENCY_S must be 0..1 s (the pose buffer holds 1 s)")
    need(0.5 <= CAMERA_LOST_S <= 10.0, "CAMERA_LOST_S must be 0.5..10")
    need(0.0 <= CAMERA_RECOVER_WAIT_S <= 30.0, "CAMERA_RECOVER_WAIT_S must be 0..30")
    need(0.5 <= CAMERA_USABLE_FRACTION <= 1.0, "CAMERA_USABLE_FRACTION must be 0.5..1")
    need(0.0 <= LANE_OVERLAP <= 0.5, "LANE_OVERLAP must be 0..0.5")
    need(0.1 <= QR_SIZE_M <= 3.0, "QR_SIZE_M must be 0.1..3")

    need(2.0 <= CONTROL_RATE_HZ <= 50.0, "CONTROL_RATE_HZ must be 2..50")
    need(0.2 <= WP_ACCEPT_RADIUS_M <= 2.0, "WP_ACCEPT_RADIUS_M must be 0.2..2")
    need(0.1 <= WP_ACCEPT_SPEED_MS <= 1.0, "WP_ACCEPT_SPEED_MS must be 0.1..1")
    need(WP_HOLD_S >= 0 and WP_TIMEOUT_FACTOR >= 1.0 and WP_TIMEOUT_EXTRA_S >= 0, "bad waypoint timing values")
    need(0.1 <= STOP_SPEED_MS <= 0.5, "STOP_SPEED_MS must be 0.1..0.5")
    need(END_ACTION == "RTL", "END_ACTION must be 'RTL'")

    need(HOLD_MODE in ("POSHOLD", "LOITER"), "HOLD_MODE must be 'POSHOLD' or 'LOITER'")
    need(MAX_DISTANCE_FROM_HOME_M > 0 and MAX_ALT_M > 0, "MAX_DISTANCE_FROM_HOME_M / MAX_ALT_M must be > 0")
    need(isinstance(MIN_SATELLITES, int) and 4 <= MIN_SATELLITES <= 30, "MIN_SATELLITES must be 4..30")
    need(0.5 <= MAX_HDOP <= 5.0, "MAX_HDOP must be 0.5..5")

    if errs:
        raise ConfigError("config.py has problems:\n  - " + "\n  - ".join(errs))


_validate()

# Derived values (metres) used by the other files
RED_ZONE_SIZE_M = RED_ZONE_SIZE_FT * FT_TO_M
RED_BORDER_M = RED_BORDER_FT * FT_TO_M
