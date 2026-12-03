"""
config.py -- EVERYTHING you are expected to change lives here.
Team VaanYukthi, SAE AeroTHON 2026 -- delivery-area zigzag with red-zone
avoidance and RTL.
 
After editing, run   python path_planner.py   and look at output/plan.png
before flying anything.
"""
 
# ---------------------------------------------------------------------------
# MAVLink connection (laptop -> autopilot / SITL)
# ---------------------------------------------------------------------------
CONNECTION_STRING = "tcp:127.0.0.1:5763"
BAUD_RATE = 57600                      # only used for serial ports, e.g. "COM5"
 
# ---------------------------------------------------------------------------
# Home (take-off / landing zone) -- Mission Planner "Home Location"
# ---------------------------------------------------------------------------
HOME_LAT = 11.07917486
HOME_LON = 76.98810920
# The flight script refuses to start if the drone is farther than this from
# HOME (catches a wrong fence or a simulator started somewhere else).
HOME_MAX_DISTANCE_M = 30.0
 
# ---------------------------------------------------------------------------
# Delivery-area GEOFENCE
#
# FENCE_INPUT = "LOCAL": type the field in METRES in your drawing's frame:
#     x = metres NORTH,  y = metres WEST,  origin (0, 0) = one field corner.
#     HOME_LOCAL_M says where HOME is in that same frame.
# FENCE_INPUT = "LATLON": type the organiser corners as (lat, lon) in FENCE.
#
# Corners in order around the area (do not cross), >= 3, convex shape.
# ---------------------------------------------------------------------------
FENCE_INPUT = "LOCAL"
 
# 40 m along North (x) by 30 m along West (y), like the competition drawing
FENCE_LOCAL_M = [
    (0.0, 0.0),
    (40.0, 0.0),
    (40.0, 30.0),
    (0.0, 30.0),
]
# HOME is 15 m South of the field (x = -15) and in the middle of its width
# (y = 15) -- the take-off zone + 10 m corridor side of the drawing.
HOME_LOCAL_M = (-15.0, 15.0)
 
# Used only when FENCE_INPUT = "LATLON" (event day: organiser geofence)
FENCE = [
    (11.0, 76.0),   # replace with real corners
    (11.0, 76.0),
    (11.0, 76.0),
]
 
# Stay at least this far inside the fence (GPS error + wind + overshoot).
FENCE_BUFFER_M = 3.0
 
# ---------------------------------------------------------------------------
# Red zones (restricted areas) -- KNOWN positions for this test.
# Centre as x/y (field frame, LOCAL mode) or as lat/lon.
# Square red area of size_ft with a white border of border_ft on every side.
# The drone avoids the whole square INCLUDING the border, plus the safety
# margin below. rotation_deg turns the square (0 = sides North/East).
# Add more dict(...) lines for more zones; use [] for none.
# (If the zone is actually in metres: size_ft = metres / 0.3048.)
# ---------------------------------------------------------------------------
RED_ZONES = [
    # centre at x = 28 m North, y = 15 m West in the field frame (LOCAL mode)
    dict(name="RZ1", x=28.0, y=15.0, size_ft=5.0, border_ft=0.5, rotation_deg=0.0),
    # or by GPS:  dict(name="RZ2", lat=11.0792, lon=76.9880, size_ft=5.0, border_ft=0.5),
]
 
# Red-zone threshold: closest the drone's path may come to the zone's outer
# edge (red + border), in metres. Covers GPS error + position-hold error.
REDZONE_SAFETY_MARGIN_M = 3.0
# Detour waypoints are placed this much further out (so the copter does not
# graze the safety margin while turning around the zone).
REDZONE_DETOUR_EXTRA_M = 0.5
# In flight: if the drone is ever closer than this to the zone's outer edge,
# the script switches to LOITER and stops (last-resort check).
REDZONE_ABORT_DISTANCE_M = 1.0
 
# ---------------------------------------------------------------------------
# Flight
# ---------------------------------------------------------------------------
TAKEOFF_ALT_M = 10.0            # take-off height above home
SEARCH_ALT_M = 10.0             # zigzag height above home (report: ~10 m)
SEARCH_SPEED_MS = 2.0           # along the lanes
TRANSIT_SPEED_MS = 3.0          # home -> area, detours, area -> exit
 
WP_ACCEPT_RADIUS_M = 0.5        # waypoint reached when closer than this ...
WP_ACCEPT_SPEED_MS = 0.3        # ... and slower than this (copter has stopped)
WP_HOLD_S = 1.0                 # hold at each waypoint
WP_TIMEOUT_FACTOR = 2.5         # timeout = leg time * factor + 20 s, then abort
 
# After the zigzag: fly a red-zone-safe route back to the edge of the area
# nearest HOME first, then RTL (ArduPilot RTL flies a straight line home).
RETURN_VIA_SAFE_EXIT = True
END_ACTION = "RTL"              # "RTL", "LAND" or "HOVER"
 
# ---------------------------------------------------------------------------
# Camera / coverage (sets the lane spacing)
# ---------------------------------------------------------------------------
QR_SIZE_M = 1.0                 # target QR side length
CAMERA_HFOV_DEG = 81.0          # SIYI A8 mini horizontal FOV
CAMERA_VFOV_DEG = 51.0          # assumes 16:9 stream -- calibrate
CAMERA_USABLE_FRACTION = 0.85   # trust only the central part of the image
LANE_OVERLAP = 0.25             # sidelap between neighbouring lanes (0..0.5)
EDGE_MARGIN_M = 1.0             # camera must see this far past the fence
 
# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
OUTPUT_DIR = "output"           # plan.png, mission files, flight log
 