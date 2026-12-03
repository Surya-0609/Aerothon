# ============================================================
# config.py   (must be named exactly "config.py", next to red.py)
# Configuration for Standalone Red-Zone Avoidance
# ============================================================

# Autopilot Link
# NOTE: if MAVProxy / Mission Planner already uses this serial port,
# the connection will fail. Only one program can hold it.
FLIGHT_CONNECTION = "/dev/ttyACM0"   # Use "/dev/serial0" if wired via GPIO TELEM2
BAUD_RATE = 115200
HEARTBEAT_TIMEOUT = 10.0

# Mission Planner GCS Forwarding
# CHECK THIS before every field day: it must be your laptop's CURRENT IP.
LAPTOP_IP = "192.168.144.50"
MISSION_PLANNER_PORT = 14550

# Camera Device & Watchdog
CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_START_TIMEOUT = 10.0
CAMERA_LOSS_TIMEOUT = 1.5            # Failsafe land if no camera frame for > 1.5 s

# Set True if the bench test shows the bypass direction is reversed
# (image-left is NOT drone-left because of how the camera is mounted).
CAMERA_MIRROR_X = False

# Flight Altitudes & Progress Limits
ARM_TIMEOUT = 20.0
TARGET_ALTITUDE = 2.0                # Altitude for downward detection (m)
ALTITUDE_TOLERANCE = 0.3
TAKEOFF_TIMEOUT = 25.0
CRUISE_FORWARD_SPEED = 0.3           # Slower = more braking room (was 0.5)
FIRST_HOVER_TIME = 3.0
LAND_TIMEOUT = 30.0

MAX_SEARCH_DISTANCE = 10.0           # Stop & land after this along-track distance (m)
MOVE_BRAKE_ALLOWANCE = 0.2           # Deceleration allowance (m)

# Watchdog: land if no GPS position message for this long (s)
POSITION_LOSS_TIMEOUT = 1.5

# Red Zone HSV Detection (Dual-band wrap-around)
HSV_LOWER_RED1 = [0, 120, 70]
HSV_UPPER_RED1 = [10, 255, 255]
HSV_LOWER_RED2 = [170, 120, 70]
HSV_UPPER_RED2 = [180, 255, 255]

# Detection Area Thresholds (pixels, largest red blob)
RED_TRIGGER_AREA = 3500              # Obstacle declared
RED_CLEAR_AREA = 600                 # Obstacle cleared

# Avoidance Kinematics
RED_BYPASS_SPEED = 0.5               # Sideways shift velocity (m/s)
# Must be >= (half the red-zone width + 1.0 m) / RED_BYPASS_SPEED.
# 10 s at 0.5 m/s = 5 m of sideways travel. SET THIS FROM YOUR REAL ZONE SIZE.
RED_MAX_BYPASS_TIME = 10.0
# If the first direction does not clear, try the opposite side once
# (with twice the time, since it must travel back first) before landing.
RED_RETRY_OPPOSITE = True
# Used when both sides have about the same amount of red.
RED_DEFAULT_SIDE = "RIGHT"

# Web Monitoring Dashboard (shows the camera with the red mask overlay)
ENABLE_WEB_FEED = True
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000
IDLE_SLEEP = 0.005
