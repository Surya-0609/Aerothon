"""
AEROTHON RED-ZONE AVOIDANCE (FLIGHT-STABILIZED ENGINE) - REVISED
================================================================
- Heading-projected forward distance (GPS noise-resistant, ignores lateral bypass drift)
- Safe Pilot Takeover: zero companion packets sent once POSHOLD is engaged,
  and pending messages are read BEFORE any failsafe LAND is sent
- Non-blocking telemetry ingestion during search/avoidance for smooth GUIDED velocity streaming
- Position watchdog + overall mission timeout (the drone can never fly forward forever)
- Camera-loss guard with controlled auto-land
- Dual-band HSV red-zone segmentation + lateral bypass (vy)
- Bypass side chosen by red-pixel MASS per image half (goes toward the side with less red)
- Smooth decelerated retry on the opposite side before failsafe land
- Web feed with the red mask overlaid (to tune HSV values)

BENCH TEST (props off, no arming, no flight):
    python red.py --bench
"""

import sys
import cv2
import math
import time
import threading
import numpy as np
from flask import Flask, Response
from pymavlink import mavutil
import config

BENCH = "--bench" in sys.argv

# ============================================================
# CONFIGURATION
# ============================================================

FLIGHT_CONNECTION = config.FLIGHT_CONNECTION
BAUD_RATE = getattr(config, "BAUD_RATE", 115200)
HEARTBEAT_TIMEOUT = config.HEARTBEAT_TIMEOUT

LAPTOP_IP = config.LAPTOP_IP
MISSION_PLANNER_PORT = config.MISSION_PLANNER_PORT

CAMERA_DEVICE = config.CAMERA_DEVICE
CAMERA_WIDTH = config.CAMERA_WIDTH
CAMERA_HEIGHT = config.CAMERA_HEIGHT
CAMERA_FPS = config.CAMERA_FPS
CAMERA_START_TIMEOUT = config.CAMERA_START_TIMEOUT
CAMERA_LOSS_TIMEOUT = getattr(config, "CAMERA_LOSS_TIMEOUT", 1.5)
CAMERA_MIRROR_X = getattr(config, "CAMERA_MIRROR_X", False)

ARM_TIMEOUT = config.ARM_TIMEOUT
TARGET_ALTITUDE = config.TARGET_ALTITUDE
ALTITUDE_TOLERANCE = config.ALTITUDE_TOLERANCE
TAKEOFF_TIMEOUT = config.TAKEOFF_TIMEOUT
CRUISE_FORWARD_SPEED = config.CRUISE_FORWARD_SPEED
FIRST_HOVER_TIME = config.FIRST_HOVER_TIME
LAND_TIMEOUT = config.LAND_TIMEOUT

MAX_SEARCH_DISTANCE = config.MAX_SEARCH_DISTANCE
MOVE_BRAKE_ALLOWANCE = getattr(config, "MOVE_BRAKE_ALLOWANCE", 0.2)
POSITION_LOSS_TIMEOUT = getattr(config, "POSITION_LOSS_TIMEOUT", 3.0)

HSV_LOWER_RED1 = np.array(config.HSV_LOWER_RED1)
HSV_UPPER_RED1 = np.array(config.HSV_UPPER_RED1)
HSV_LOWER_RED2 = np.array(config.HSV_LOWER_RED2)
HSV_UPPER_RED2 = np.array(config.HSV_UPPER_RED2)

RED_TRIGGER_AREA = config.RED_TRIGGER_AREA
RED_CLEAR_AREA = config.RED_CLEAR_AREA
RED_BYPASS_SPEED = config.RED_BYPASS_SPEED
RED_MAX_BYPASS_TIME = config.RED_MAX_BYPASS_TIME
RED_RETRY_OPPOSITE = getattr(config, "RED_RETRY_OPPOSITE", True)
RED_DEFAULT_SIDE = getattr(config, "RED_DEFAULT_SIDE", "RIGHT")

ENABLE_WEB_FEED = config.ENABLE_WEB_FEED
WEB_HOST = config.WEB_HOST
WEB_PORT = config.WEB_PORT
IDLE_SLEEP = config.IDLE_SLEEP

# ============================================================
# GLOBAL STATE & EXCEPTIONS
# ============================================================

running = True
latest_frame = None
last_frame_timestamp = 0.0
frame_lock = threading.Lock()
camera_ready = threading.Event()
camera_error = ""

camera_fps = 0.0
camera_frame_count = 0
hold_yaw = None

mission_phase = "INIT"
phase_lock = threading.Lock()

avoidance_direction = "NONE"
current_obstacle_area = 0
forward_distance_covered = 0.0

debug_mask = None
debug_lock = threading.Lock()

TAKEOVER_MODES = {"POSHOLD"}
pilot_watch = threading.Event()
pilot_took_over = False


class PilotTakeover(Exception):
    pass


class CameraFailure(Exception):
    pass


class AvoidanceFailure(Exception):
    pass


# ============================================================
# MAVLINK INTERFACE & MONITORING
# ============================================================

print("\n==============================================")
print("CONNECTING TO PIXHAWK" if not BENCH else "BENCH MODE - NO PIXHAWK CONNECTION, NO FLIGHT")
print("==============================================")

flight = None
if not BENCH:
    if "tcp:" in FLIGHT_CONNECTION or "udp:" in FLIGHT_CONNECTION:
        flight = mavutil.mavlink_connection(FLIGHT_CONNECTION, source_system=255, source_component=1)
    else:
        flight = mavutil.mavlink_connection(
            FLIGHT_CONNECTION, baud=BAUD_RATE, source_system=255, source_component=1
        )

    if flight.wait_heartbeat(timeout=HEARTBEAT_TIMEOUT) is None:
        print(f"ERROR: No heartbeat within {HEARTBEAT_TIMEOUT:.0f}s. Check the connection / port.")
        raise SystemExit(1)
    print(f"Pixhawk Connected (System ID: {flight.target_system})")

planner = mavutil.mavlink_connection(
    f"udpout:{LAPTOP_IP}:{MISSION_PLANNER_PORT}", source_system=1, source_component=1
)
planner_lock = threading.Lock()
_last_sent = {}
last_fc_mode = None
last_fc_armed = None

SEV_INFO = mavutil.mavlink.MAV_SEVERITY_INFO
SEV_WARNING = mavutil.mavlink.MAV_SEVERITY_WARNING
SEV_CRITICAL = mavutil.mavlink.MAV_SEVERITY_CRITICAL


def send_mission_planner_message(message, severity=SEV_INFO):
    print(f"[MISSION PLANNER] {message}")
    data = message.encode("utf-8")
    chunks = [data[i:i + 50] for i in range(0, len(data), 50)][:4] or [b""]
    with planner_lock:
        for chunk in chunks:
            try:
                planner.mav.statustext_send(severity, chunk)
            except Exception:
                pass
            time.sleep(0.01)


def send_throttled(key, message, interval=1.0, severity=SEV_INFO):
    now = time.time()
    if now - _last_sent.get(key, 0.0) >= interval:
        _last_sent[key] = now
        send_mission_planner_message(message, severity)


def set_phase(phase):
    global mission_phase
    with phase_lock:
        mission_phase = phase
    print(f"\n[PHASE] {phase}")
    send_mission_planner_message(f"PHASE: {phase}")


def is_vehicle_heartbeat(msg):
    return (
        msg.get_type() == "HEARTBEAT"
        and msg.get_srcSystem() == flight.target_system
        and msg.type != mavutil.mavlink.MAV_TYPE_GCS
        and msg.autopilot != mavutil.mavlink.MAV_AUTOPILOT_INVALID
    )


def _relay(msg):
    global last_fc_mode, last_fc_armed, pilot_took_over
    kind = msg.get_type()

    if kind == "STATUSTEXT":
        text = msg.text
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="ignore")
        text = text.rstrip("\x00").strip()
        if text:
            send_mission_planner_message(f"FC: {text}", msg.severity)

    elif kind == "HEARTBEAT":
        if not is_vehicle_heartbeat(msg):
            return
        mode = mavutil.mode_string_v10(msg)
        armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

        if mode != last_fc_mode:
            send_mission_planner_message(f"FC MODE: {mode}")
            last_fc_mode = mode
        if armed != last_fc_armed:
            send_mission_planner_message("FC STATE: ARMED" if armed else "FC STATE: DISARMED")
            last_fc_armed = armed

        if pilot_watch.is_set() and mode in TAKEOVER_MODES:
            pilot_took_over = True
            send_mission_planner_message(
                f"PILOT TOOK CONTROL ({mode}) - COMPANION HALTED", SEV_WARNING
            )
            raise PilotTakeover(mode)


def wait_for(types, timeout=1.0):
    end = time.time() + timeout
    wanted = list(set(list(types) + ["STATUSTEXT", "COMMAND_ACK", "HEARTBEAT"]))
    while True:
        rem = end - time.time()
        if rem <= 0:
            return None
        msg = flight.recv_match(type=wanted, blocking=True, timeout=rem)
        if msg is None:
            return None
        if msg.get_type() == "HEARTBEAT" and not is_vehicle_heartbeat(msg):
            continue
        _relay(msg)
        if msg.get_type() in types:
            return msg


def drain_messages():
    """
    Read everything pending WITHOUT blocking. Raises PilotTakeover if the
    pilot is already in a takeover mode. Call this before any command that
    would change the flight mode.
    """
    while True:
        msg = flight.recv_match(type=["HEARTBEAT", "STATUSTEXT"], blocking=False)
        if msg is None:
            return
        _relay(msg)


def request_message(msg_id, hz):
    flight.mav.command_long_send(
        flight.target_system, flight.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
        msg_id, int(1e6 / hz), 0, 0, 0, 0, 0
    )


if not BENCH:
    request_message(mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10)
    request_message(mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 10)
    request_message(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 10)

# ============================================================
# MOTION & NAVIGATION HELPERS
# ============================================================

VEL_YAW_MASK = 0b0000100111000111


def compute_along_track_distance(lat0, lon0, lat_now, lon_now, yaw_rad):
    """
    Projects current position onto the initial locked heading vector.
    Ignores lateral deviations during bypass, prevents GPS noise summing.
    """
    d_north = (lat_now - lat0) * 1e-7 * 111320.0
    d_east = (lon_now - lon0) * 1e-7 * 111320.0 * math.cos(math.radians(lat0 * 1e-7))
    forward_m = d_north * math.cos(yaw_rad) + d_east * math.sin(yaw_rad)
    return max(0.0, forward_m)


def capture_heading():
    global hold_yaw
    msg = wait_for(["ATTITUDE"], 3.0)
    if msg is None:
        return False
    hold_yaw = msg.yaw
    deg = (math.degrees(hold_yaw) + 360.0) % 360.0
    send_mission_planner_message(f"HEADING LOCKED: {deg:.0f} DEG")
    return True


def send_body_velocity(vx, vy=0.0, vz=0.0):
    """vx forward, vy right (m/s), relative to the LOCKED heading."""
    if pilot_took_over or hold_yaw is None:
        return
    c = math.cos(hold_yaw)
    s = math.sin(hold_yaw)
    v_north = vx * c - vy * s
    v_east = vx * s + vy * c

    flight.mav.set_position_target_local_ned_send(
        0, flight.target_system, flight.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED, VEL_YAW_MASK,
        0, 0, 0, v_north, v_east, vz, 0, 0, 0, hold_yaw, 0
    )


def stop_body_motion():
    if pilot_took_over:
        return
    for _ in range(4):
        send_body_velocity(0.0, 0.0, 0.0)
        wait_for(["VFR_HUD"], 0.05)


def change_mode(mode, timeout=5):
    send_mission_planner_message(f"REQUEST MODE -> {mode}")
    if hasattr(flight, "set_mode_apm"):
        flight.set_mode_apm(mode)
    else:
        flight.set_mode(mode)
    start = time.time()
    while time.time() - start < timeout:
        msg = wait_for(["HEARTBEAT"], 1)
        if msg and mavutil.mode_string_v10(msg) == mode:
            return True
    return False


def arm(timeout=ARM_TIMEOUT):
    send_mission_planner_message("ARM COMMAND SENT")
    flight.mav.command_long_send(
        flight.target_system, flight.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
    )
    start = time.time()
    while time.time() - start < timeout:
        msg = wait_for(["HEARTBEAT"], 1)
        if msg and (msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            return True
    return False


def disarm():
    """Sent after a failed arm so a delayed arm cannot happen after we exit."""
    send_mission_planner_message("DISARM COMMAND SENT")
    flight.mav.command_long_send(
        flight.target_system, flight.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 0, 0, 0, 0, 0, 0
    )


def takeoff(target_altitude, timeout=TAKEOFF_TIMEOUT):
    send_mission_planner_message(f"TAKEOFF TO {target_altitude:.1f} M")
    flight.mav.command_long_send(
        flight.target_system, flight.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, target_altitude
    )
    start = time.time()
    while time.time() - start < timeout:
        msg = wait_for(["GLOBAL_POSITION_INT"], 1)
        if msg:
            alt = msg.relative_alt / 1000.0
            send_throttled("climb", f"CLIMBING: {alt:.1f}/{target_altitude:.1f} M", 1.0)
            if alt >= target_altitude - ALTITUDE_TOLERANCE:
                return True
    return False


def land(timeout=LAND_TIMEOUT):
    if pilot_took_over:
        return True
    send_mission_planner_message("LANDING COMMENCED")
    change_mode("LAND", timeout=6)
    start = time.time()
    while time.time() - start < timeout:
        msg = wait_for(["HEARTBEAT"], 1)
        if msg and not (msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
            send_mission_planner_message("LANDING COMPLETE - MOTORS DISARMED")
            return True
    return False


def land_checked():
    """Normal-path landing: read pending messages first, so the pilot always wins."""
    drain_messages()           # raises PilotTakeover if the pilot is in POSHOLD
    return land()


def safe_land():
    """Failsafe landing, used inside except-blocks. Never raises PilotTakeover."""
    try:
        drain_messages()
        if pilot_took_over:
            return
        stop_body_motion()
        land()
    except PilotTakeover:
        pass


# ============================================================
# OPENCV VISION ENGINE
# ============================================================

def detect_red_zones(frame):
    """
    Returns (largest_blob_area, left_pixels, right_pixels, clean_mask).
    left/right_pixels = amount of red in the left / right half of the image
    (used to pick the bypass side).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOWER_RED1, HSV_UPPER_RED1) | cv2.inRange(hsv, HSV_LOWER_RED2, HSV_UPPER_RED2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > max_area:
            max_area = area

    w = clean_mask.shape[1]
    left_px = cv2.countNonZero(clean_mask[:, : w // 2])
    right_px = cv2.countNonZero(clean_mask[:, w // 2:])
    return max_area, left_px, right_px, clean_mask


def choose_bypass_direction(left_px, right_px):
    """Go toward the side with LESS red. Equal-ish -> RED_DEFAULT_SIDE."""
    if CAMERA_MIRROR_X:
        left_px, right_px = right_px, left_px
    if left_px < right_px * 0.85:
        return "LEFT"
    if right_px < left_px * 0.85:
        return "RIGHT"
    return RED_DEFAULT_SIDE


def camera_thread():
    global latest_frame, last_frame_timestamp, running, camera_fps, camera_frame_count, camera_error
    cap = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)
    if not cap.isOpened():
        camera_error = f"cannot open {CAMERA_DEVICE}"
        print(f"ERROR: {camera_error}")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    t0 = time.time()
    while running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        now = time.time()
        with frame_lock:
            latest_frame = frame
            last_frame_timestamp = now
        if not camera_ready.is_set():
            camera_ready.set()
        camera_frame_count += 1
        if now - t0 >= 1.0:
            camera_fps = camera_frame_count / (now - t0)
            camera_frame_count = 0
            t0 = now
    cap.release()


# ============================================================
# WEB FEED (camera + red mask overlay)
# ============================================================

app = Flask(__name__)


def build_annotated_frame():
    with frame_lock:
        if latest_frame is None:
            return None
        frame = latest_frame.copy()

    with debug_lock:
        mask = None if debug_mask is None else debug_mask.copy()

    if mask is not None and mask.shape[:2] == frame.shape[:2]:
        overlay = frame.copy()
        overlay[mask > 0] = (0, 255, 255)          # yellow = pixels counted as red
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)   # left/right split

    with phase_lock:
        phase = mission_phase

    lines = [
        f"PHASE: {phase}",
        f"RED AREA: {int(current_obstacle_area)} (trigger {RED_TRIGGER_AREA}, clear {RED_CLEAR_AREA})",
        f"BYPASS: {avoidance_direction}   DIST: {forward_distance_covered:.1f}/{MAX_SEARCH_DISTANCE:.1f} m",
        f"FPS: {camera_fps:.1f}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return frame


def generate_frames():
    while running:
        frame = build_annotated_frame()
        if frame is None:
            time.sleep(0.02)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        time.sleep(0.05)


@app.route("/")
def index():
    return (
        "<html><body style='margin:0;background:#000;'>"
        "<img src='/video' style='width:100%;display:block;'>"
        "</body></html>"
    )


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ============================================================
# SEARCH & AVOIDANCE CORE
# ============================================================

def run_avoidance_mission():
    global current_obstacle_area, avoidance_direction, forward_distance_covered, debug_mask
    set_phase("SEARCH & CRUISE")

    start_msg = wait_for(["GLOBAL_POSITION_INT"], 3.0)
    if start_msg is None:
        send_mission_planner_message("ERROR: NO GPS LOCK - ABORTING", SEV_CRITICAL)
        return False

    lat0, lon0 = start_msg.lat, start_msg.lon
    send_mission_planner_message(f"START GPS LOCKED - VECTOR DIST: {MAX_SEARCH_DISTANCE:.1f} M")

    # ---- watchdog budget -------------------------------------------------
    mission_start = time.time()
    last_pos_time = time.time()
    mission_timeout = (
        (MAX_SEARCH_DISTANCE / max(CRUISE_FORWARD_SPEED, 0.1)) * 3.0
        + 30.0
        + 3.0 * RED_MAX_BYPASS_TIME
    )

    bypassing = False
    bypass_start_time = 0.0
    bypass_limit = RED_MAX_BYPASS_TIME
    retried = False

    while True:
        now = time.time()

        # Non-blocking telemetry ingestion (avoids loop pauses)
        while True:
            msg = flight.recv_match(
                type=["GLOBAL_POSITION_INT", "VFR_HUD", "HEARTBEAT", "STATUSTEXT"],
                blocking=False
            )
            if msg is None:
                break
            _relay(msg)
            if msg.get_type() == "GLOBAL_POSITION_INT":
                last_pos_time = now
                forward_distance_covered = compute_along_track_distance(
                    lat0, lon0, msg.lat, msg.lon, hold_yaw
                )
                send_throttled(
                    "dist_rep",
                    f"CORRIDOR DIST: {forward_distance_covered:.1f}/{MAX_SEARCH_DISTANCE:.1f} M",
                    2.0,
                )

        # Camera loss watchdog
        if (now - last_frame_timestamp) > CAMERA_LOSS_TIMEOUT:
            raise CameraFailure(f"No camera frames for > {CAMERA_LOSS_TIMEOUT:.1f}s")

        # Position watchdog: without position data the distance is frozen
        if (now - last_pos_time) > POSITION_LOSS_TIMEOUT:
            raise AvoidanceFailure(f"Position data lost for > {POSITION_LOSS_TIMEOUT:.1f}s")

        # Overall mission timeout
        if (now - mission_start) > mission_timeout:
            raise AvoidanceFailure(f"Mission timeout ({mission_timeout:.0f}s)")

        # Reached end of corridor
        if forward_distance_covered >= (MAX_SEARCH_DISTANCE - MOVE_BRAKE_ALLOWANCE):
            send_mission_planner_message(
                f"TARGET DISTANCE REACHED ({forward_distance_covered:.1f} M) - BRAKING"
            )
            stop_body_motion()
            return True

        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(IDLE_SLEEP)
            continue

        area, left_px, right_px, mask = detect_red_zones(frame)
        current_obstacle_area = area
        with debug_lock:
            debug_mask = mask

        # 1. Obstacle encounter
        if area >= RED_TRIGGER_AREA and not bypassing:
            set_phase("RED ZONE DETECTED - BRAKING")
            send_mission_planner_message(
                f"OBSTACLE: {int(area)}px  L={left_px} R={right_px}", SEV_WARNING
            )
            stop_body_motion()

            avoidance_direction = choose_bypass_direction(left_px, right_px)
            bypassing = True
            retried = False
            bypass_start_time = time.time()
            bypass_limit = RED_MAX_BYPASS_TIME
            set_phase(f"BYPASSING ({avoidance_direction})")
            continue

        # 2. Executing lateral bypass
        if bypassing:
            vy = RED_BYPASS_SPEED if avoidance_direction == "RIGHT" else -RED_BYPASS_SPEED
            send_body_velocity(0.0, vy)
            send_throttled(
                "bypass_stat", f"BYPASSING {avoidance_direction} vy={vy:+.2f} m/s", 1.0
            )

            elapsed = time.time() - bypass_start_time
            if area <= RED_CLEAR_AREA:
                stop_body_motion()
                bypassing = False
                avoidance_direction = "NONE"
                set_phase("SEARCH & CRUISE")
                send_mission_planner_message("RED ZONE CLEARED - RESUMING CRUISE")
            elif elapsed > bypass_limit:
                if RED_RETRY_OPPOSITE and not retried:
                    retried = True
                    avoidance_direction = "LEFT" if avoidance_direction == "RIGHT" else "RIGHT"
                    stop_body_motion()
                    time.sleep(0.8)  # Let drone arrest momentum and level out before reversing thrust
                    bypass_start_time = time.time()
                    bypass_limit = 2.0 * RED_MAX_BYPASS_TIME   # must travel back first
                    set_phase(f"RETRY BYPASS ({avoidance_direction})")
                    send_mission_planner_message(
                        "FIRST SIDE NOT CLEAR - TRYING OPPOSITE", SEV_WARNING
                    )
                else:
                    raise AvoidanceFailure(
                        f"Obstacle not cleared within {RED_MAX_BYPASS_TIME:.1f}s (both sides tried)"
                        if retried else
                        f"Obstacle not cleared within {RED_MAX_BYPASS_TIME:.1f}s"
                    )
            time.sleep(IDLE_SLEEP)
            continue

        # 3. Nominal cruise
        send_body_velocity(CRUISE_FORWARD_SPEED, 0.0)
        time.sleep(IDLE_SLEEP)


# ============================================================
# BENCH MODE (no arming, no flight)
# ============================================================

def run_bench():
    global current_obstacle_area, avoidance_direction, debug_mask
    print("\nBENCH MODE: hold red paper in front of the camera.")
    print("Open the web feed to see the mask. Ctrl+C to stop.\n")
    if not camera_ready.wait(CAMERA_START_TIMEOUT):
        print(f"Camera did not start: {camera_error or 'no frames'}")
        return
    while running:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.1)
            continue
        area, left_px, right_px, mask = detect_red_zones(frame)
        current_obstacle_area = area
        with debug_lock:
            debug_mask = mask

        if area >= RED_TRIGGER_AREA:
            side = choose_bypass_direction(left_px, right_px)
            avoidance_direction = side
            verdict = f"OBSTACLE -> WOULD BYPASS {side}"
        else:
            avoidance_direction = "NONE"
            verdict = "clear"
        print(f"area={int(area):6d}  left_px={left_px:6d}  right_px={right_px:6d}  {verdict}      ", end="\r")
        time.sleep(0.2)


# ============================================================
# MAIN ORCHESTRATION
# ============================================================

def main():
    global running
    threading.Thread(target=camera_thread, daemon=True).start()

    if ENABLE_WEB_FEED:
        threading.Thread(
            target=lambda: app.run(host=WEB_HOST, port=WEB_PORT, threaded=True, use_reloader=False),
            daemon=True,
        ).start()
        print(f"Web feed: http://<pi-ip>:{WEB_PORT}")

    if BENCH:
        try:
            run_bench()
        except KeyboardInterrupt:
            print("\nBench stopped.")
        finally:
            running = False
        return

    motors_may_be_on = False

    try:
        set_phase("CAMERA CHECK")
        cam_deadline = time.time() + CAMERA_START_TIMEOUT
        while not camera_ready.is_set() and not camera_error and time.time() < cam_deadline:
            time.sleep(0.1)
        if not camera_ready.is_set():
            send_mission_planner_message(
                f"CAMERA DEAD - ABORT BEFORE ARM ({camera_error or 'no frames'})", SEV_CRITICAL
            )
            return

        set_phase("ENTERING GUIDED")
        if not change_mode("GUIDED"):
            send_mission_planner_message("GUIDED NOT CONFIRMED - ABORT", SEV_WARNING)
            return

        pilot_watch.set()

        set_phase("ARMING")
        motors_may_be_on = True
        if not arm():
            send_mission_planner_message("ARM FAILED - ABORT", SEV_WARNING)
            disarm()
            motors_may_be_on = False
            return

        set_phase("TAKEOFF")
        if not takeoff(TARGET_ALTITUDE):
            send_mission_planner_message("TAKEOFF NOT CONFIRMED - LANDING", SEV_WARNING)
            land_checked()
            return

        set_phase(f"HOVER ({FIRST_HOVER_TIME:.0f}s)")
        hover_end = time.time() + FIRST_HOVER_TIME
        while time.time() < hover_end:
            wait_for(["HEARTBEAT"], max(0.05, min(0.5, hover_end - time.time())))

        if not capture_heading():
            send_mission_planner_message("YAW CAPTURE FAILED - LANDING", SEV_WARNING)
            land_checked()
            return

        mission_success = run_avoidance_mission()

        set_phase("TERMINAL DESCENT")
        land_checked()

        if mission_success:
            send_mission_planner_message(f"MISSION SUCCESS: {MAX_SEARCH_DISTANCE:.1f}M COMPLETED")
        else:
            send_mission_planner_message("MISSION TERMINATED EARLY")

    except PilotTakeover as exc:
        print(f"\nPILOT TAKEOVER: {exc}")
        send_mission_planner_message(
            f"PILOT TAKEOVER CONFIRMED ({exc}) - PI MUTED", SEV_WARNING
        )
        # Pi goes completely dormant: NO stop_body_motion(), NO land(), NO mode changes

    except (CameraFailure, AvoidanceFailure) as exc:
        print(f"\nCRITICAL EVENT: {exc}")
        send_mission_planner_message(f"FAILSAFE TRIGGERED: {exc}", SEV_CRITICAL)
        if motors_may_be_on:
            safe_land()

    except KeyboardInterrupt:
        print("\nKeyboard Interrupt.")
        if motors_may_be_on:
            safe_land()

    except Exception as exc:
        print(f"\nUNHANDLED EXCEPTION: {exc}")
        send_mission_planner_message(f"UNHANDLED ERROR: {exc}", SEV_CRITICAL)
        if motors_may_be_on:
            safe_land()

    finally:
        running = False
        cv2.destroyAllWindows()
        print("System safely stopped.")


if __name__ == "__main__":
    main()