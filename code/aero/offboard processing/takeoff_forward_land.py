"""
takeoff_forward_land.py  --  ArduCopter GUIDED takeoff -> fly FORWARD (relative to the nose) -> LAND
over the SIYI HM30 Ethernet link (runs alongside Mission Planner, which stays connected)

Must be in the SAME folder as set_mode.py, drone_control.py and takeoff_hover_land.py (it reuses their functions).

    python takeoff_forward_land.py                      # values from drone_config.json
    python takeoff_forward_land.py --alt 2 --forward 3 --speed 0.5     # override them
    python takeoff_forward_land.py --conn udpin:0.0.0.0:14552    # via a Mission Planner forward

Parameters come from drone_config.json: the "drone" section (link, GPS gate, timeouts) and the
"takeoff_forward_land" section (alt, forward, speed, pause, move_tol, move_timeout_s). Command-line flags win.
The limits (alt / forward <= 5 m, speed <= 1 m/s) are not configurable.

Safety (same as takeoff_hover_land.py):
  * pilot changes mode (e.g. POSHOLD) -> script stops, sends nothing more.
  * radio failsafe -> script stops, the Pixhawk failsafe takes over.
  * Ctrl+C or any error -> LAND, but only while armed and still in GUIDED.
  * refuses to start if the drone is already armed (someone is flying it).
"""
import sys
import json
import math
import time
import argparse

from pymavlink import mavutil

from set_mode import connect
from drone_control import DEFAULT_DRONE_CONFIG, DroneConfig, load_section
from takeoff_hover_land import (setup, wait, check_not_flying, wait_gps, change_mode, arm, takeoff, land,
                                check_pilot, pump, run)

MAV = mavutil.mavlink

HARD_MAX_ALT = 5.0           # m
HARD_MAX_FORWARD = 5.0       # m
HARD_MAX_SPEED = 1.0         # m/s
DEFAULTS = {"alt": 2.0, "forward": 2.0, "speed": 0.5, "pause": 3.0,     # used when drone_config.json has
            "move_tol": 0.15, "move_timeout_s": 25.0}                   # no "takeoff_forward_land" section
CLI_KEYS = ("alt", "forward", "speed", "pause")

# position-only mask: ignore velocity, acceleration, yaw, yaw rate
POS_ONLY_MASK = 0b0000110111111000   # = 3576


def set_ground_speed(m, speed):
    """Limit horizontal speed in GUIDED so the move is slow and controllable."""
    m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_DO_CHANGE_SPEED, 0,
                            1, speed, -1, 0, 0, 0, 0)    # 1 = ground speed, -1 = no throttle change
    print(f"Horizontal speed limit requested: {speed} m/s")


def move_forward(m, dist, tol=DEFAULTS["move_tol"], timeout=DEFAULTS["move_timeout_s"]):
    """Send ONE body-frame offset (x = forward) and wait until it is reached."""
    print(f"Moving forward {dist} m ...")
    pump(m)
    x0, y0 = m.lx, m.ly
    m.mav.set_position_target_local_ned_send(
        0, m.fc_sys, m.fc_comp,
        MAV.MAV_FRAME_BODY_OFFSET_NED,
        POS_ONLY_MASK,
        dist, 0, 0,        # x forward, y right, z down (offsets, metres)
        0, 0, 0,           # velocity (ignored)
        0, 0, 0,           # acceleration (ignored)
        0, 0)              # yaw, yaw rate (ignored)
    moved = 0.0
    t0 = time.time()
    while time.time() - t0 < timeout:
        check_pilot(m)
        if not m.armed:
            raise RuntimeError("disarmed during forward move")
        moved = math.hypot(m.lx - x0, m.ly - y0)
        print(f"    moved {moved:.2f} m   alt {m.rel_alt:.2f} m", end="\r")
        if moved >= dist - tol:
            print(f"\nForward move done ({moved:.2f} m)")
            return
        time.sleep(0.1)
    raise RuntimeError(f"forward move timeout - moved only {moved:.2f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_DRONE_CONFIG, help="JSON config (default drone_config.json)")
    ap.add_argument("--conn", help="MAVLink connection (default: drone.conn in the config)")
    ap.add_argument("--alt", type=float, help="takeoff altitude (m)")
    ap.add_argument("--forward", type=float, help="forward distance (m)")
    ap.add_argument("--speed", type=float, help="horizontal speed (m/s)")
    ap.add_argument("--pause", type=float, help="seconds to hold still after takeoff and after the move")
    args = ap.parse_args()

    try:
        cfg = DroneConfig.load(args.config)
        p = load_section("takeoff_forward_land", DEFAULTS, args.config)
    except (ValueError, json.JSONDecodeError) as e:
        sys.exit(f"{args.config}: {e}")
    for k in CLI_KEYS:
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    if not 0 < p["alt"] <= HARD_MAX_ALT:
        sys.exit(f"Refusing altitude {p['alt']} m (allowed 0..{HARD_MAX_ALT} m in this test script).")
    if not 0 < p["forward"] <= HARD_MAX_FORWARD:
        sys.exit(f"Refusing forward {p['forward']} m (allowed 0..{HARD_MAX_FORWARD} m in this test script).")
    if not 0 < p["speed"] <= HARD_MAX_SPEED:
        sys.exit(f"Refusing speed {p['speed']} m/s (allowed 0..{HARD_MAX_SPEED} m/s in this test script).")
    if p["pause"] < 0 or p["move_tol"] <= 0 or p["move_timeout_s"] <= 0:
        sys.exit("Refusing: pause must be >= 0, move_tol and move_timeout_s > 0.")
    print(f"alt {p['alt']} m, forward {p['forward']} m at {p['speed']} m/s, pause {p['pause']} s, "
          f"GPS >= {cfg.gps_min_sats} sats")

    try:
        m = connect(args.conn or cfg.conn, timeout=cfg.heartbeat_wait_s)
    except RuntimeError as e:
        sys.exit(str(e))
    setup(m, cfg)

    def mission(m):
        wait(m, 2)                 # let messages arrive; aborts if radio failsafe is active
        check_not_flying(m)
        if not m.have_local:
            raise RuntimeError("no LOCAL_POSITION_NED received - cannot measure the move")
        wait_gps(m)
        change_mode(m, "GUIDED")
        set_ground_speed(m, p["speed"])
        arm(m)
        takeoff(m, p["alt"])       # must follow arm quickly (auto-disarm if idle)
        wait(m, p["pause"])
        move_forward(m, p["forward"], p["move_tol"], p["move_timeout_s"])
        wait(m, p["pause"])
        land(m)

    run(m, mission)


if __name__ == "__main__":
    main()
