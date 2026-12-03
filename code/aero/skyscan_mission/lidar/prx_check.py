#!/usr/bin/env python3
"""
prx_check.py - D500 / LD06 proximity setup + latency check for ArduPilot.
Team VaanYukthi, SAE AeroTHON 2026.

PROPS OFF. The script refuses to change parameters while the drone is armed.

What it does
  1. Connects to the flight controller (through Mission Planner's MAVLink mirror by default).
  2. Reads PRX_FILT and, if you pass --filt, sets it.
  3. Asks the autopilot to send DISTANCE_SENSOR faster (--rate Hz, until next reboot).
  4. Prints the 8 LiDAR sectors once a second with their update rate.
  5. Latency test: press ENTER at the moment you put a box in front of the drone.
     The script prints how long it took until the FRONT sector dropped below --trigger.

Setup (Windows, Mission Planner already connected on COM19)
  pip install pymavlink
  Mission Planner: Ctrl+F -> "Mavlink" -> UDP Client, host 127.0.0.1, port 14551, tick "Write"
  python prx_check.py --filt 0

Or close Mission Planner and connect directly:
  python prx_check.py --conn COM19 --baud 115200 --filt 0
"""
import argparse
import sys
import threading
import time

from pymavlink import mavutil

SECTORS = ["F", "FR", "R", "BR", "B", "BL", "L", "FL"]   # orientation 0..7 = 0,45..315 deg
MSG_ID_DISTANCE_SENSOR = 132


def pid_str(msg):
    pid = msg.param_id
    if isinstance(pid, bytes):
        pid = pid.decode(errors="ignore")
    return pid.strip("\x00")


def read_param(m, name, timeout=3.0):
    for _ in range(3):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t_end = time.time() + timeout
        while time.time() < t_end:
            msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and pid_str(msg) == name:
                return msg.param_value
    return None


def set_param(m, name, value, ptype=mavutil.mavlink.MAV_PARAM_TYPE_REAL32, timeout=3.0):
    for _ in range(3):
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), float(value), ptype)
        t_end = time.time() + timeout
        while time.time() < t_end:
            msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and pid_str(msg) == name:
                ok = abs(msg.param_value - value) < 1e-3
                print(f"  {name} = {msg.param_value:g}  {'[OK ]' if ok else '[FAIL]'}")
                return ok
    print(f"  {name}: no reply from autopilot  [FAIL]")
    return False


def wait_vehicle_heartbeat(m, timeout=15.0):
    """Wait for a heartbeat from the drone (not from Mission Planner's own GCS heartbeat)."""
    t_end = time.time() + timeout
    while time.time() < t_end:
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb and hb.type != mavutil.mavlink.MAV_TYPE_GCS:
            m.target_system = hb.get_srcSystem()
            m.target_component = hb.get_srcComponent()
            return hb
    return None


def main():
    ap = argparse.ArgumentParser(description="D500 proximity setup + latency check (props OFF)")
    ap.add_argument("--conn", default="udpin:0.0.0.0:14551",
                    help="MAVLink connection (default: Mission Planner mirror on UDP 14551)")
    ap.add_argument("--baud", type=int, default=115200, help="baud for a direct COM connection")
    ap.add_argument("--filt", type=float, default=None,
                    help="set PRX_FILT in Hz (0 = filter off for testing, 1 = suggested for flight)")
    ap.add_argument("--rate", type=float, default=20.0,
                    help="requested DISTANCE_SENSOR rate in Hz (default 20)")
    ap.add_argument("--trigger", type=float, default=1.5,
                    help="front distance in metres that counts as 'obstacle seen' (default 1.5)")
    args = ap.parse_args()

    print(f"Connecting to {args.conn} ...")
    m = mavutil.mavlink_connection(args.conn, baud=args.baud, source_system=254)
    hb = wait_vehicle_heartbeat(m)
    if hb is None:
        print("No heartbeat from the drone. Check the Mission Planner mirror (Write ticked) or the COM port.")
        sys.exit(1)
    armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
    print(f"Connected: system {m.target_system}, component {m.target_component}, "
          f"{'ARMED' if armed else 'disarmed'}")

    # ---- parameters -------------------------------------------------------
    cur = read_param(m, "PRX_FILT")
    print(f"PRX_FILT currently: {cur if cur is not None else 'unknown'} Hz")
    if args.filt is not None:
        if armed:
            print("Drone is ARMED - not changing parameters. Disarm first.")
        else:
            set_param(m, "PRX_FILT", args.filt)
    for name in ("PRX1_TYPE", "AVOID_ENABLE", "AVOID_BEHAVE", "AVOID_MARGIN"):
        v = read_param(m, name)
        print(f"  {name:13s} = {v if v is not None else '?'}")

    # ---- faster DISTANCE_SENSOR stream (lasts until reboot) ----------------
    interval_us = int(1e6 / max(args.rate, 0.5))
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                            MSG_ID_DISTANCE_SENSOR, interval_us, 0, 0, 0, 0, 0)
    print(f"Requested DISTANCE_SENSOR at {args.rate:g} Hz.\n")

    # ---- latency test: ENTER marks the moment the box is placed -------------
    mark = {"t": None, "done": True}

    def enter_listener():
        while True:
            try:
                input()
            except EOFError:
                return
            mark["t"] = time.time()
            mark["done"] = False
            print(">>> marked: put the box in front NOW")

    threading.Thread(target=enter_listener, daemon=True).start()
    print("LATENCY TEST: clear the front, then press ENTER at the same moment you put a box")
    print(f"about 1 m in front of the LiDAR. Front sector must drop below {args.trigger} m.  Ctrl+C to stop.\n")

    dist = [None] * 8
    counts = [0] * 8
    front_was_clear = True
    t_print = time.time()

    try:
        while True:
            msg = m.recv_match(type="DISTANCE_SENSOR", blocking=True, timeout=1)
            now = time.time()
            if msg is not None and 0 <= msg.orientation <= 7:
                o = msg.orientation
                d = msg.current_distance / 100.0
                dist[o] = d
                counts[o] += 1

                if o == 0:
                    if d < args.trigger and front_was_clear:
                        stamp = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"
                        line = f"FRONT obstacle seen at {stamp}  ({d:.2f} m)"
                        if mark["t"] is not None and not mark["done"]:
                            line += f"  -> delay after ENTER: {now - mark['t']:.2f} s"
                            mark["done"] = True
                        print(line)
                    front_was_clear = d >= args.trigger

            if now - t_print >= 1.0:
                dt = now - t_print
                rate_front = counts[0] / dt
                cells = "  ".join(
                    f"{SECTORS[i]}:{'--' if dist[i] is None else f'{dist[i]:4.1f}'}" for i in range(8))
                print(f"[{rate_front:4.1f} Hz/sector]  {cells}")
                counts = [0] * 8
                t_print = now
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
