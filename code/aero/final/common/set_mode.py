"""
set_mode.py  --  change the ArduPilot flight mode over the SIYI HM30 Ethernet link
(runs alongside Mission Planner, which stays connected)

    python set_mode.py                      # just print the current mode
    python set_mode.py LOITER
    python set_mode.py GUIDED --conn udpin:0.0.0.0:14552    # via a Mission Planner forward

From another script:
    from set_mode import connect, set_mode
    m = connect()
    set_mode(m, "LOITER")
"""
import sys
import time
import argparse

from pymavlink import mavutil

# HM30 ground unit = 192.168.144.12, MAVLink telemetry on UDP 19856. udpout = we are the client,
# so we do not clash with Mission Planner, which already owns UDP 14550 on this PC.
DEFAULT_CONN = "udpout:192.168.144.12:19856"


MAV = mavutil.mavlink
NOT_VEHICLES = {getattr(MAV, n) for n in ("MAV_TYPE_GCS", "MAV_TYPE_GIMBAL", "MAV_TYPE_CAMERA",
                                          "MAV_TYPE_ONBOARD_CONTROLLER", "MAV_TYPE_ADSB", "MAV_TYPE_ANTENNA_TRACKER",
                                          "MAV_TYPE_SERVO", "MAV_TYPE_ODID", "MAV_TYPE_GENERIC") if hasattr(MAV, n)}


def is_autopilot(hb):
    """Only the ArduPilot flight controller itself: autopilot ArduPilot, component 1, a vehicle type.
    (28-10: another GCS on the HM30 link, system 250 / component 190, was taken for the drone.)"""
    return (hb.autopilot == MAV.MAV_AUTOPILOT_ARDUPILOTMEGA and hb.get_srcComponent() == MAV.MAV_COMP_ID_AUTOPILOT1
            and hb.type not in NOT_VEHICLES)


def connect(conn=DEFAULT_CONN, timeout=15):
    print(f"Connecting to {conn} ...")
    m = mavutil.mavlink_connection(conn, source_system=254)   # MP is 255, use a different GCS id
    t0 = time.time()
    skipped = set()
    while time.time() - t0 < timeout:
        # udpout: the HM30 only learns our address once we send something -> heartbeat first
        m.mav.heartbeat_send(MAV.MAV_TYPE_GCS, MAV.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb is None:
            continue
        if is_autopilot(hb):
            m.target_system, m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
            # mode names from THIS heartbeat (pymavlink would otherwise use the last one it saw)
            m.mode_mapping_cache = mavutil.mode_mapping_byname(hb.type) or {}
            print(f"Heartbeat from system {m.target_system}, component {m.target_component}, "
                  f"mode {mode_name(m, hb.custom_mode)}")
            return m
        key = (hb.get_srcSystem(), hb.get_srcComponent(), hb.type, hb.autopilot)
        if key not in skipped:              # another GCS / camera / gimbal on the same link
            skipped.add(key)
            print(f"  ignoring heartbeat from system {key[0]}, component {key[1]} (type {key[2]}, "
                  f"autopilot {key[3]}) -- not the flight controller")
    raise RuntimeError("no heartbeat from the ArduPilot flight controller (check IP/port, and that the drone is "
                       "powered)" + (" -- only other devices answered" if skipped else ""))


def mode_name(m, num):
    for k, v in m.mode_mapping_cache.items():
        if v == num:
            return k
    return str(num)


def set_mode(m, name, timeout=5):
    name = name.upper()
    if name not in m.mode_mapping_cache:
        raise ValueError(f"unknown mode {name}; available: {', '.join(sorted(m.mode_mapping_cache))}")
    want = m.mode_mapping_cache[name]
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, want, 0, 0, 0, 0, 0)
    t0 = time.time()
    while time.time() - t0 < timeout:
        msg = m.recv_match(type=["HEARTBEAT", "COMMAND_ACK", "STATUSTEXT"], blocking=True, timeout=0.5)
        if msg is None:
            continue
        t = msg.get_type()
        if t == "COMMAND_ACK" and msg.command == mavutil.mavlink.MAV_CMD_DO_SET_MODE \
                and msg.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"autopilot rejected mode {name} (result {msg.result})")
        elif t == "STATUSTEXT":
            print(f"  [autopilot] {msg.text}")
        elif t == "HEARTBEAT" and msg.get_srcSystem() == m.target_system and msg.custom_mode == want:
            print(f"Mode is now {name}")
            return True
    raise RuntimeError(f"timeout: mode did not change to {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", help="e.g. LOITER, GUIDED, RTL, LAND, STABILIZE, ALT_HOLD, AUTO")
    ap.add_argument("--conn", default=DEFAULT_CONN, help=f"MAVLink connection (default {DEFAULT_CONN})")
    args = ap.parse_args()
    m = connect(args.conn)
    if args.mode is None:
        print("Available modes:", ", ".join(sorted(m.mode_mapping_cache)))
        return
    try:
        set_mode(m, args.mode)
    except (ValueError, RuntimeError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
