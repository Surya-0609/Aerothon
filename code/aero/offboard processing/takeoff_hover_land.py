"""
takeoff_hover_land.py  --  ArduCopter GUIDED takeoff -> hover -> LAND over the SIYI HM30 Ethernet link
(runs alongside Mission Planner, which stays connected; uses connect() from set_mode.py)

    python takeoff_hover_land.py                        # values from drone_config.json
    python takeoff_hover_land.py --alt 3 --hover 15     # override them
    python takeoff_hover_land.py --conn udpin:0.0.0.0:14552    # via a Mission Planner forward

Parameters come from drone_config.json: the "drone" section (link, GPS gate, timeouts) and the
"takeoff_hover_land" section (alt, hover). Command-line flags win. The 5 m altitude cap is not configurable.

Safety:
  * the script expects ONE flight mode at a time (GUIDED, then LAND). If the pilot switches to any
    other mode (e.g. POSHOLD = pilot takes full control) from the transmitter, the script stops and
    sends NOTHING more, not even LAND. This is also checked while the script is changing mode itself.
  * radio failsafe -> the script stops, the Pixhawk failsafe is in charge.
  * Ctrl+C or any error -> LAND, but only while the drone is armed and still in GUIDED (the script's
    own mode). In any other mode the pilot or the Pixhawk is in charge and nothing is sent.
  * refuses to start if the drone is already armed (someone is flying it).

From another script:
    from set_mode import connect
    from takeoff_hover_land import setup, change_mode, arm, takeoff, land
    m = connect()
    setup(m)                      # loads drone_config.json
"""
import sys
import json
import time
import argparse

from pymavlink import mavutil

from set_mode import connect, mode_name
from drone_control import DEFAULT_DRONE_CONFIG, DroneConfig, load_section

MAV = mavutil.mavlink

HARD_MAX_ALT = 5.0                           # m, not overridable from the config or the command line
DEFAULTS = {"alt": 2.0, "hover": 10.0}       # used when drone_config.json has no "takeoff_hover_land" section


class PilotTookOver(Exception):
    """Mode changed away from what the script expects, or radio failsafe -> stop sending commands."""


def setup(m, cfg=None):
    """Add the flight state this script tracks to a connection returned by connect().
    cfg (DroneConfig) defaults to drone_config.json."""
    m.cfg = cfg or DroneConfig.load()
    # pymavlink can overwrite target_system on other heartbeats (Mission Planner, gimbal), so keep our own copy
    m.fc_sys, m.fc_comp = m.target_system, m.target_component
    m.custom_mode = None
    m.armed = False
    m.expected_mode = None
    m.rc_failsafe = False
    m.rel_alt = 0.0           # metres above home, from GLOBAL_POSITION_INT
    m.lx = m.ly = 0.0         # local position North / East (m), from LOCAL_POSITION_NED
    m.have_local = False
    m.fix_type = m.sats = 0
    m.acks = {}               # command id -> last COMMAND_ACK result
    m.last_hb_sent = 0.0
    c = m.cfg
    for msg_id, hz in ((MAV.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, c.global_position_hz),
                       (MAV.MAVLINK_MSG_ID_GPS_RAW_INT, c.gps_raw_hz),
                       (MAV.MAVLINK_MSG_ID_LOCAL_POSITION_NED, c.local_position_hz)):
        m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)


def handle(m, msg):
    if msg.get_srcSystem() != m.fc_sys:      # Mission Planner or anything else on the link
        return
    t = msg.get_type()
    if t == "HEARTBEAT":
        if msg.get_srcComponent() == m.fc_comp and msg.autopilot != MAV.MAV_AUTOPILOT_INVALID:
            m.custom_mode = msg.custom_mode
            m.armed = bool(msg.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
    elif t == "GLOBAL_POSITION_INT":
        m.rel_alt = msg.relative_alt / 1000.0
    elif t == "LOCAL_POSITION_NED":
        m.lx, m.ly = msg.x, msg.y
        m.have_local = True
    elif t == "GPS_RAW_INT":
        m.fix_type, m.sats = msg.fix_type, msg.satellites_visible
    elif t == "STATUSTEXT":
        print(f"  [autopilot] {msg.text}")
        if "Radio Failsafe Cleared" in msg.text:
            m.rc_failsafe = False
        elif "Radio Failsafe" in msg.text:
            m.rc_failsafe = True
    elif t == "COMMAND_ACK":
        m.acks[msg.command] = msg.result
        if msg.result != MAV.MAV_RESULT_ACCEPTED:
            print(f"  command {msg.command} rejected (result {msg.result})")


def pump(m):
    """Read all pending messages and send our GCS heartbeat (udpout needs it to keep the link)."""
    now = time.time()
    if now - m.last_hb_sent >= 1.0 / m.cfg.gcs_heartbeat_hz:
        m.mav.heartbeat_send(MAV.MAV_TYPE_GCS, MAV.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        m.last_hb_sent = now
    while True:
        msg = m.recv_match(blocking=False)
        if msg is None:
            return
        handle(m, msg)


def check_pilot(m):
    """Abort everything if the mode is not what we expect, or the transmitter link is lost."""
    pump(m)
    if m.rc_failsafe:
        raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
    if m.expected_mode and m.custom_mode != m.mode_mapping_cache[m.expected_mode]:
        raise PilotTookOver(f"mode is {mode_name(m, m.custom_mode)}, expected {m.expected_mode} "
                            f"- the pilot has control")


def wait(m, seconds):
    end = time.time() + seconds
    while time.time() < end:
        check_pilot(m)
        time.sleep(0.05)


def change_mode(m, name, timeout=None):
    timeout = timeout or m.cfg.mode_change_timeout_s
    name = name.upper()
    if name not in m.mode_mapping_cache:
        raise ValueError(f"unknown mode {name}; available: {', '.join(sorted(m.mode_mapping_cache))}")
    want = m.mode_mapping_cache[name]
    check_pilot(m)                           # last look before commanding: did the pilot just switch?
    before = m.custom_mode
    m.expected_mode = None                   # check_pilot would trip while the mode is changing...
    m.acks.pop(MAV.MAV_CMD_DO_SET_MODE, None)
    m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_DO_SET_MODE, 0,
                            MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, want, 0, 0, 0, 0, 0)
    t0 = time.time()
    while time.time() - t0 < timeout:
        pump(m)
        if m.rc_failsafe:
            raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
        res = m.acks.get(MAV.MAV_CMD_DO_SET_MODE)
        if res is not None and res != MAV.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"autopilot rejected mode {name} (result {res})")
        if m.custom_mode == want:
            m.expected_mode = name
            print(f"Mode is now {name}")
            return
        if m.custom_mode != before:          # ...so watch for a mode that is neither old nor requested
            raise PilotTookOver(f"mode changed to {mode_name(m, m.custom_mode)} while switching to {name} "
                                f"- the pilot has control")
        time.sleep(0.05)
    raise RuntimeError(f"timeout: mode did not change to {name} (still {mode_name(m, m.custom_mode)})")


def emergency_land(m):
    """LAND after Ctrl+C or an error - only while armed and still in GUIDED, the script's own mode.
    Any other mode (POSHOLD, LOITER, RTL, LAND, ...) means the pilot or the Pixhawk is in charge."""
    try:
        pump(m)
        if m.rc_failsafe or not m.armed or m.custom_mode != m.mode_mapping_cache.get("GUIDED"):
            print(f"Not sending LAND (mode {mode_name(m, m.custom_mode)}, armed {m.armed}) "
                  f"- the pilot / Pixhawk is in charge")
            return
        m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_DO_SET_MODE, 0,
                                MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, m.mode_mapping_cache["LAND"],
                                0, 0, 0, 0, 0)
        print("LAND sent")
    except Exception:
        pass


def check_not_flying(m):
    """Refuse to take over a drone that is already armed (the pilot is flying it)."""
    if m.armed:
        raise PilotTookOver(f"drone is already armed (mode {mode_name(m, m.custom_mode)}) - not taking over")


def wait_gps(m, timeout=None):
    c = m.cfg
    timeout = timeout or c.gps_timeout_s
    print(f"Waiting for GPS fix >= {c.gps_min_fix}, >= {c.gps_min_sats} sats ...")
    t0 = time.time()
    while time.time() - t0 < timeout:
        check_pilot(m)
        if m.fix_type >= c.gps_min_fix and m.sats >= c.gps_min_sats:
            print(f"GPS OK: fix {m.fix_type}, sats {m.sats}")
            return
        time.sleep(0.2)
    raise RuntimeError(f"GPS not good enough (fix {m.fix_type}, sats {m.sats})")


def arm(m, timeout=None):
    timeout = timeout or m.cfg.arm_timeout_s
    print("Arming ...")
    m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                            1, 0, 0, 0, 0, 0, 0)
    t0 = time.time()
    while time.time() - t0 < timeout:
        check_pilot(m)
        if m.armed:
            print("Armed")
            return
        time.sleep(0.1)
    raise RuntimeError("arming failed - read the [autopilot] pre-arm messages above")


def takeoff(m, alt, timeout=None):
    timeout = timeout or m.cfg.takeoff_timeout_s
    print(f"Takeoff to {alt} m")
    m.mav.command_long_send(m.fc_sys, m.fc_comp, MAV.MAV_CMD_NAV_TAKEOFF, 0,
                            0, 0, 0, 0, 0, 0, alt)
    t0 = time.time()
    while time.time() - t0 < timeout:
        check_pilot(m)
        if not m.armed:
            raise RuntimeError("disarmed during takeoff")
        if m.rel_alt >= alt * m.cfg.takeoff_reached_frac:
            print(f"Reached {m.rel_alt:.2f} m")
            return
        time.sleep(0.1)
    raise RuntimeError(f"takeoff timeout - did not reach altitude in {timeout} s")


def hover(m, seconds):
    print(f"Hovering {seconds} s ...")
    t0 = time.time()
    while time.time() - t0 < seconds:
        check_pilot(m)
        if not m.armed:
            raise RuntimeError("disarmed during hover")
        print(f"    alt {m.rel_alt:.2f} m   t {time.time() - t0:4.1f} s", end="\r")
        time.sleep(0.2)
    print()


def land(m, timeout=None):
    timeout = timeout or m.cfg.land_timeout_s
    print("Landing ...")
    change_mode(m, "LAND")
    t0 = time.time()
    while time.time() - t0 < timeout:
        check_pilot(m)
        if not m.armed:
            print("Landed and disarmed")
            return
        time.sleep(0.2)
    print(f"Still armed after {timeout} s - check the drone")


def run(m, mission):
    """Run mission(m); handle pilot takeover, Ctrl+C and errors the same way for every flight script."""
    try:
        mission(m)
    except PilotTookOver as e:
        print(f"\nPILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt:
        print("\nCtrl+C -> LAND (only if still in GUIDED)")
        emergency_land(m)
    except Exception as e:
        print(f"\nError: {e}\nLAND as a precaution (only if still in GUIDED)")
        emergency_land(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_DRONE_CONFIG, help="JSON config (default drone_config.json)")
    ap.add_argument("--conn", help="MAVLink connection (default: drone.conn in the config)")
    ap.add_argument("--alt", type=float, help="takeoff altitude (m)")
    ap.add_argument("--hover", type=float, help="hover time (s)")
    args = ap.parse_args()

    try:
        cfg = DroneConfig.load(args.config)
        p = load_section("takeoff_hover_land", DEFAULTS, args.config)
    except (ValueError, json.JSONDecodeError) as e:
        sys.exit(f"{args.config}: {e}")
    for k in DEFAULTS:
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    if not 0 < p["alt"] <= HARD_MAX_ALT:
        sys.exit(f"Refusing altitude {p['alt']} m (allowed 0..{HARD_MAX_ALT} m in this test script).")
    if p["hover"] < 0:
        sys.exit("Refusing a negative hover time.")
    print(f"alt {p['alt']} m, hover {p['hover']} s, GPS >= {cfg.gps_min_sats} sats")

    try:
        m = connect(args.conn or cfg.conn, timeout=cfg.heartbeat_wait_s)
    except RuntimeError as e:
        sys.exit(str(e))
    setup(m, cfg)

    def mission(m):
        wait(m, 2)                 # let messages arrive; aborts if radio failsafe is active
        check_not_flying(m)
        wait_gps(m)
        change_mode(m, "GUIDED")
        arm(m)
        takeoff(m, p["alt"])       # must follow arm quickly (auto-disarm if idle)
        hover(m, p["hover"])
        land(m)

    run(m, mission)


if __name__ == "__main__":
    main()
