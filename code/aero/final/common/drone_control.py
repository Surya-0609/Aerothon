#!/usr/bin/env python3
"""
drone_control.py  --  SAE AeroTHON 2026, Team VaanYukthi  (final/ copy, from "final qr")
ArduCopter control over MAVLink (pymavlink), extracted from takeoff_hover_land.py / takeoff_forward_land.py.

Safety logic (unchanged from the original scripts):
  * The script only ever expects ONE flight mode at a time (GUIDED, then LAND).
  * If the pilot switches to ANY other mode from the transmitter, check_pilot() raises PilotTookOver;
    the caller must then stop and send NOTHING more. The pilot has control.
  * Radio failsafe (STATUSTEXT) -> PilotTookOver as well; the flight controller failsafe is in charge.

Added for the banner mission:
  * send_body_velocity(vx, vy, vz, yaw_rate)  -- SET_POSITION_TARGET_LOCAL_NED, MAV_FRAME_BODY_OFFSET_NED
  * heartbeat_age() / position_age() / telemetry_ok()  -- link freshness before every command
    (link age = time since ANY message from the autopilot: the HM30 link drops heartbeats while the
    other telemetry still arrives, so heartbeats alone made a working link look dead)
  * heading (deg) from GLOBAL_POSITION_INT
  * DryRunDrone: same interface, sends nothing, prints what it would send, simulates the vehicle.

Added for the final mission (SkyScan part):
  * lat / lon / vn / ve from GLOBAL_POSITION_INT (the SkyScan field frame is lat/lon based)
  * send_ned_velocity(vn, ve, vd, yaw_deg)  -- MAV_FRAME_LOCAL_NED velocity + ABSOLUTE yaw (SkyScan holds
    the lane heading); DryRunDrone simulates the turn

Tunable parameters (link, stream rates, GPS gate, timeouts) live in config/mission_config.json, section "drone".
Edit that file instead of this code. Check an edited file without flying:
    python drone_control.py                 # prints the loaded values, or the errors
    python drone_control.py --config other.json
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields

from pymavlink import mavutil

from set_mode import DEFAULT_CONN, connect

HERE = os.path.dirname(os.path.abspath(__file__))
# ONE settings file for the whole final mission (sections "drone", "spool", "mission", ...)
DEFAULT_DRONE_CONFIG = os.path.normpath(os.path.join(HERE, "..", "config", "mission_config.json"))

MAV_CMD_COMPONENT_ARM_DISARM = mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM
MAV_CMD_NAV_TAKEOFF = mavutil.mavlink.MAV_CMD_NAV_TAKEOFF

# position-only mask: ignore velocity, acceleration, yaw, yaw rate  (from takeoff_forward_land.py)
POS_ONLY_MASK = 0b0000110111111000   # = 3576

# velocity + yaw-rate mask: ignore position (bits 0-2), acceleration (6-8) and yaw angle (10);
# USE vx, vy, vz (3-5) and yaw_rate (11).
# yaw_rate is ALWAYS sent (0 = hold heading). If yaw AND yaw_rate were both ignored, ArduPilot would
# apply WP_YAW_BEHAVIOR and may turn the nose toward the direction of travel during a sideways move.
VEL_YAWRATE_MASK = 0b0000010111000111   # = 1479

# velocity + ABSOLUTE yaw: ignore position, acceleration and yaw rate (same mask as skyscan fly_mission.py)
VEL_YAW_MASK = 0b0000100111000111       # = 2503

EARTH_R_M = 6378137.0


# =====================================================================
# CONFIG  (loaded from the "drone" section of drone_config.json)
# =====================================================================
@dataclass
class DroneConfig:
    # --- link ---
    conn: str = DEFAULT_CONN            # set_mode.py: udpout:192.168.144.12:19856 (HM30)
    heartbeat_wait_s: float = 20.0      # wait this long for the first autopilot HEARTBEAT
    gcs_heartbeat_hz: float = 1.0       # our GCS heartbeat to the Pixhawk
    # --- telemetry streams requested from the Pixhawk (Hz) ---
    global_position_hz: float = 5.0
    gps_raw_hz: float = 2.0
    local_position_hz: float = 10.0
    sys_status_hz: float = 2.0          # battery voltage / current (logged by the missions)
    # --- freshness (telemetry_ok) ---
    hb_timeout: float = 2.5             # s without autopilot HEARTBEAT = stale
    pos_timeout: float = 1.0            # s without position telemetry = stale
    # --- GPS gate before arming ---
    gps_min_fix: int = 3                # 3 = 3D fix
    gps_min_sats: int = 10
    gps_timeout_s: float = 60.0
    # --- action timeouts ---
    mode_change_timeout_s: float = 5.0
    arm_timeout_s: float = 10.0
    takeoff_timeout_s: float = 30.0
    takeoff_reached_frac: float = 0.95  # takeoff done at this fraction of the target altitude
    land_timeout_s: float = 90.0
    rtl_timeout_s: float = 120.0        # RTL climbs to RTL_ALT first, so it takes longer than LAND
    # --- dry-run ---
    dry_run_print_period: float = 1.0   # s between repeated identical velocity prints

    @classmethod
    def load(cls, path=DEFAULT_DRONE_CONFIG):
        """Defaults, overridden by the "drone" section of the JSON file. Unknown keys are an error
        (a misspelt key would otherwise be silently ignored and fly with the default)."""
        cfg = cls()
        if not path or not os.path.exists(path):
            print(f"[DRONE] config {path!r} not found - using built-in defaults")
            return cfg
        with open(path) as f:
            data = json.load(f).get("drone", {})
        names = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k not in names:
                raise ValueError(f"unknown key {k!r} in the \"drone\" section of {path}")
            setattr(cfg, k, type(getattr(cfg, k))(v))
        cfg.validate()
        return cfg

    def validate(self):
        errs = []
        if not 1.0 <= self.gcs_heartbeat_hz <= 10.0:
            errs.append(f"gcs_heartbeat_hz {self.gcs_heartbeat_hz} outside 1..10 (Pixhawk GCS failsafe)")
        for k in ("global_position_hz", "gps_raw_hz", "local_position_hz", "sys_status_hz"):
            if not 1.0 <= getattr(self, k) <= 50.0:
                errs.append(f"{k} {getattr(self, k)} outside 1..50 Hz")
        if not 3 <= self.gps_min_fix <= 6:
            errs.append(f"gps_min_fix {self.gps_min_fix} outside 3..6 (3 = 3D fix)")
        if self.gps_min_sats < 6:
            errs.append(f"gps_min_sats {self.gps_min_sats} below 6")
        if not 0.8 <= self.takeoff_reached_frac <= 1.0:
            errs.append(f"takeoff_reached_frac {self.takeoff_reached_frac} outside 0.8..1.0")
        for k in ("heartbeat_wait_s", "hb_timeout", "pos_timeout", "gps_timeout_s", "mode_change_timeout_s",
                  "arm_timeout_s", "takeoff_timeout_s", "land_timeout_s", "rtl_timeout_s",
                  "dry_run_print_period"):
            if getattr(self, k) <= 0:
                errs.append(f"{k} must be > 0")
        if errs:
            raise ValueError("bad drone config:\n    " + "\n    ".join(errs))


def load_section(name, defaults, path=DEFAULT_DRONE_CONFIG):
    """A script's own parameters: `defaults` overridden by section `name` of the JSON file.
    Values are cast to the default's type; unknown keys are an error, as in DroneConfig.load()."""
    p = dict(defaults)
    if path and os.path.exists(path):
        with open(path) as f:
            section = json.load(f).get(name, {})
        for k, v in section.items():
            if k not in p:
                raise ValueError(f"unknown key {k!r} in the \"{name}\" section of {path}")
            p[k] = type(p[k])(v)
    return p


class PilotTookOver(Exception):
    """Mode changed away from what the script expects -> stop all commands."""


class Drone:
    def __init__(self, conn_str=None, hb_timeout=None, cfg=None):
        """conn_str / hb_timeout override cfg.conn / cfg.heartbeat_wait_s when given.
        cfg defaults to drone_config.json next to this file."""
        self.cfg = cfg or DroneConfig.load()
        conn_str = conn_str or self.cfg.conn
        hb_timeout = hb_timeout or self.cfg.heartbeat_wait_s
        # same link as set_mode.py: udpout to the HM30 with GCS id 254 (Mission Planner keeps 255 and
        # UDP 14550), heartbeat sent first, and only an AUTOPILOT heartbeat sets the target
        try:
            self.m = connect(conn_str, timeout=hb_timeout)
        except RuntimeError as exc:
            # raised (not sys.exit) so the caller's cleanup (camera, logs) still runs
            raise ConnectionError(f"{exc}. Check HM30 link / IP / port / SERIAL2 settings.")
        # remember the autopilot's component id to recognise its later heartbeats
        self.vehicle_component = self.m.target_component
        self.expected_mode = None
        self.rc_failsafe = False    # True while the Pixhawk reports radio failsafe
        self.lx = 0.0               # local position North (m), from LOCAL_POSITION_NED
        self.ly = 0.0               # local position East (m)
        self.have_local = False
        self.rel_alt = 0.0          # metres above home
        self.heading = None         # degrees 0..360, from GLOBAL_POSITION_INT (None = unknown)
        self.lat = self.lon = None  # degrees, from GLOBAL_POSITION_INT (None = not received yet)
        self.vn = self.ve = 0.0     # ground velocity North / East (m/s)
        self.fix_type = 0
        self.sats = 0
        self.batt_v = None          # battery voltage (V) from SYS_STATUS, None = unknown
        self.batt_a = None          # battery current (A), None = no current sensor / unknown
        self._last_hb_sent = 0.0
        now = time.time()
        self.last_rx = now          # last message of any type from the autopilot itself
        self.last_pos_rx = 0.0      # last GLOBAL_POSITION_INT / LOCAL_POSITION_NED
        self.modes = self.m.mode_mapping_cache      # from the flight controller's own heartbeat (set_mode.connect)
        self._mode_names = {v: k for k, v in self.modes.items()}
        # mode / armed from the FC's OWN heartbeats (pump): pymavlink's m.flightmode / m.motors_armed() take any
        # vehicle-like heartbeat on the link, e.g. another GCS or a camera on the HM30
        self._mode, self._armed = self.m.flightmode, bool(self.m.motors_armed())
        self.last_ack = {}          # command id -> last COMMAND_ACK result from the FC
        self.params = {}            # parameter name -> value (read_param)
        # callables fed every received message (e.g. spool_servo.py), so that no other module
        # needs its own recv_match() on this link - that would steal ACKs / heartbeats from pump()
        self.listeners = []

    # ---------- message handling ----------
    def pump(self):
        """Read all pending messages, update state, send GCS heartbeat at cfg.gcs_heartbeat_hz."""
        now = time.time()
        if now - self._last_hb_sent >= 1.0 / self.cfg.gcs_heartbeat_hz:
            self.m.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self._last_hb_sent = now

        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            from_fc = (msg.get_srcSystem() == self.m.target_system
                       and msg.get_srcComponent() == self.vehicle_component)
            if from_fc:
                self.last_rx = time.time()      # any autopilot message proves the link is alive
            for fn in self.listeners:
                fn(msg)
            t = msg.get_type()
            if t == "STATUSTEXT" and msg.get_srcSystem() == self.m.target_system:
                print(f"[FC] {msg.text}")
                if "Radio Failsafe Cleared" in msg.text:
                    self.rc_failsafe = False
                elif "Radio Failsafe" in msg.text:
                    self.rc_failsafe = True
            if not from_fc:                     # another GCS / camera on the HM30 link: never its position,
                continue                        # GPS, battery or ACKs (28-10: a GCS was taken for the drone)
            if t == "HEARTBEAT":
                self._mode = self._mode_names.get(msg.custom_mode, str(msg.custom_mode))
                self._armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            elif t == "SYS_STATUS":
                self.batt_v = None if msg.voltage_battery == 65535 else msg.voltage_battery / 1000.0
                self.batt_a = None if msg.current_battery < 0 else msg.current_battery / 100.0
            elif t == "GLOBAL_POSITION_INT":
                self.rel_alt = msg.relative_alt / 1000.0
                self.heading = None if msg.hdg == 65535 else msg.hdg / 100.0
                self.lat, self.lon = msg.lat / 1e7, msg.lon / 1e7
                self.vn, self.ve = msg.vx / 100.0, msg.vy / 100.0
                self.last_pos_rx = time.time()
            elif t == "LOCAL_POSITION_NED":
                self.lx, self.ly = msg.x, msg.y
                self.have_local = True
                self.last_pos_rx = time.time()
            elif t == "GPS_RAW_INT":
                self.fix_type = msg.fix_type
                self.sats = msg.satellites_visible
            elif t == "PARAM_VALUE":
                pid = msg.param_id if isinstance(msg.param_id, str) else msg.param_id.decode()
                self.params[pid.rstrip("\x00")] = msg.param_value
            elif t == "COMMAND_ACK":
                self.last_ack[msg.command] = msg.result
                if msg.result != 0:
                    print(f"[!] Command {msg.command} rejected, result={msg.result}")

    def check_pilot(self):
        """Abort everything if mode is not what we expect."""
        self.pump()
        if self.rc_failsafe:
            raise PilotTookOver(
                "RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
        if self.expected_mode and self.flightmode != self.expected_mode:
            raise PilotTookOver(
                f"Mode is {self.flightmode}, expected {self.expected_mode}")

    def request_streams(self):
        """Ask the Pixhawk for the messages this script needs, at fixed rates."""
        c = self.cfg
        for msg_id, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, c.global_position_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, c.gps_raw_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, c.local_position_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, c.sys_status_hz)):
            self.m.mav.command_long_send(
                self.m.target_system, self.m.target_component,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check_pilot()
            time.sleep(0.05)

    # ---------- state ----------
    @property
    def flightmode(self):
        return self._mode

    def armed(self):
        return self._armed

    def heartbeat_age(self):
        """Seconds since the last message (any type) from the autopilot."""
        return time.time() - self.last_rx

    def position_age(self):
        return time.time() - self.last_pos_rx if self.last_pos_rx else float("inf")

    def telemetry_ok(self, hb_timeout=None, pos_timeout=None):
        """(ok, reason): autopilot heartbeat and position telemetry are both fresh.
        Timeouts default to cfg.hb_timeout / cfg.pos_timeout."""
        hb_timeout = hb_timeout or self.cfg.hb_timeout
        pos_timeout = pos_timeout or self.cfg.pos_timeout
        hb, pos = self.heartbeat_age(), self.position_age()
        if hb > hb_timeout:
            return False, f"no message from the autopilot for {hb:.1f} s"
        if pos > pos_timeout:
            return False, f"no position telemetry for {pos:.1f} s"
        return True, ""

    # ---------- actions ----------
    def set_mode(self, name):
        """Switch mode and wait for the FC's heartbeat to show it. The request is re-sent every 0.5 s: one lost
        packet on the HM30 link must not fail the change (27-10: 'Could not enter LAND mode (still GUIDED)').
        A THIRD mode appearing meanwhile (pilot's RC switch / FC failsafe) stops it at once: never overridden."""
        self.check_pilot()          # last look before commanding: did the pilot just switch (e.g. POSHOLD)?
        before = self.flightmode
        self.expected_mode = None   # check_pilot would trip while the mode is changing...
        t0, t_sent = time.time(), 0.0
        while time.time() - t0 < self.cfg.mode_change_timeout_s:
            if time.time() - t_sent >= 0.5:
                self.command_mode(name)
                t_sent = time.time()
            self.pump()
            if self.rc_failsafe:
                raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
            if self.flightmode == name:
                self.expected_mode = name
                print(f"[+] Mode: {name}")
                return
            if self.flightmode != before:       # ...so watch for a mode that is neither old nor requested
                raise PilotTookOver(f"mode changed to {self.flightmode} while switching to {name}")
            time.sleep(0.05)
        raise RuntimeError(f"Could not enter {name} mode (still {self.flightmode})")

    def command_mode(self, name):
        """One mode request (MAV_CMD_DO_SET_MODE) to the flight controller, no waiting."""
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                     mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, self.modes[name],
                                     0, 0, 0, 0, 0)

    def read_param(self, name, timeout=3.0, tries=3):
        """Value of one FC parameter (None if it never arrives). Re-asked: the radio drops the odd PARAM_VALUE."""
        for _ in range(tries):
            if name in self.params:
                break
            self.m.mav.param_request_read_send(self.m.target_system, self.m.target_component, name.encode(), -1)
            t0 = time.time()
            while time.time() - t0 < timeout and name not in self.params:
                self.pump()
                time.sleep(0.05)
        return self.params.get(name)

    def wait_gps(self, timeout=None):
        c = self.cfg
        timeout = timeout or c.gps_timeout_s
        print(f"[*] Waiting for GPS fix >= {c.gps_min_fix}, >= {c.gps_min_sats} sats ...")
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.pump()
            if self.fix_type >= c.gps_min_fix and self.sats >= c.gps_min_sats:
                print(f"[+] GPS OK: fix={self.fix_type}, sats={self.sats}")
                return
            time.sleep(0.2)
        raise RuntimeError(f"GPS not good enough (fix={self.fix_type}, sats={self.sats})")

    def arm(self):
        print("[*] Arming ...")
        self.last_ack.pop(MAV_CMD_COMPONENT_ARM_DISARM, None)
        t0 = time.time()
        last_sent = 0.0
        while time.time() - t0 < self.cfg.arm_timeout_s:
            # re-send every 2 s until the FC answers: one packet can be lost on the HM30 link
            if MAV_CMD_COMPONENT_ARM_DISARM not in self.last_ack and time.time() - last_sent >= 2.0:
                self.m.mav.command_long_send(
                    self.m.target_system, self.m.target_component,
                    MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
                last_sent = time.time()
            self.check_pilot()
            if self.armed():
                print("[+] Armed")
                return
            time.sleep(0.1)
        result = self.last_ack.get(MAV_CMD_COMPONENT_ARM_DISARM)
        if result is None:
            raise RuntimeError("Arming failed - the FC never answered the arm command "
                               "(link to the FC is dropping packets? check the HM30 / SERIAL2)")
        if result == 0:
            raise RuntimeError("Arming failed - FC ACCEPTED the arm command but no armed heartbeat arrived "
                               "(check in Mission Planner whether it actually armed)")
        raise RuntimeError(f"Arming failed - FC REFUSED (result {result}); the reason is a PreArm message: "
                           f"see [FC] lines above or Mission Planner > Messages")

    def takeoff(self, alt):
        """Take off; the command is re-sent every 1 s until the FC answers it (lost packets)."""
        print(f"[*] Takeoff to {alt} m")
        self.last_ack.pop(MAV_CMD_NAV_TAKEOFF, None)
        t0, last_sent = time.time(), 0.0
        while time.time() - t0 < self.cfg.takeoff_timeout_s:
            if MAV_CMD_NAV_TAKEOFF not in self.last_ack and time.time() - last_sent >= 1.0:
                self.m.mav.command_long_send(
                    self.m.target_system, self.m.target_component,
                    MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt)
                last_sent = time.time()
            self.check_pilot()
            result = self.last_ack.get(MAV_CMD_NAV_TAKEOFF)
            if result is not None and result != 0:
                raise RuntimeError(f"FC rejected the take-off (result {result})")
            if not self.armed():
                raise RuntimeError("Disarmed during takeoff")
            if self.rel_alt >= alt * self.cfg.takeoff_reached_frac:
                print(f"[+] Reached {self.rel_alt:.2f} m")
                return
            time.sleep(0.1)
        raise RuntimeError(f"Takeoff timeout - did not reach altitude in {self.cfg.takeoff_timeout_s} s")

    def send_body_velocity(self, vx, vy, vz=0.0, yaw_rate=0.0):
        """Body-frame velocity setpoint. vx forward, vy right, vz DOWN (m/s); yaw_rate rad/s, + = clockwise.

        ArduPilot GUIDED stops the vehicle if no new setpoint arrives for ~3 s, so call this
        continuously (10 Hz), never just once.
        """
        self.m.mav.set_position_target_local_ned_send(
            0, self.m.target_system, self.m.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            VEL_YAWRATE_MASK,
            0, 0, 0,               # position (ignored)
            vx, vy, vz,            # velocity: forward, right, down
            0, 0, 0,               # acceleration (ignored)
            0, yaw_rate)           # yaw (ignored), yaw rate

    def send_ned_velocity(self, vn, ve, vd, yaw_deg):
        """Earth-frame velocity setpoint (North, East, DOWN m/s) with an ABSOLUTE heading (deg, 0 = North).
        Used by the SkyScan part, which holds the lane heading. Same 3 s GUIDED timeout: call it at 10 Hz."""
        self.m.mav.set_position_target_local_ned_send(
            0, self.m.target_system, self.m.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            VEL_YAW_MASK,
            0, 0, 0,               # position (ignored)
            vn, ve, vd,            # velocity: North, East, down
            0, 0, 0,               # acceleration (ignored)
            math.radians(yaw_deg), 0)   # yaw (absolute), yaw rate (ignored)

    def land(self):
        print("[*] Landing ...")
        self.set_mode("LAND")
        t0 = time.time()
        while time.time() - t0 < self.cfg.land_timeout_s:
            self.check_pilot()
            if not self.armed():
                print("[+] Landed and disarmed")
                return
            time.sleep(0.2)
        print(f"[!] Still armed after {self.cfg.land_timeout_s} s - check the drone")

    def rtl(self):
        """RTL mode: climb to RTL_ALT (your setting in Mission Planner), fly home, land. Waits for the disarm."""
        print("[*] Return to launch ...")
        self.set_mode("RTL")
        t0 = time.time()
        while time.time() - t0 < self.cfg.rtl_timeout_s:
            self.check_pilot()
            if not self.armed():
                print("[+] Home, landed and disarmed")
                return
            time.sleep(0.2)
        print(f"[!] Still armed after {self.cfg.rtl_timeout_s} s - check the drone")


class DryRunDrone:
    """Same interface as Drone, but sends NOTHING. Prints the commands it would send and
    simulates a vehicle (mode, arming, altitude, position from the commanded velocity, heading)."""

    YAW_RATE_DPS = 45.0                     # simulated turn rate for send_ned_velocity()

    def __init__(self, conn_str=None, print_period=None, cfg=None, start_latlon=(0.0, 0.0), heading=0.0):
        self.cfg = cfg or DroneConfig.load()
        conn_str = conn_str or self.cfg.conn
        print(f"[DRY-RUN] Not connecting to {conn_str}. No MAVLink message will be sent.")
        self.expected_mode = None
        self._mode = "STABILIZE"
        self._armed = False
        self.lx = self.ly = 0.0
        self.have_local = True
        self.rel_alt = 0.0
        self.heading = float(heading) % 360.0
        self.lat0, self.lon0 = start_latlon     # LOCAL_POSITION_NED origin = the take-off point
        self.vn = self.ve = 0.0
        self._ned = None                        # (vn, ve, vd, yaw_deg) while the last command was earth-frame
        self.fix_type, self.sats = 3, 12
        self.batt_v = self.batt_a = None    # not simulated
        self.rc_failsafe = False
        self._vel = (0.0, 0.0, 0.0, 0.0)
        self._t = time.time()
        self._last_print, self._last_printed = 0.0, None
        self.print_period = print_period or self.cfg.dry_run_print_period

    def _say(self, text):
        print(f"[DRY-RUN] would send: {text}")

    def pump(self):
        now = time.time()
        dt, self._t = now - self._t, now
        self.vn = self.ve = 0.0
        if self._armed and self.rel_alt > 0.1:
            if self._ned is not None:
                vn, ve, vd, yaw = self._ned
                turn = (yaw - self.heading + 180.0) % 360.0 - 180.0
                step = self.YAW_RATE_DPS * dt
                self.heading = (self.heading + max(-step, min(step, turn))) % 360.0
            else:
                vx, vy, vd, yr = self._vel
                h = math.radians(self.heading)
                vn, ve = vx * math.cos(h) - vy * math.sin(h), vx * math.sin(h) + vy * math.cos(h)
                self.heading = (self.heading + math.degrees(yr) * dt) % 360.0
            self.vn, self.ve = vn, ve
            self.lx += vn * dt
            self.ly += ve * dt
            self.rel_alt = max(0.0, self.rel_alt - vd * dt)       # vd + = down

    @property
    def lat(self):
        return self.lat0 + math.degrees(self.lx / EARTH_R_M)

    @property
    def lon(self):
        return self.lon0 + math.degrees(self.ly / (EARTH_R_M * math.cos(math.radians(self.lat0))))

    def check_pilot(self):
        self.pump()
        if self.expected_mode and self._mode != self.expected_mode:
            raise PilotTookOver(f"Mode is {self._mode}, expected {self.expected_mode}")

    def request_streams(self):
        c = self.cfg
        self._say(f"MAV_CMD_SET_MESSAGE_INTERVAL x4 (GLOBAL_POSITION_INT {c.global_position_hz:g} Hz, "
                  f"GPS_RAW_INT {c.gps_raw_hz:g} Hz, LOCAL_POSITION_NED {c.local_position_hz:g} Hz, "
                  f"SYS_STATUS {c.sys_status_hz:g} Hz)")

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check_pilot()
            time.sleep(0.05)

    @property
    def flightmode(self):
        return self._mode

    def armed(self):
        return self._armed

    def heartbeat_age(self):
        return 0.0

    def position_age(self):
        return 0.0

    def telemetry_ok(self, hb_timeout=None, pos_timeout=None):
        return True, ""

    def set_mode(self, name):
        self._say(f"SET_MODE {name}")
        self._mode = self.expected_mode = name

    def command_mode(self, name):
        self._say(f"SET_MODE {name}")
        self._mode = name

    def wait_gps(self, timeout=None):
        print(f"[DRY-RUN] GPS assumed OK (fix={self.fix_type}, sats={self.sats})")

    def arm(self):
        self._say("MAV_CMD_COMPONENT_ARM_DISARM arm=1")
        self._armed = True

    def takeoff(self, alt):
        self._say(f"MAV_CMD_NAV_TAKEOFF alt={alt} m")
        self.rel_alt = alt
        self._t = time.time()

    def send_body_velocity(self, vx, vy, vz=0.0, yaw_rate=0.0):
        self._vel, self._ned = (vx, vy, vz, yaw_rate), None
        now = time.time()
        cmd = tuple(round(v, 2) for v in self._vel)
        if cmd != self._last_printed or now - self._last_print >= self.print_period:
            self._say(f"SET_POSITION_TARGET_LOCAL_NED BODY_OFFSET_NED mask={VEL_YAWRATE_MASK} "
                      f"vx={vx:+.2f} vy={vy:+.2f} vz={vz:+.2f} m/s yaw_rate={yaw_rate:+.3f} rad/s")
            self._last_print, self._last_printed = now, cmd

    def send_ned_velocity(self, vn, ve, vd, yaw_deg):
        self._ned, self._vel = (vn, ve, vd, yaw_deg), (0.0, 0.0, 0.0, 0.0)
        now = time.time()
        cmd = tuple(round(v, 2) for v in self._ned)
        if cmd != self._last_printed or now - self._last_print >= self.print_period:
            self._say(f"SET_POSITION_TARGET_LOCAL_NED LOCAL_NED mask={VEL_YAW_MASK} "
                      f"vn={vn:+.2f} ve={ve:+.2f} vd={vd:+.2f} m/s yaw={yaw_deg:.1f} deg")
            self._last_print, self._last_printed = now, cmd

    def land(self):
        self.set_mode("LAND")
        self._vel, self._ned = (0.0, 0.0, 0.0, 0.0), None
        self.rel_alt, self._armed = 0.0, False
        print("[DRY-RUN] simulated landing + disarm")

    def rtl(self):
        self.set_mode("RTL")
        self._vel, self._ned = (0.0, 0.0, 0.0, 0.0), None
        self.lx = self.ly = 0.0
        self.rel_alt, self._armed = 0.0, False
        print("[DRY-RUN] simulated return to launch + landing + disarm")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Load and check drone_config.json (sends nothing).")
    ap.add_argument("--config", default=DEFAULT_DRONE_CONFIG)
    a = ap.parse_args()
    try:
        loaded = DroneConfig.load(a.config)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"[!] {a.config}: {exc}")
    for k, v in asdict(loaded).items():
        print(f"  {k:24s} {v}")
