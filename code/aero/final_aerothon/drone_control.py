#!/usr/bin/env python3
"""
drone_control.py  --  SAE AeroTHON 2026, Team VaanYukthi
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

Added for final_aerothon (lanes flown in AUTO):
  * upload_mission(items) / fc_mission_count()  -- MAVLink mission protocol (MISSION_COUNT / REQUEST / ITEM_INT / ACK)
  * mission_seq / mission_reached  -- from MISSION_CURRENT / MISSION_ITEM_REACHED
  * set_mission_current(seq), change_speed(m/s)  -- MISSION_SET_CURRENT, MAV_CMD_DO_CHANGE_SPEED
  * DryRunDrone flies an uploaded mission in AUTO (straight lines, nose towards the next waypoint)

Tunable parameters (link, stream rates, GPS gate, timeouts) live in drone_config.json, section "drone".
Edit that file instead of this code. Check an edited file without flying:
    python drone_control.py                 # prints the loaded values, or the errors
    python drone_control.py --config other.json
"""
import json
import math
import os
import queue
import time
from dataclasses import asdict, dataclass, fields

from pymavlink import mavutil

from set_mode import DEFAULT_CONN, connect

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DRONE_CONFIG = os.path.join(HERE, "drone_config.json")

MAV_CMD_COMPONENT_ARM_DISARM = mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM
MAV_CMD_NAV_TAKEOFF = mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
MODE_RESEND_S = 1.0             # set_mode(): re-send the mode request this often until it is confirmed
TAKEOFF_RESEND_S = 3.0          # takeoff(): re-send NAV_TAKEOFF this often until the drone leaves the ground
TAKEOFF_LEFT_GROUND_M = 0.3     # takeoff(): above this the climb has started (no more re-sends)

# position-only mask: ignore velocity, acceleration, yaw, yaw rate  (from takeoff_forward_land.py)
POS_ONLY_MASK = 0b0000110111111000   # = 3576

# velocity + yaw-rate mask: ignore position (bits 0-2), acceleration (6-8) and yaw angle (10);
# USE vx, vy, vz (3-5) and yaw_rate (11).
# yaw_rate is ALWAYS sent (0 = hold heading). If yaw AND yaw_rate were both ignored, ArduPilot would
# apply WP_YAW_BEHAVIOR and may turn the nose toward the direction of travel during a sideways move.
VEL_YAWRATE_MASK = 0b0000010111000111   # = 1479

NAV_WAYPOINT = mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
NAV_LOITER_UNLIM = mavutil.mavlink.MAV_CMD_NAV_LOITER_UNLIM     # holds at its point: ends a mission segment
DO_CHANGE_SPEED = mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED
FRAME_REL_ALT = mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
FRAME_MISSION = mavutil.mavlink.MAV_FRAME_MISSION
MISSION_RESEND_S = 1.5          # upload_mission(): re-send MISSION_COUNT if the FC asks for nothing this long
MISSION_TIMEOUT_S = 15.0
SET_CURRENT_RESEND_S = 1.0


def mission_item(command, frame=FRAME_MISSION, p1=0.0, p2=0.0, p3=0.0, p4=0.0, lat=0.0, lon=0.0, alt=0.0, ne=None):
    """One mission item. ne = (north, east) of the point in LOCAL_POSITION_NED, used only by DryRunDrone."""
    return dict(command=command, frame=frame, p=(p1, p2, p3, p4), lat=lat, lon=lon, alt=alt, ne=ne)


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
        self.fix_type = 0
        self.sats = 0
        self.batt_v = None          # battery voltage (V) from SYS_STATUS, None = unknown
        self.batt_a = None          # battery current (A), None = no current sensor / unknown
        self._last_hb_sent = 0.0
        now = time.time()
        self.last_rx = now          # last message of any type from the autopilot itself
        self.last_pos_rx = 0.0      # last GLOBAL_POSITION_INT / LOCAL_POSITION_NED
        self.modes = self.m.mode_mapping()
        # callables fed every received message (e.g. spool_servo.py), so that no other module
        # needs its own recv_match() on this link - that would steal ACKs / heartbeats from pump()
        self.listeners = []
        self.last_ack = {}          # command id -> last COMMAND_ACK result from the FC
        self.text_out = queue.SimpleQueue()     # STATUSTEXT chunks (severity, text) for Mission Planner, see send_text()
        self._text_t = 0.0
        # AUTO mission
        self.mission_seq = None     # current mission item (MISSION_CURRENT)
        self.mission_reached = None  # last mission item reached (MISSION_ITEM_REACHED)
        self._upload = None         # items being uploaded (answered from pump())
        self._upload_ack = None     # MISSION_ACK type of the upload (0 = accepted)
        self._upload_req_t = 0.0
        self._fc_count = None       # MISSION_COUNT from the FC (answer to MISSION_REQUEST_LIST)

    # ---------- text for Mission Planner ----------
    TEXT_CHUNK = 50             # STATUSTEXT holds 50 characters
    TEXT_MAX_CHUNKS = 6         # longer lines are cut
    TEXT_BACKLOG = 60           # chunks waiting to be sent; more are dropped (never blocks the caller)
    TEXT_PERIOD_S = 0.25        # at most 4 chunks per second on the radio link

    def send_text(self, severity, text):
        """Queue a line for Mission Planner's Messages tab (MAVLink STATUSTEXT). Safe from ANY thread: nothing is
        sent here, pump() - in the thread that owns the link - sends it. severity: MAV_SEVERITY (6 info, 4 warning,
        3 error). Long lines are cut into 50-character chunks (continuations start with '..')."""
        text = " ".join(str(text).split())
        parts = [text[i:i + self.TEXT_CHUNK - 2] for i in range(0, len(text), self.TEXT_CHUNK - 2)] or [""]
        for i, part in enumerate(parts[:self.TEXT_MAX_CHUNKS]):
            if self.text_out.qsize() >= self.TEXT_BACKLOG:
                return
            self.text_out.put((severity, part if i == 0 else ".." + part))

    def _flush_text(self):
        if self.text_out.empty() or time.time() - self._text_t < self.TEXT_PERIOD_S:
            return
        try:
            severity, text = self.text_out.get_nowait()
        except queue.Empty:
            return
        self._text_t = time.time()
        try:
            self.m.mav.statustext_send(severity, text.encode("ascii", "replace")[:self.TEXT_CHUNK])
        except OSError:
            pass                    # a lost status line must never disturb the flight

    # ---------- message handling ----------
    def pump(self):
        """Read all pending messages, update state, send GCS heartbeat at cfg.gcs_heartbeat_hz."""
        now = time.time()
        if now - self._last_hb_sent >= 1.0 / self.cfg.gcs_heartbeat_hz:
            self.m.mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self._last_hb_sent = now
        self._flush_text()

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
            if t == "SYS_STATUS" and from_fc:   # other components (camera, ...) may send their own
                self.batt_v = None if msg.voltage_battery == 65535 else msg.voltage_battery / 1000.0
                self.batt_a = None if msg.current_battery < 0 else msg.current_battery / 100.0
            elif t == "GLOBAL_POSITION_INT" and from_fc:      # position only from the flight controller
                self.rel_alt = msg.relative_alt / 1000.0
                self.heading = None if msg.hdg == 65535 else msg.hdg / 100.0
                self.last_pos_rx = time.time()
            elif t == "LOCAL_POSITION_NED" and from_fc:
                self.lx, self.ly = msg.x, msg.y
                self.have_local = True
                self.last_pos_rx = time.time()
            elif t == "GPS_RAW_INT" and from_fc:
                self.fix_type = msg.fix_type
                self.sats = msg.satellites_visible
            elif t == "STATUSTEXT":
                print(f"[FC] {msg.text}")
                if "Radio Failsafe Cleared" in msg.text:
                    self.rc_failsafe = False
                elif "Radio Failsafe" in msg.text:
                    self.rc_failsafe = True
            elif t == "COMMAND_ACK":
                self.last_ack[msg.command] = msg.result
                if msg.result != 0:
                    print(f"[!] Command {msg.command} rejected, result={msg.result}")
            elif t == "MISSION_CURRENT" and from_fc:
                self.mission_seq = msg.seq
            elif t == "MISSION_ITEM_REACHED" and from_fc:
                self.mission_reached = msg.seq
            elif t in ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK", "MISSION_COUNT") and from_fc:
                if getattr(msg, "target_system", self.m.mav.srcSystem) != self.m.mav.srcSystem:
                    continue                    # Mission Planner's own mission traffic
                if getattr(msg, "mission_type", 0) != 0:
                    continue
                if t == "MISSION_COUNT":
                    self._fc_count = msg.count
                elif t == "MISSION_ACK":
                    if self._upload is not None:
                        self._upload_ack = msg.type
                elif self._upload is not None and 0 <= msg.seq < len(self._upload):
                    self._send_item(msg.seq)
                    self._upload_req_t = time.time()

    # ---------- AUTO mission ----------
    def _send_item(self, seq):
        it = self._upload[seq]
        p1, p2, p3, p4 = it["p"]
        self.m.mav.mission_item_int_send(
            self.m.target_system, self.m.target_component, seq, it["frame"], it["command"],
            0, 1, p1, p2, p3, p4, int(round(it["lat"] * 1e7)), int(round(it["lon"] * 1e7)), float(it["alt"]), 0)

    def upload_mission(self, items):
        """Replace the mission on the Pixhawk with items (item 0 = home placeholder, ArduPilot overwrites it).
        Raises RuntimeError if the FC does not accept it."""
        self._upload, self._upload_ack = list(items), None
        t0, last_count = time.time(), 0.0
        self._upload_req_t = 0.0
        try:
            while time.time() - t0 < MISSION_TIMEOUT_S:
                now = time.time()
                if now - max(last_count, self._upload_req_t) >= MISSION_RESEND_S:
                    self.m.mav.mission_count_send(self.m.target_system, self.m.target_component, len(items), 0)
                    last_count = now
                self.pump()
                if self._upload_ack is not None:
                    if self._upload_ack != 0:
                        raise RuntimeError(f"mission upload refused by the FC (MISSION_ACK type {self._upload_ack})")
                    print(f"[+] Mission uploaded: {len(items)} items")
                    return
                time.sleep(0.02)
            raise RuntimeError(f"mission upload: no MISSION_ACK in {MISSION_TIMEOUT_S} s")
        finally:
            self._upload = None

    def fc_mission_count(self, timeout=3.0):
        """Number of mission items on the Pixhawk (None = no answer)."""
        self._fc_count = None
        t0, last = time.time(), 0.0
        while time.time() - t0 < timeout:
            if time.time() - last >= 1.0:
                self.m.mav.mission_request_list_send(self.m.target_system, self.m.target_component, 0)
                last = time.time()
            self.pump()
            if self._fc_count is not None:
                return self._fc_count
            time.sleep(0.02)
        return None

    def set_mission_current(self, seq, timeout=4.0):
        """Make mission item seq the current one (AUTO flies to it next). Re-sent until MISSION_CURRENT shows it."""
        t0, last = time.time(), 0.0
        while time.time() - t0 < timeout:
            if time.time() - last >= SET_CURRENT_RESEND_S:
                self.m.mav.mission_set_current_send(self.m.target_system, self.m.target_component, seq)
                last = time.time()
            self.pump()
            if self.mission_seq == seq:
                return True
            time.sleep(0.02)
        print(f"[!] mission item {seq} not confirmed as current (MISSION_CURRENT {self.mission_seq})")
        return False

    def change_speed(self, speed):
        """AUTO horizontal speed (m/s). ArduPilot resets it to WPNAV_SPEED each time AUTO is entered: call it after."""
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, DO_CHANGE_SPEED, 0,
                                     1, float(speed), -1, 0, 0, 0, 0)

    def check_pilot(self):
        """Abort everything if mode is not what we expect."""
        self.pump()
        if self.rc_failsafe:
            raise PilotTookOver(
                "RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
        if self.expected_mode and self.m.flightmode != self.expected_mode:
            raise PilotTookOver(
                f"Mode is {self.m.flightmode}, expected {self.expected_mode}")

    def request_streams(self):
        """Ask the Pixhawk for the messages this script needs, at fixed rates."""
        c = self.cfg
        for msg_id, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, c.global_position_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, c.gps_raw_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, c.local_position_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, c.sys_status_hz),
                           (mavutil.mavlink.MAVLINK_MSG_ID_MISSION_CURRENT, 2.0)):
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
        return self.m.flightmode

    def armed(self):
        return bool(self.m.motors_armed())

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
        self.check_pilot()          # last look before commanding: did the pilot just switch (e.g. POSHOLD)?
        before = self.m.flightmode
        self.expected_mode = None   # check_pilot would trip while the mode is changing...
        t0, last_sent = time.time(), 0.0
        while time.time() - t0 < self.cfg.mode_change_timeout_s:
            # re-sent every 1 s until the mode is confirmed: one packet can be lost on the HM30 link
            if time.time() - last_sent >= MODE_RESEND_S:
                self.m.set_mode(self.modes[name])
                last_sent = time.time()
            self.pump()
            if self.rc_failsafe:
                raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
            if self.m.flightmode == name:
                self.expected_mode = name
                print(f"[+] Mode: {name}")
                return
            if self.m.flightmode != before:     # ...so watch for a mode that is neither old nor requested
                raise PilotTookOver(f"mode changed to {self.m.flightmode} while switching to {name}")
            time.sleep(0.05)
        raise RuntimeError(f"Could not enter {name} mode (still {self.m.flightmode})")

    def command_mode(self, name):
        """Fire-and-forget mode request, used only in emergency cleanup (as the original except-blocks)."""
        self.m.set_mode(self.modes[name])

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
            if self.m.motors_armed():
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
        print(f"[*] Takeoff to {alt} m")
        t0, last_sent = time.time(), 0.0
        while time.time() - t0 < self.cfg.takeoff_timeout_s:
            # re-sent every 3 s until the drone has left the ground: if the one command is lost the drone sits
            # armed on the ground and the flight controller disarms it by itself ("Disarmed during takeoff")
            if self.rel_alt < TAKEOFF_LEFT_GROUND_M and time.time() - last_sent >= TAKEOFF_RESEND_S:
                self.m.mav.command_long_send(
                    self.m.target_system, self.m.target_component,
                    MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt)
                last_sent = time.time()
            self.check_pilot()
            if not self.m.motors_armed():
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

    def land(self):
        print("[*] Landing ...")
        self.set_mode("LAND")
        t0 = time.time()
        while time.time() - t0 < self.cfg.land_timeout_s:
            self.check_pilot()
            if not self.m.motors_armed():
                print("[+] Landed and disarmed")
                return
            time.sleep(0.2)
        print(f"[!] Still armed after {self.cfg.land_timeout_s} s - check the drone")

    def rtl(self):
        """RTL mode: climb to RTL_ALT (check that parameter!), fly home, land. Waits for the disarm."""
        print("[*] Return to launch ...")
        self.set_mode("RTL")
        t0 = time.time()
        while time.time() - t0 < self.cfg.rtl_timeout_s:
            self.check_pilot()
            if not self.m.motors_armed():
                print("[+] Home, landed and disarmed")
                return
            time.sleep(0.2)
        print(f"[!] Still armed after {self.cfg.rtl_timeout_s} s - check the drone")


class DryRunDrone:
    """Same interface as Drone, but sends NOTHING. Prints the commands it would send and
    simulates a vehicle (mode, arming, altitude, position from the commanded velocity, heading)."""

    def __init__(self, conn_str=None, print_period=None, cfg=None):
        self.cfg = cfg or DroneConfig.load()
        conn_str = conn_str or self.cfg.conn
        print(f"[DRY-RUN] Not connecting to {conn_str}. No MAVLink message will be sent.")
        self.expected_mode = None
        self._mode = "STABILIZE"
        self._armed = False
        self.lx = self.ly = 0.0
        self.have_local = True
        self.rel_alt = 0.0
        self.heading = 0.0
        self.fix_type, self.sats = 3, 12
        self.batt_v = self.batt_a = None    # not simulated
        self.rc_failsafe = False
        self._vel = (0.0, 0.0, 0.0, 0.0)
        self._t = time.time()
        self._last_print, self._last_printed = 0.0, None
        self.print_period = print_period or self.cfg.dry_run_print_period
        self._mission, self.mission_seq, self.mission_reached = [], None, None
        self._auto_speed = 5.0                  # WPNAV_SPEED stand-in until change_speed()

    def _say(self, text):
        print(f"[DRY-RUN] would send: {text}")

    # ---------- AUTO mission (simulated) ----------
    def upload_mission(self, items):
        self._say(f"mission upload, {len(items)} items")
        self._mission, self.mission_seq, self.mission_reached = list(items), 0, None

    def fc_mission_count(self, timeout=3.0):
        return len(self._mission)

    def set_mission_current(self, seq, timeout=4.0):
        self._say(f"MISSION_SET_CURRENT {seq}")
        self.mission_seq = seq
        return True

    def change_speed(self, speed):
        self._say(f"MAV_CMD_DO_CHANGE_SPEED {speed} m/s")
        self._auto_speed = float(speed)

    def _fly_auto(self, dt):
        m, seq = self._mission, self.mission_seq or 1
        while seq < len(m) and m[seq]["command"] not in (NAV_WAYPOINT, NAV_LOITER_UNLIM):
            seq += 1
        if seq >= len(m):
            self.mission_seq = len(m) - 1           # mission complete: holds at the last waypoint
            return
        it = m[seq]
        loiter = it["command"] == NAV_LOITER_UNLIM  # flies to its point and holds there (never "reached")
        n, e = it["ne"]
        dn, de = n - self.lx, e - self.ly
        dist = math.hypot(dn, de)
        step = self._auto_speed * dt
        if dist > 0.5:
            self.heading = math.degrees(math.atan2(de, dn)) % 360.0     # WP_YAW_BEHAVIOR: nose to the waypoint
        if dist <= max(step, 0.3):
            self.lx, self.ly = n, e
            if not loiter:
                self.mission_reached = seq
                seq += 1
        else:
            self.lx += dn / dist * step
            self.ly += de / dist * step
        da = it["alt"] - self.rel_alt
        self.rel_alt += max(-1.0 * dt, min(1.0 * dt, da))
        self.mission_seq = seq

    def send_text(self, severity, text):
        pass                        # nothing is sent in a dry-run

    def pump(self):
        now = time.time()
        dt, self._t = now - self._t, now
        vx, vy, vz, yr = self._vel
        if self._mode == "AUTO" and self._armed and self._mission:
            self._fly_auto(dt)                  # velocity setpoints are ignored outside GUIDED (as ArduPilot)
        elif self._armed and self.rel_alt > 0.1:
            h = math.radians(self.heading)
            self.lx += (vx * math.cos(h) - vy * math.sin(h)) * dt
            self.ly += (vx * math.sin(h) + vy * math.cos(h)) * dt
            self.rel_alt = max(0.0, self.rel_alt - vz * dt)       # vz + = down
            self.heading = (self.heading + math.degrees(yr) * dt) % 360.0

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
        if name != self._mode:
            self._vel = (0.0, 0.0, 0.0, 0.0)   # a new mode starts from a hover
        if name == "AUTO" and not self._mission:
            raise RuntimeError("Could not enter AUTO mode (no mission)")
        self._mode = self.expected_mode = name

    def command_mode(self, name):
        self._say(f"SET_MODE {name}")
        self._mode = name
        self._vel = (0.0, 0.0, 0.0, 0.0)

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
        self._vel = (vx, vy, vz, yaw_rate)
        now = time.time()
        cmd = tuple(round(v, 2) for v in self._vel)
        if cmd != self._last_printed or now - self._last_print >= self.print_period:
            self._say(f"SET_POSITION_TARGET_LOCAL_NED BODY_OFFSET_NED mask={VEL_YAWRATE_MASK} "
                      f"vx={vx:+.2f} vy={vy:+.2f} vz={vz:+.2f} m/s yaw_rate={yaw_rate:+.3f} rad/s")
            self._last_print, self._last_printed = now, cmd

    def land(self):
        self.set_mode("LAND")
        self._vel = (0.0, 0.0, 0.0, 0.0)
        self.rel_alt, self._armed = 0.0, False
        print("[DRY-RUN] simulated landing + disarm")

    def rtl(self):
        self.set_mode("RTL")
        self._vel = (0.0, 0.0, 0.0, 0.0)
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
