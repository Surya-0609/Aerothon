"""
fly_mission.py  --  SkyScan: GUIDED zigzag over the open surface with live red-zone avoidance, then RTL.
ArduCopter over MAVLink (pymavlink). Runs alongside Mission Planner (we use GCS id 254).

    python fly_mission.py --dry-run                 # plan + print only, never connects or arms
    python fly_mission.py                           # real flight (types GO to start)
    python fly_mission.py --sim-camera --yes        # SITL / fake vehicle: synthetic camera from KNOWN_RED_ZONES
    python fly_mission.py --show                    # live debug window with the detection overlay
    python fly_mission.py --plot-log output/flight_log.csv    # overlay a flown track on the plan
    python fly_mission.py --camera-test             # camera + detector only (gimbal pointed down)
    python fly_mission.py --latency-test            # measure the video delay -> VIDEO_LATENCY_S

Sequence: pre-flight checks -> GUIDED -> arm -> take off to TAKEOFF_ALT_M -> climb/descend to
SEARCH_ALT_M at HOME -> transit to lane 1 -> zigzag with avoidance -> safe exit point -> RTL.

Safety layer (checked every loop). HOLD_MODE = POSHOLD (config.py): the pilot takes over with the sticks.
  * mode leaves GUIDED (pilot / FC failsafe / fence) -> stop commanding at once, exit
  * closer than REDZONE_ABORT_DISTANCE_M to the zone -> HOLD_MODE, exit
  * beyond MAX_DISTANCE_FROM_HOME_M / above MAX_ALT_M -> HOLD_MODE, exit
  * GPS 3D fix lost                                  -> stop commanding, exit (ArduPilot failsafes act)
  * waypoint / leg timeout                           -> HOLD_MODE, exit
  * camera lost > CAMERA_LOST_S -> hover; continue only along mapped red-zone-free legs, else HOLD_MODE
    (frames taken while the gimbal is measured off GIMBAL_PITCH_DEG count as "camera lost")
  * Ctrl+C                                           -> HOLD_MODE, exit
  * battery: NOT checked here -- the FC battery failsafe (Mission Planner) switches to RTL / LAND, the
    script sees the mode change (first rule) and stops commanding
  * a GCS heartbeat is sent every second
Mode, arm and take-off commands are re-sent until the autopilot answers (the HM30 link loses packets).
The video reader runs in its own process (video.py) and the --show window in its own thread, so neither
can be starved by -- or hold up -- the control loop.
Every loop is written to output/flight_log.csv (position, state, command, detections, decision).
"""
import argparse
import csv
import math
import os
import queue
import shutil
import signal
import sys
import threading
import time

import cv2
import numpy as np
from pymavlink import mavutil

import config as cfg
import geo_utils as G
from avoidance import MissionController
from camera import Camera, Pose, PoseBuffer, SyntheticCamera
from gimbal import SiyiGimbal, make_gimbal
from path_planner import (Field, PlanError, check_plan, initial_plan, known_zone_geometry, out_path,
                          plot_plan, print_plan, read_track, write_files)
from redzone import RedZoneDetector
from video import open_stream

MAV = mavutil.mavlink
# velocity + absolute yaw, ignore position / acceleration / yaw rate
VEL_YAW_MASK = 0b0000_1001_1100_0111


class Abort(Exception):
    def __init__(self, msg, mode=None):
        super().__init__(msg)
        self.mode = mode


class PilotTookOver(Exception):
    pass


# =====================================================================================
# MAVLink vehicle (same connection pattern as set_mode.py)
# =====================================================================================
class Vehicle:
    def __init__(self, conn, frame, timeout=30):
        print(f"Connecting to {conn} ...")
        self.m = mavutil.mavlink_connection(conn, source_system=cfg.SOURCE_SYSTEM_ID)
        self.frame = frame
        self.last_hb_sent = 0.0
        t0 = time.time()
        skipped = set()
        while time.time() - t0 < timeout:
            # udpout links only learn our address once we send -> heartbeat first
            self.m.mav.heartbeat_send(MAV.MAV_TYPE_GCS, MAV.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            hb = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            if hb is None:
                continue
            if self._is_autopilot(hb):
                self.fc_sys, self.fc_comp = hb.get_srcSystem(), hb.get_srcComponent()
                self.m.target_system, self.m.target_component = self.fc_sys, self.fc_comp
                # mode names from THIS heartbeat (pymavlink would otherwise use the last one it saw)
                self.modes = mavutil.mode_mapping_byname(hb.type) or {}
                break
            key = (hb.get_srcSystem(), hb.get_srcComponent(), hb.type, hb.autopilot)
            if key not in skipped:          # another GCS / camera / gimbal on the same link
                skipped.add(key)
                print(f"  ignoring heartbeat from system {key[0]}, component {key[1]} (type {key[2]}, "
                      f"autopilot {key[3]}) -- not the flight controller")
        else:
            raise Abort("no heartbeat from the ArduPilot flight controller (system ?, component 1) -- check "
                        "CONNECTION_STRING, the HM30 link and power" + (" (only other devices answered)" if skipped
                                                                         else ""))
        if "GUIDED" not in self.modes:
            raise Abort("no GUIDED mode reported -- is this ArduCopter?")
        self.custom_mode, self.armed = hb.custom_mode, bool(hb.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
        self.lat = self.lon = None
        self.rel_alt = 0.0
        self.vn = self.ve = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self.t_pos = self.t_att = None
        self.fix_type, self.sats, self.hdop = 0, 0, 99.0
        self.batt_v = None
        self.ekf_flags = None
        self.params = {}
        self.acks = {}
        self.texts = []
        self.last_fc_hb = time.time()
        print(f"Heartbeat from system {self.fc_sys}, component {self.fc_comp}, mode {self.mode_name()}")

    NOT_VEHICLES = {getattr(MAV, n) for n in ("MAV_TYPE_GCS", "MAV_TYPE_GIMBAL", "MAV_TYPE_CAMERA",
                                              "MAV_TYPE_ONBOARD_CONTROLLER", "MAV_TYPE_ADSB",
                                              "MAV_TYPE_ANTENNA_TRACKER", "MAV_TYPE_SERVO", "MAV_TYPE_ODID",
                                              "MAV_TYPE_GENERIC") if hasattr(MAV, n)}

    @classmethod
    def _is_autopilot(cls, hb):
        """Only the ArduPilot flight controller itself: autopilot ArduPilot, component 1, a vehicle type.
        (28-10: a GCS on the HM30 link, system 250 / component 190, was taken for the drone.)"""
        return (hb.autopilot == MAV.MAV_AUTOPILOT_ARDUPILOTMEGA and hb.get_srcComponent() == MAV.MAV_COMP_ID_AUTOPILOT1
                and hb.type not in cls.NOT_VEHICLES)

    # ---- messages ---------------------------------------------------------------------
    def mode_name(self, num=None):
        num = self.custom_mode if num is None else num
        for k, v in self.modes.items():
            if v == num:
                return k
        return str(num)

    def pump(self):
        now = time.time()
        if now - self.last_hb_sent >= 1.0:
            self.m.mav.heartbeat_send(MAV.MAV_TYPE_GCS, MAV.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self.last_hb_sent = now
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            self._handle(msg)

    def _handle(self, msg):
        if msg.get_srcSystem() != self.fc_sys:
            return
        t = msg.get_type()
        now = time.monotonic()
        if t == "HEARTBEAT":
            if msg.get_srcComponent() == self.fc_comp and msg.autopilot != MAV.MAV_AUTOPILOT_INVALID:
                self.custom_mode = msg.custom_mode
                self.armed = bool(msg.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
                self.last_fc_hb = time.time()
        elif t == "GLOBAL_POSITION_INT":
            self.lat, self.lon = msg.lat / 1e7, msg.lon / 1e7
            self.rel_alt = msg.relative_alt / 1000.0
            self.vn, self.ve = msg.vx / 100.0, msg.vy / 100.0
            self.t_pos = now
        elif t == "ATTITUDE":
            self.roll, self.pitch, self.yaw = msg.roll, msg.pitch, msg.yaw
            self.t_att = now
        elif t == "GPS_RAW_INT":
            self.fix_type, self.sats = msg.fix_type, msg.satellites_visible
            self.hdop = msg.eph / 100.0 if msg.eph != 65535 else 99.0
        elif t == "SYS_STATUS":
            self.batt_v = msg.voltage_battery / 1000.0 if msg.voltage_battery != 65535 else None
        elif t == "EKF_STATUS_REPORT":
            self.ekf_flags = msg.flags
        elif t == "PARAM_VALUE":
            self.params[msg.param_id.rstrip("\x00") if isinstance(msg.param_id, str) else msg.param_id] = msg.param_value
        elif t == "COMMAND_ACK":
            self.acks[msg.command] = msg.result
        elif t == "STATUSTEXT":
            self.texts.append(msg.text)
            print(f"  [autopilot] {msg.text}")

    def request_streams(self):
        for msg_id, hz in ((MAV.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10), (MAV.MAVLINK_MSG_ID_ATTITUDE, 20),
                           (MAV.MAVLINK_MSG_ID_GPS_RAW_INT, 2), (MAV.MAVLINK_MSG_ID_SYS_STATUS, 1),
                           (MAV.MAVLINK_MSG_ID_EKF_STATUS_REPORT, 1)):
            self.m.mav.command_long_send(self.fc_sys, self.fc_comp, MAV.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def fetch_params(self, names, timeout=3.0, tries=3):
        # radio links drop the odd PARAM_VALUE -> ask again for whatever is still missing
        for _ in range(tries):
            missing = [n for n in names if n not in self.params]
            if not missing:
                break
            for n in missing:
                self.m.mav.param_request_read_send(self.fc_sys, self.fc_comp, n.encode(), -1)
            t0 = time.time()
            while time.time() - t0 < timeout and not all(n in self.params for n in names):
                self.pump()
                time.sleep(0.05)
        return {n: self.params.get(n) for n in names}

    # ---- state ------------------------------------------------------------------------
    def pose(self):
        if self.lat is None:
            return None
        p = self.frame.latlon_to_local([self.lat, self.lon])
        v = self.frame.ned_vec_to_local([self.vn, self.ve])
        return Pose(time.monotonic(), float(p[0]), float(p[1]), self.rel_alt, self.roll, self.pitch, self.yaw,
                    float(v[0]), float(v[1]))

    def ekf_ok(self):
        if self.ekf_flags is None:
            return False
        need = (MAV.EKF_ATTITUDE | MAV.EKF_VELOCITY_HORIZ | MAV.EKF_POS_HORIZ_ABS | MAV.EKF_POS_VERT_ABS)
        return (self.ekf_flags & need) == need and not (self.ekf_flags & MAV.EKF_CONST_POS_MODE)

    # ---- commands ---------------------------------------------------------------------
    def set_mode(self, name, timeout=5.0):
        """Switch mode and wait until the heartbeat shows it. The request is re-sent every 0.5 s: one lost
        packet on the radio link must not fail the change (27-10: 'Could not enter LAND mode').
        If a THIRD mode appears meanwhile (pilot's RC switch / FC failsafe), stop at once: never override it."""
        name = name.upper()
        want = self.modes[name]
        before = self.custom_mode
        self.acks.pop(MAV.MAV_CMD_DO_SET_MODE, None)
        t0, t_sent = time.time(), 0.0
        while time.time() - t0 < timeout:
            if time.time() - t_sent >= 0.5:
                self.m.mav.command_long_send(self.fc_sys, self.fc_comp, MAV.MAV_CMD_DO_SET_MODE, 0,
                                             MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, want, 0, 0, 0, 0, 0)
                t_sent = time.time()
            self.pump()
            if self.custom_mode not in (before, want):
                raise PilotTookOver(f"mode changed to {self.mode_name()} while switching to {name}")
            res = self.acks.get(MAV.MAV_CMD_DO_SET_MODE)
            if res is not None and res != MAV.MAV_RESULT_ACCEPTED:
                raise Abort(f"autopilot rejected mode {name} (result {res})")
            if self.custom_mode == want:
                print(f"Mode is now {name}")
                return
            time.sleep(0.05)
        raise Abort(f"timeout: mode did not change to {name} (still {self.mode_name()})")

    def send_mode_nowait(self, name):
        try:
            self.m.mav.command_long_send(self.fc_sys, self.fc_comp, MAV.MAV_CMD_DO_SET_MODE, 0,
                                         MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, self.modes[name], 0, 0, 0, 0, 0)
        except Exception:
            pass

    def send_mode_confirmed(self, name, timeout=2.0):
        """Abort path: re-send the mode every 0.3 s until a heartbeat shows it (one lost packet must not
        leave the drone in GUIDED). Gives up quietly after `timeout`; never raises.
        Only from GUIDED (our mode): if the pilot / FC already chose another mode, nothing is sent."""
        try:
            self.pump()
        except Exception:
            pass
        start = self.mode_name()
        if start not in ("GUIDED", name):
            print(f"mode is {start} (pilot / FC failsafe) -- not sending {name}")
            return False
        t0 = t_sent = time.time()
        self.send_mode_nowait(name)
        while time.time() - t0 < timeout:
            try:
                self.pump()
                if self.mode_name() == name:
                    print(f"Mode is now {name}")
                    return True
                if self.mode_name() not in (start, name):
                    print(f"mode changed to {self.mode_name()} (pilot / FC failsafe) -- not overriding it")
                    return False
            except Exception:
                pass
            if time.time() - t_sent >= 0.3:
                t_sent = time.time()
                self.send_mode_nowait(name)
            time.sleep(0.02)
        print(f"WARNING: {name} not confirmed within {timeout:.0f} s -- take over with the transmitter")
        return False

    def arm(self, timeout=10.0):
        """Arm; the command is re-sent every 2 s until the autopilot answers it (lost packets)."""
        cmd = MAV.MAV_CMD_COMPONENT_ARM_DISARM
        self.acks.pop(cmd, None)
        t0, t_sent = time.time(), 0.0
        while time.time() - t0 < timeout:
            if cmd not in self.acks and time.time() - t_sent >= 2.0:
                self.m.mav.command_long_send(self.fc_sys, self.fc_comp, cmd, 0, 1, 0, 0, 0, 0, 0, 0)
                t_sent = time.time()
            self.pump()
            if self.armed:
                print("Armed")
                return
            res = self.acks.get(cmd)
            if res is not None and res != MAV.MAV_RESULT_ACCEPTED:
                raise Abort(f"autopilot REFUSED to arm (result {res}) -- the reason is in the [autopilot] "
                            f"PreArm messages above / Mission Planner > Messages")
            time.sleep(0.05)
        if self.acks.get(cmd) is None:
            raise Abort("arming failed -- the autopilot never answered the arm command (link dropping packets?)")
        raise Abort("arming failed -- the arm command was accepted but no armed heartbeat arrived")

    def takeoff(self, alt, guard, timeout=40.0):
        """Take off; the command is re-sent every 1 s until the autopilot answers it."""
        print(f"Take-off to {alt} m")
        cmd = MAV.MAV_CMD_NAV_TAKEOFF
        self.acks.pop(cmd, None)
        t0, t_sent = time.time(), 0.0
        while time.time() - t0 < timeout:
            if cmd not in self.acks and time.time() - t_sent >= 1.0:
                self.m.mav.command_long_send(self.fc_sys, self.fc_comp, cmd, 0, 0, 0, 0, 0, 0, 0, alt)
                t_sent = time.time()
            self.pump()
            guard()
            res = self.acks.get(cmd)
            if res is not None and res != MAV.MAV_RESULT_ACCEPTED:
                raise Abort(f"autopilot rejected the take-off (result {res})", mode="LAND")
            if not self.armed:
                raise Abort("disarmed during take-off")
            if self.rel_alt >= alt * 0.95:
                print(f"Reached {self.rel_alt:.2f} m")
                return
            time.sleep(0.05)
        raise Abort("take-off timeout", mode="LAND")

    def send_velocity(self, v_local, vz_up, yaw_deg):
        vn, ve = self.frame.local_vec_to_ned(v_local)
        self.m.mav.set_position_target_local_ned_send(
            0, self.fc_sys, self.fc_comp, MAV.MAV_FRAME_LOCAL_NED, VEL_YAW_MASK,
            0, 0, 0, float(vn), float(ve), float(-vz_up), 0, 0, 0, math.radians(yaw_deg), 0)


# =====================================================================================
# Cameras
# =====================================================================================
class SimCamera:
    """--sim-camera: renders KNOWN_RED_ZONES from the telemetry pose (for SITL / the fake vehicle).
    Frames are held back by VIDEO_LATENCY_S like a real stream."""

    def __init__(self, detector, frame, get_pose, fps=10.0, drop=None):
        self.scene = SyntheticCamera(detector.cam, frame, cfg.KNOWN_RED_ZONES, cfg.RED_ZONE_SIZE_M, cfg.RED_BORDER_M,
                                     cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_STABILIZED)
        self.get_pose = get_pose
        self.frames = []
        self.lock = threading.Lock()
        self.fps, self.drop = fps, drop
        self.t0 = time.monotonic()
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            t = time.monotonic()
            p = self.get_pose()
            dropped = self.drop and self.drop[0] <= t - self.t0 <= self.drop[1]
            if p is not None and not dropped:
                img = self.scene.render(p, t=t)
                with self.lock:
                    self.frames.append((t, img))
            time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - t)))

    def ready(self):
        with self.lock:
            return bool(self.frames)

    def get(self):
        now = time.monotonic()
        with self.lock:
            due = [f for f in self.frames if f[0] + cfg.VIDEO_LATENCY_S <= now]
            self.frames = [f for f in self.frames if f[0] + cfg.VIDEO_LATENCY_S > now]
        if not due:
            return None
        t_cap, img = due[-1]
        return t_cap, now, img

    def close(self):
        self.run = False


# =====================================================================================
# Pre-flight
# =====================================================================================
def preflight(veh, fld, gim=None):
    rows = []

    def row(name, ok, value, level="FAIL"):
        rows.append((name, "PASS" if ok else level, value))

    t0 = time.time()
    while time.time() - t0 < 10 and (veh.lat is None or veh.batt_v is None or veh.ekf_flags is None):
        veh.pump()
        time.sleep(0.05)
    p = veh.pose()
    dist = float(np.linalg.norm(p.xy - fld.home)) if p else float("inf")
    row("distance to HOME", dist <= cfg.HOME_MAX_DISTANCE_M, f"{dist:.1f} m (max {cfg.HOME_MAX_DISTANCE_M})")
    row("GPS 3D fix", veh.fix_type >= 3, f"fix_type {veh.fix_type}")
    row("satellites", veh.sats >= cfg.MIN_SATELLITES, f"{veh.sats} (min {cfg.MIN_SATELLITES})")
    row("HDOP", veh.hdop <= cfg.MAX_HDOP, f"{veh.hdop:.2f} (max {cfg.MAX_HDOP})")
    bv = veh.batt_v
    rows.append(("battery (FC failsafe is in charge)", "INFO", f"{bv if bv is None else round(bv, 2)} V"))
    row("EKF", veh.ekf_ok(), f"flags {veh.ekf_flags}")
    row("disarmed", not veh.armed, "armed!" if veh.armed else "disarmed")
    row(f"HOLD_MODE {cfg.HOLD_MODE} available", cfg.HOLD_MODE in veh.modes, "abort / Ctrl+C switch to it")
    row("on the ground", abs(veh.rel_alt) < 1.0, f"rel alt {veh.rel_alt:.2f} m", level="WARN")
    names = ["FS_THR_ENABLE", "FS_GCS_ENABLE", "BATT_FS_LOW_ACT", "FENCE_ENABLE", "FENCE_TYPE", "FENCE_ACTION",
             "RTL_ALT", "RTL_SPEED"]
    P = veh.fetch_params(names)
    row("FS_THR_ENABLE (RC failsafe)", bool(P["FS_THR_ENABLE"]), P["FS_THR_ENABLE"])
    row("FS_GCS_ENABLE (GCS failsafe)", bool(P["FS_GCS_ENABLE"]), P["FS_GCS_ENABLE"], level="WARN")
    # the script has no battery check of its own: the FC failsafe must be on
    row("BATT_FS_LOW_ACT (battery failsafe)", bool(P["BATT_FS_LOW_ACT"]), P["BATT_FS_LOW_ACT"])
    fence_poly = P["FENCE_ENABLE"] and P["FENCE_TYPE"] is not None and int(P["FENCE_TYPE"]) & 4
    row("FENCE_* (polygon must include HOME)", not fence_poly,
        f"ENABLE {P['FENCE_ENABLE']} TYPE {P['FENCE_TYPE']} ACTION {P['FENCE_ACTION']}"
        + (" -- check the uploaded polygon is output/fence_backstop.waypoints (HOME + field), not the "
           "field alone, or it breaches at take-off" if fence_poly else ""), level="WARN")
    rtl = P["RTL_ALT"]                  # your own choice in Mission Planner: shown, not checked
    rows.append(("RTL_ALT (your setting)", "INFO", f"{rtl if rtl is None else rtl / 100.0} m"))
    rs = P["RTL_SPEED"]
    row("RTL_SPEED", rs is not None and (rs == 0 or rs / 100.0 <= 5.0), f"{rs} cm/s (0 = WPNAV_SPEED)", level="WARN")
    if gim is not None:
        gim.wait_on_target(6.0)
        g_ok, g_txt = gim.status()
        row("gimbal pointing down", bool(g_ok), g_txt, level="FAIL" if g_ok is False else "WARN")
    print("-" * 78)
    print("PRE-FLIGHT CHECKS")
    for n, r, v in rows:
        print(f"  {r:4s}  {n:38s} {v}")
    fails = [n for n, r, _ in rows if r == "FAIL"]
    print("-" * 78)
    return fails


# =====================================================================================
# Main
# =====================================================================================
def overlay_track(fld, res, log_csv, fname):
    track = read_track(log_csv)
    reds, outers, keepouts = known_zone_geometry(cfg) if cfg.KNOWN_RED_ZONES else ([], [], [])
    plot_plan(fld, res, cfg, fname, outers, keepouts, track=track, title=f"flown track: {os.path.basename(log_csv)}")
    print(f"wrote {fname}")


def disable_quickedit():
    """Windows: a click / text selection in the terminal (QuickEdit) PAUSES every program printing to it -- the
    mission loop (no more setpoints) and the video reader process (same console) would freeze at their next
    print. Switched off while the script runs, restored at exit."""
    if os.name != "nt":
        return
    try:
        import atexit
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)                         # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return                                      # not a console (redirected, IDE)
        old = mode.value
        k.SetConsoleMode(h, (old & ~0x0040) | 0x0080)   # clear ENABLE_QUICK_EDIT_MODE, set ENABLE_EXTENDED_FLAGS
        atexit.register(lambda: k.SetConsoleMode(h, old))
    except Exception:
        pass


def main():
    disable_quickedit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="plan and print only (never connects or arms)")
    ap.add_argument("--yes", action="store_true", help="skip the GO prompt (SITL / tests)")
    ap.add_argument("--sim-camera", action="store_true", help="synthetic frames from KNOWN_RED_ZONES")
    ap.add_argument("--sim-camera-drop", nargs=2, type=float, metavar=("T0", "T1"),
                    help="(test) no sim frames between T0 and T1 s after start")
    ap.add_argument("--show", action="store_true", help="live debug window")
    ap.add_argument("--conn", default=cfg.CONNECTION_STRING)
    ap.add_argument("--log", default="flight_log.csv", help="log file name inside OUTPUT_DIR")
    ap.add_argument("--plot-log", help="overlay this flight_log.csv on the plan and exit")
    ap.add_argument("--no-plan-files", action="store_true", help="(tests) do not rewrite plan.png / mission files")
    ap.add_argument("--camera-test", action="store_true",
                    help="live camera + red-zone detector only; never connects to or arms the drone")
    ap.add_argument("--cam-height", type=float, default=10.0,
                    help="--camera-test: assumed camera height in m (scale model: real height x 10)")
    ap.add_argument("--no-gimbal", action="store_true", help="--camera-test: do not move the gimbal")
    ap.add_argument("--latency-test", action="store_true",
                    help="measure the video delay by moving the gimbal (never connects to the drone)")
    ap.add_argument("--video-backend", choices=("auto", "pyav", "opencv"), help="override VIDEO_BACKEND")
    args = ap.parse_args()
    if args.video_backend:
        cfg.VIDEO_BACKEND = args.video_backend
    if args.latency_test:
        return latency_test()
    if args.camera_test:
        return camera_test(args.cam_height, not args.no_gimbal)

    try:
        fld = Field(cfg)
        res = initial_plan(fld, cfg)
        problems, pct = check_plan(fld, res, cfg)
    except PlanError as e:
        sys.exit(f"PLAN ERROR: {e}")
    if args.plot_log:
        return overlay_track(fld, res, args.plot_log, out_path(cfg, "plan_with_track.png"))
    print_plan(fld, res, cfg, pct, problems)
    if not args.no_plan_files:
        write_files(fld, res, cfg)
        plot_plan(fld, res, cfg, out_path(cfg, "plan.png"))
    if problems:
        sys.exit("refusing to fly: the plan check failed")
    if args.dry_run:
        if cfg.KNOWN_RED_ZONES:
            reds, outers, kos = known_zone_geometry(cfg)
            r2 = initial_plan(fld, cfg, kos)
            p2, pct2 = check_plan(fld, r2, cfg, kos)
            print("\nDRY RUN with KNOWN_RED_ZONES (what the plan becomes once the zone is mapped):")
            print_plan(fld, r2, cfg, pct2, p2)
            plot_plan(fld, r2, cfg, out_path(cfg, "plan_known_zones.png"), outers, kos)
            write_files(fld, r2, cfg, outers, kos, prefix="known_zones_")
        print("dry run: nothing was armed.")
        return

    if os.name == "nt":                       # Ctrl+Break (e.g. from the test harness) -> same as Ctrl+C
        def _brk(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, _brk)

    log_path = out_path(cfg, args.log)
    veh = cam = gim = None
    logf = None
    disp = Display() if args.show else None
    preview_stop = threading.Event()            # set when the flight loop takes over the camera
    state = {"we_set_mode": None}
    try:
        veh = Vehicle(args.conn, fld.frame)
        veh.request_streams()
        if not args.sim_camera:
            gim = make_gimbal(cfg, veh)
            print(f"gimbal: {cfg.GIMBAL_CONTROL}, commanded pitch {cfg.GIMBAL_PITCH_DEG:+.0f} deg")
        fails = preflight(veh, fld, gim)
        if fails:
            raise Abort("pre-flight FAILED: " + ", ".join(fails))
        cam_full = Camera.load(cfg.CALIBRATION_DIR)
        det = RedZoneDetector(cfg, cam_full, fld.frame)
        det.set_fence(fld.fence)
        poses = PoseBuffer(1.0)
        latest = {"pose": None}
        if args.sim_camera:
            cam = SimCamera(det, fld.frame, lambda: latest["pose"], drop=args.sim_camera_drop)
            print(f"camera: SYNTHETIC ({len(cfg.KNOWN_RED_ZONES)} known zones)")
        else:
            cam = open_stream(cfg)
            print(f"camera: {cfg.CAMERA_RTSP_URL} ({cam.name} reader, VIDEO_LATENCY_S {cfg.VIDEO_LATENCY_S})")
        t0 = time.time()
        while time.time() - t0 < 15:
            veh.pump()
            latest["pose"] = veh.pose()
            if latest["pose"] is not None and cam.ready():
                break
            time.sleep(0.05)
        else:
            raise Abort("no camera frame within 15 s -- refusing to fly without red-zone detection")
        print(f"camera OK; plan: {len(res.legs)} legs, {len(fld.lanes)} lanes; log -> {log_path}")
        if not args.show:
            print("  (no video window -- start with --show to see the camera and the detections)")
        else:                                   # live picture already at the GO prompt and during take-off
            def _preview():
                while not preview_stop.is_set():
                    pf = cam.get()
                    if pf is None:
                        time.sleep(0.02)
                        continue
                    g = gim.status()[1] if gim is not None else ""
                    disp.submit(pf[2], [], f"PREVIEW - not detecting yet   gimbal {g}", 0)
            threading.Thread(target=_preview, daemon=True).start()
        if not args.yes and input("Type GO to arm and fly: ").strip() != "GO":
            raise Abort("not confirmed")

        def guard():
            if state["we_set_mode"] and veh.mode_name() != state["we_set_mode"]:
                raise PilotTookOver(f"mode changed to {veh.mode_name()}")

        veh.set_mode("GUIDED")
        state["we_set_mode"] = "GUIDED"
        veh.arm()
        veh.takeoff(cfg.TAKEOFF_ALT_M, guard)

        ctl = MissionController(cfg, fld)
        preview_stop.set()                      # from here on the flight loop reads (and shows) the frames
        logf = open(log_path, "w", newline="")
        w = csv.writer(logf)
        w.writerow(["t_s", "state", "leg", "leg_kind", "lane", "x_m", "y_m", "alt_m", "yaw_deg", "lat", "lon",
                    "gs_ms", "vx_cmd", "vy_cmd", "vz_cmd", "n_blobs", "n_accepted", "zones", "mode", "batt_v",
                    "note", "decision", "frame_age_s", "rx_fps"])
        t_start = time.monotonic()
        next_ctl = 0.0
        n_dec = 0
        last_frame_info = (0, 0)
        gimbal_bad_since = None
        last_rx_t, video_gap = t_start, False        # last frame from the reader (gimbal OK or not)
        while True:
            veh.pump()
            guard()
            now = time.monotonic()
            pose = veh.pose()
            latest["pose"] = pose
            poses.add(pose)
            # ---- safety layer (MAVLink side) --------------------------------------------
            if veh.fix_type < 3:
                raise Abort("GPS 3D fix lost -- stopped commanding, ArduPilot failsafe in charge", mode=None)
            if not veh.armed:
                raise Abort("disarmed in flight", mode=None)
            # ---- camera -> detector -> zone map -------------------------------------------
            f = cam.get()
            if f is not None:
                if video_gap:
                    print(f"  video: frames again after {now - last_rx_t:.1f} s")
                last_rx_t, video_gap = now, False
            elif not video_gap and now - last_rx_t > 1.0:
                video_gap = True
                print(f"  video: NO new frame for {now - last_rx_t:.1f} s (reader {getattr(cam, 'rx_fps', 0.0):.1f} fps) -- the "
                      f"stream from the camera stopped, or every frame was dropped as corrupt")
            if gim is not None:
                gim.tick()
                g_ok, g_txt = gim.status()
                if g_ok is False:             # measured off target: the ground projection would be wrong
                    if gimbal_bad_since is None:
                        gimbal_bad_since = now
                        print(f"  gimbal OFF target ({g_txt}) -- frames ignored (camera-lost fallback)")
                    if f is not None and disp:          # still show the live picture, marked as not used
                        disp.submit(f[2], [], f"{ctl.state}  GIMBAL OFF ({g_txt}) - frame NOT used",
                                    len(ctl.zmap.zones))
                    f = None
                elif gimbal_bad_since is not None:
                    print(f"  gimbal back on target after {now - gimbal_bad_since:.1f} s")
                    gimbal_bad_since = None
            if f is not None:
                t_cap, t_rx, img = f
                pc = poses.at(t_cap) or pose
                dets, und, mask, fp = det.detect(img, pc)
                ctl.on_frame(t_rx - t_start, pc, dets, fp)
                last_frame_info = (len(dets), sum(d.accepted for d in dets))
                if disp:
                    disp.submit(und, dets, ctl.state, len(ctl.zmap.zones))
            # ---- controller ------------------------------------------------------------------
            if now >= next_ctl:
                next_ctl = now + 1.0 / cfg.CONTROL_RATE_HZ
                cmd = ctl.step(now - t_start, pose)
                if cmd.mode:
                    state["we_set_mode"] = cmd.mode
                    veh.set_mode(cmd.mode)
                elif not cmd.stop_commanding:
                    veh.send_velocity([cmd.vx, cmd.vy], cmd.vz, cmd.yaw_deg)
                L = ctl.legs[ctl.k] if ctl.k < len(ctl.legs) else None
                dec = "; ".join(d["text"] for d in ctl.decisions[n_dec:])
                n_dec = len(ctl.decisions)
                w.writerow([f"{now - t_start:.2f}", ctl.state, ctl.k, L.kind if L else "", "" if not L or L.lane is None
                            else L.lane + 1, f"{pose.x:.3f}", f"{pose.y:.3f}", f"{pose.z:.2f}",
                            f"{math.degrees(pose.yaw):.1f}", f"{veh.lat:.8f}", f"{veh.lon:.8f}",
                            f"{pose.groundspeed:.2f}", f"{cmd.vx:.2f}", f"{cmd.vy:.2f}", f"{cmd.vz:.2f}",
                            last_frame_info[0], last_frame_info[1], len(ctl.zmap.zones), veh.mode_name(),
                            veh.batt_v, cmd.note, dec, f"{now - last_rx_t:.2f}", f"{getattr(cam, 'rx_fps', 0.0):.1f}"])
                if ctl.state == "ABORT":
                    raise Abort(ctl.abort_reason, mode=cmd.mode)
                if ctl.state == "DONE":
                    print("Search complete -> RTL")
                    break
            time.sleep(0.005)
        # ---- RTL: monitor until landed --------------------------------------------------------
        t_rtl = time.time()
        while time.time() - t_rtl < 180:
            veh.pump()
            p = veh.pose()
            if logf:
                w.writerow([f"{time.monotonic() - t_start:.2f}", "RTL", "", "", "", f"{p.x:.3f}", f"{p.y:.3f}",
                            f"{p.z:.2f}", f"{math.degrees(p.yaw):.1f}", f"{veh.lat:.8f}", f"{veh.lon:.8f}",
                            f"{p.groundspeed:.2f}", "", "", "", "", "", "", veh.mode_name(), veh.batt_v, "", "",
                            "", ""])
            if not veh.armed:
                print("Landed and disarmed. MISSION COMPLETE")
                break
            if veh.mode_name() != "RTL":
                print(f"mode changed to {veh.mode_name()} during RTL -- pilot has control")
                break
            time.sleep(0.2)
        print_summary(ctl)
    except PilotTookOver as e:
        print(f"\nPILOT TOOK OVER ({e}; pilot or FC failsafe). Stopped commanding, nothing more is sent.")
    except KeyboardInterrupt:
        print(f"\nCtrl+C -> {cfg.HOLD_MODE}")
        if veh:
            veh.send_mode_confirmed(cfg.HOLD_MODE)
    except Abort as e:
        print(f"\nABORT: {e}" + (f" -> {e.mode}" if e.mode else " (no mode change sent)"))
        if veh and e.mode and veh.armed:
            veh.send_mode_confirmed(e.mode)
    finally:
        preview_stop.set()
        if cam:
            cam.close()
        if gim:
            gim.close()
        if logf:
            logf.close()
            print(f"log: {log_path}")
        if disp:
            disp.close()


def print_summary(ctl):
    print("-" * 78)
    print("DECISIONS")
    for d in ctl.decisions:
        if d["kind"] != "map" or "CONFIRMED" in d["text"]:
            print(f"  {d['t']:8.2f}  {d['state']:9s} {d['kind']:9s} {d['text']}")
    for ln, lst in sorted(ctl.blocked.items()):
        for b in lst:
            print(f"  BLOCKED lane {ln + 1}: {b[3]}")
    print(f"  zones mapped: {len(ctl.zmap.zones)}; stops: {ctl.n_stops}")


def camera_test(height_m, use_gimbal=True):
    """--camera-test: live A8 mini stream + red-zone detector only. Never connects to the drone.
    The camera is assumed to look straight down from `height_m` metres. Indoors, use a scale model:
    hold the camera 1.0 m above a 30.5 cm red square and pass --cam-height 10 (1:10, same pixels)."""
    from camera import Pose
    cam_full = Camera.load(cfg.CALIBRATION_DIR)
    det = RedZoneDetector(cfg, cam_full, G.FieldFrame(cfg.HOME_LAT, cfg.HOME_LON, (0.0, 0.0), 0.0))
    gim = make_gimbal(cfg) if use_gimbal else None
    if gim is not None:
        print(f"  gimbal: {cfg.GIMBAL_CONTROL}, pointing to pitch {cfg.GIMBAL_PITCH_DEG:+.0f} deg ...")
        gim.wait_on_target(6.0)
        print(f"  gimbal: {gim.status()[1]}")
    cam = open_stream(cfg)
    print(f"camera test: {cfg.CAMERA_RTSP_URL} ({cam.name} reader), assumed height {height_m} m, nadir. "
          f"Press q in the window to quit.")
    print("  blob position is in metres from the image centre: +x = image up (forward), +y = image left")
    print("  CLICK a pixel in the window to print its colour (tune RED_HSV_RANGES / RED_MIN_RATIO)")
    win = "SkyScan camera test (green = accepted, orange = rejected)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)     # do not hide behind the editor
    except cv2.error:
        pass
    shown = {"img": None}

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and shown["img"] is not None:
            bb, gg, rr = (int(v) for v in shown["img"][y, x])
            h, s, v = (int(q) for q in cv2.cvtColor(np.uint8([[[bb, gg, rr]]]), cv2.COLOR_BGR2HSV)[0, 0])
            in_hsv = any(lo[0] <= h <= hi[0] and lo[1] <= s <= hi[1] and lo[2] <= v <= hi[2]
                         for lo, hi in cfg.RED_HSV_RANGES)
            ratio = rr / max(gg, bb, 1)
            ok = in_hsv and ratio >= cfg.RED_MIN_RATIO
            print(f"  pixel ({x},{y}): RGB {rr},{gg},{bb}  HSV {h},{s},{v}  R/max(G,B) {ratio:.2f}  -> "
                  f"{'RED' if ok else 'not red'} (hsv {'ok' if in_hsv else 'no'}, ratio "
                  f"{'ok' if ratio >= cfg.RED_MIN_RATIO else 'no'})")
    cv2.setMouseCallback(win, on_click)
    t0 = time.time()
    n, t_fps, fps, last_print = 0, time.time(), 0.0, 0.0
    try:
        while True:
            f = cam.get()
            if f is None:
                if shown["img"] is None:                     # still waiting for the first frame
                    waited = time.time() - t0
                    if waited > 20:
                        sys.exit("no frame from the camera in 20 s -- check the RTSP URL / network "
                                 "(open it in VLC; close the SIYI app / VLC if they hold the stream)")
                    if time.time() - last_print > 1.0:
                        last_print = time.time()
                        print(f"  waiting for the first frame ... {waited:4.1f} s")
                    wait_img = np.zeros((540, 960, 3), np.uint8)
                    cv2.putText(wait_img, f"waiting for camera ... {waited:4.1f} s", (40, 270),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                    cv2.imshow(win, wait_img)
                if cv2.waitKey(5) & 0xFF == ord("q"):        # keep the window alive while waiting
                    break
                continue
            _, _, img = f
            pose = Pose(time.monotonic(), 0.0, 0.0, height_m, 0.0, 0.0, 0.0)
            tic = time.time()
            dets, und, mask, _ = det.detect(img, pose)
            n += 1
            if time.time() - t_fps >= 1.0:                 # frames actually processed per second
                fps = n / (time.time() - t_fps)
                n, t_fps = 0, time.time()
            out = und.copy()
            for d in dets:
                col = (0, 255, 0) if d.accepted else (0, 165, 255)
                cv2.polylines(out, [d.contour_px.astype(np.int32)], True, col, 2)
                c = d.contour_px.mean(axis=0).astype(int)
                cv2.putText(out, f"{d.reason} {d.area_m2:.2f}m2", tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            cv2.putText(out, f"{img.shape[1]}x{img.shape[0]} {cam.name} rx {cam.rx_fps:4.1f} fps  detect {fps:4.1f} fps "
                        f"({(time.time() - tic) * 1000:.0f} ms)  height {height_m} m", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if gim is not None:
                g_ok, g_txt = gim.status()
                cv2.putText(out, "gimbal " + g_txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if g_ok else (0, 165, 255) if g_ok is None else (0, 0, 255), 2)
            shown["img"] = und
            cv2.imshow(win, out)
            cv2.imshow("red mask", cv2.resize(mask, (mask.shape[1] // 2, mask.shape[0] // 2)))
            if time.time() - last_print > 1.0:
                last_print = time.time()
                acc = [d for d in dets if d.accepted]
                rej = [d for d in dets if not d.accepted]
                kinds = {}
                for d in rej:
                    k = d.reason.split()[0].rstrip(":")
                    kinds[k] = kinds.get(k, 0) + 1
                big = sorted(rej, key=lambda d: -d.area_m2)[:2]
                txt = (f"ACCEPTED {len(acc)}: " + "; ".join(f"{d.reason} {d.area_m2:.2f} m2 at "
                                                         f"({d.center[0]:+.1f}, {d.center[1]:+.1f}) m" for d in acc)
                       if acc else "accepted 0")
                txt += (f" | rejected {len(rej)} ({', '.join(f'{k} {v}' for k, v in kinds.items())})"
                        + ("; largest: " + "; ".join(f"{d.reason} {d.area_m2:.2f} m2" for d in big) if big else "")
                        if rej else " | no other red")
                g = gim.attitude() if gim is not None else None
                print(f"  {fps:4.1f} fps" + (f" | gimbal {g[2]:+.0f}" if g else "") + f" | {txt}")
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        if gim is not None:
            gim.close()
        cv2.destroyAllWindows()


def latency_test(trials=6, swing_deg=20.0):
    """--latency-test: moves the gimbal by swing_deg and times when the picture starts to move.
    'command -> picture moved' is an upper bound of the video delay (camera + encoder + link + decode)
    -- it also holds the gimbal's own reaction time -- and is what goes into VIDEO_LATENCY_S (a few tens of
    ms too long costs centimetres). Never connects to the drone. Needs GIMBAL_CONTROL 'siyi' and texture."""
    if cfg.GIMBAL_CONTROL != "siyi":
        sys.exit("--latency-test needs GIMBAL_CONTROL = 'siyi' (it reads the gimbal angle back)")
    gim = SiyiGimbal(cfg.GIMBAL_IP, cfg.GIMBAL_PORT, cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_TOL_DEG, rate_hz=50.0)
    cam = open_stream(cfg)
    print(f"latency test: {cfg.CAMERA_RTSP_URL} ({cam.name} reader, {cfg.VIDEO_RTSP_TRANSPORT}), "
          f"{trials} gimbal swings of {swing_deg:.0f} deg")

    def small(img):
        return cv2.cvtColor(cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)

    t0 = time.monotonic()
    while not cam.ready():
        if time.monotonic() - t0 > 20:
            sys.exit("no frame from the camera in 20 s")
        time.sleep(0.05)
    print(f"  first frame after {time.monotonic() - t0:.1f} s")
    lo, hi = cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_PITCH_DEG + swing_deg
    total = []
    try:
        for i in range(trials):
            start, goal = (lo, hi) if i % 2 == 0 else (hi, lo)
            gim.set_pitch(start)
            t_end = time.monotonic() + 3.0                 # settle, then measure the frame-to-frame noise
            ref, noise = None, 0.0
            while time.monotonic() < t_end:
                f = cam.get()
                if f is None:
                    time.sleep(0.002)
                    continue
                g = small(f[2])
                if ref is not None and time.monotonic() > t_end - 1.0:
                    noise = max(noise, float(np.mean(np.abs(g - ref))))
                ref = g
            att0 = gim.attitude()
            if ref is None or att0 is None:
                print("  no frames or no gimbal reply -- skipped")
                continue
            thr = max(3.0 * noise, 1.5)
            gim.set_pitch(goal)
            t_cmd = gim.t_sent
            t_move = t_pic = None
            while time.monotonic() - t_cmd < 3.0 and t_pic is None:
                a = gim.attitude()
                if t_move is None and a and a[0] > t_cmd and abs(a[2] - att0[2]) > 1.0:
                    t_move = a[0]
                f = cam.get()
                if f is None:
                    time.sleep(0.002)
                    continue
                if float(np.mean(np.abs(small(f[2]) - ref))) > thr:
                    t_pic = f[1]
            if t_pic is None:
                print(f"  swing {i + 1}: picture did not change (point the camera at something with texture)")
                continue
            total.append(t_pic - t_cmd)
            print(f"  swing {i + 1}: command -> picture moves {(t_pic - t_cmd) * 1000:4.0f} ms"
                  + (f"   (gimbal angle readback changed after {(t_move - t_cmd) * 1000:.0f} ms)" if t_move else ""))
    finally:
        gim.set_pitch(cfg.GIMBAL_PITCH_DEG)
        time.sleep(0.3)
        cam.close()
        gim.close()
    if total:
        med = float(np.median(total))
        print(f"VIDEO DELAY <= {med * 1000:.0f} ms (median of {len(total)} swings, min {min(total) * 1000:.0f}, "
              f"max {max(total) * 1000:.0f}; includes the gimbal's reaction, so the true delay is a bit less)")
        print(f"  -> set VIDEO_LATENCY_S = {round(med, 2):.2f} in config.py"
              + ("  (over 0.5 s: try VIDEO_BACKEND 'pyav' / a lower stream resolution)" if med > 0.5 else ""))


class Display:
    """--show: draws and shows the debug window in its own thread, so drawing / imshow / waitKey never hold
    up the control loop, and the window keeps updating while the main thread waits (arming, take-off).
    submit() never blocks: if the thread falls behind, the frame is dropped."""

    def __init__(self):
        self.q = queue.Queue(maxsize=2)
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def submit(self, und, dets, state, n_zones):
        try:
            self.q.put_nowait((und, dets, state, n_zones))
        except queue.Full:
            pass

    def _run(self):
        shown = False
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.05)
                except queue.Empty:
                    if shown:
                        cv2.waitKey(1)          # keep the window alive while no frame comes
                    continue
                if item is None:
                    return
                show_debug(*item)
                shown = True
        except Exception as e:                  # a display problem must never stop the flight
            print(f"  display stopped: {e!r}")
        finally:
            if shown:
                cv2.destroyAllWindows()

    def close(self):
        try:
            self.q.put(None, timeout=1.0)
        except queue.Full:
            pass
        self.th.join(timeout=2.0)


def show_debug(und, dets, state, n_zones):
    img = und.copy() if und.shape[1] <= 1280 else cv2.resize(und, (960, und.shape[0] * 960 // und.shape[1]))
    for d in dets:
        if d.contour_px is not None:
            col = (0, 255, 0) if d.accepted else (0, 165, 255)
            cv2.polylines(img, [d.contour_px.astype(np.int32)], True, col, 2)
            c = d.contour_px.mean(axis=0).astype(int)
            cv2.putText(img, f"{d.reason} {d.area_m2:.1f}m2", tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.putText(img, f"{state}  zones {n_zones}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("SkyScan", img)
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
