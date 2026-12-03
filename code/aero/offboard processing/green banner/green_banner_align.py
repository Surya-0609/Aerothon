#!/usr/bin/env python3
"""
green_banner_align.py  --  SAE AeroTHON 2026, Team VaanYukthi
Find the green AeroTHON banner at the corridor entrance, centre on it, fly forward, stop, land.

    PREFLIGHT -> TAKEOFF -> SEARCH -> ALIGN -> FORWARD -> DONE (hold, then land / keep holding)
                              ^         |        |
                              +--lost---+--lost--+

DRY-RUN IS THE DEFAULT: vision + state machine run, a simulated vehicle is used, and every MAVLink
command is only PRINTED. Nothing is sent until you pass --fly.

    python green_banner_align.py                                   # dry-run on the SIYI stream
    python green_banner_align.py --camera test.mp4 --loop-video    # dry-run on a recording
    python green_banner_align.py --fly                             # REAL FLIGHT (same link as set_mode.py)

Every MissionConfig field below is also a command-line flag:  alt -> --alt,  max_vy -> --max-vy,
display -> --display / --no-display, etc. A JSON file of overrides can be given with --config.

Safety:
  * Pilot changes mode (LOITER/RTL/LAND/...) or radio failsafe -> stop, send NOTHING more, exit.
  * Stale camera frame (> max_frame_age) or stale telemetry -> zero velocity, state frozen.
  * Banner lost in ALIGN/FORWARD -> zero velocity immediately, back to SEARCH.
  * Ctrl-C / q in the window / any error -> zero velocity, then LAND (or hold: --abort-action hold).
  * Hard limits below cannot be raised from the command line. This mission never changes altitude (vz = 0).
  * Failsafe parameters are never read or changed.
"""
import argparse
import csv
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields

import cv2

from banner_detector import DEFAULT_CONFIG, BannerDetector, BannerTracker, DetectorConfig, draw_overlay, put
from camera_stream import CAMERA_SOURCE, FRAME_HEIGHT, FRAME_WIDTH, CameraStream
from set_mode import DEFAULT_CONN

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- HARD LIMITS (not overridable; same spirit as the 5 m / 1 m/s caps in takeoff_forward_land.py) ----
HARD_MAX_ALT = 5.0          # m
HARD_MIN_ALT = 1.0          # m
HARD_MAX_SPEED = 1.0        # m/s, any horizontal axis
HARD_MAX_VZ = 0.5           # m/s, up or down (only the ground-banner mission sends vz != 0)
HARD_MAX_YAW_DPS = 30.0     # deg/s


# =====================================================================
# CONFIG
# =====================================================================
@dataclass
class MissionConfig:
    # --- links (same defaults as the original scripts) ---
    conn: str = DEFAULT_CONN                # same link as set_mode.py (udpout to the HM30)
    camera: str = CAMERA_SOURCE
    frame_width: int = FRAME_WIDTH          # webcam only
    frame_height: int = FRAME_HEIGHT
    loop_video: bool = False                # loop a video-file camera source
    detector_config: str = DEFAULT_CONFIG   # HSV + shape limits, written by hsv_tuner.py
    # --- gimbal (SIYI SDK via gimbal_control.py, RTSP source only) ---
    set_gimbal: bool = True
    gimbal_pitch_deg: float = -10.0         # negative = looking down
    gimbal_check_s: float = 1.0             # in flight (ground mission): re-send the pitch, read it back this often
    gimbal_lost_abort_s: float = 5.0        # camera reported off the pitch this long in flight -> LAND
    # --- flight ---
    alt: float = 3.0                        # takeoff / mission altitude AGL (m)
    loop_hz: float = 10.0                   # control + setpoint rate
    mission_timeout_s: float = 300.0        # whole SEARCH..FORWARD phase
    # --- freshness ---
    max_frame_age: float = 0.3              # s; older newest-frame -> zero velocity, state frozen
    camera_lost_abort_s: float = 10.0        # s of stale video in flight -> abort
    hb_timeout: float = 2.5                 # s without autopilot HEARTBEAT = stale
    pos_timeout: float = 1.0                # s without position telemetry = stale
    link_lost_abort_s: float = 5.0          # s of stale telemetry in flight -> abort
    preflight_camera_timeout: float = 30.0
    # --- temporal filter ---
    confirm_frames: int = 3                 # N consecutive detections = confirmed
    lost_frames: int = 5                    # M consecutive misses = lost
    ema_alpha: float = 0.4
    # --- SEARCH ---
    search_hold_s: float = 3.0              # hold still first, then yaw-scan
    search_yaw_rate_dps: float = 10.0
    search_max_yaw_deg: float = 60.0        # scan +/- this around the heading at SEARCH entry
    search_timeout_s: float = 60.0
    # --- ALIGN ---
    correction: str = "vy"                  # "vy" = slide sideways, heading held | "yaw" = turn
    kp_vy: float = 0.5                      # m/s per unit normalised offset
    kp_yaw_dps: float = 20.0                # deg/s per unit normalised offset
    deadband: float = 0.04                  # |offset| below this -> no correction
    max_vy: float = 0.3                     # m/s clamp
    max_yaw_rate_dps: float = 15.0          # deg/s clamp
    vy_accel: float = 0.5                   # m/s^2 rate limit on vy
    yaw_accel_dps2: float = 30.0            # deg/s^2 rate limit on yaw rate
    align_threshold: float = 0.08           # |offset| below this counts as aligned
    align_frames: int = 10                  # K consecutive aligned frames -> FORWARD
    align_timeout_s: float = 40.0
    # --- FORWARD ---
    forward_speed: float = 0.5              # m/s
    vx_accel: float = 0.3                   # m/s^2 rate limit on vx (start)
    forward_realign_offset: float = 0.35    # |offset| above this -> stop, back to ALIGN
    forward_max_dist: float = 15.0          # m (from LOCAL_POSITION_NED)
    forward_max_time_s: float = 40.0
    stop_width_frac: float = 0.60           # banner width / frame width that means "close enough"
    banner_width_m: float = 0.0             # 0 = unknown. If set, stop_width_frac is computed from
    stop_distance_m: float = 1.0            #   banner_width_m, stop_distance_m and camera_hfov_deg
    camera_hfov_deg: float = 81.0           # A8 mini horizontal FOV - CHECK for your stream mode
    near_loss_is_arrival: bool = True       # lost in FORWARD after being close -> arrived (not SEARCH)
    arrival_width_frac: float = 0.30        # "close" for the rule above
    # --- DONE / abort ---
    done_hold_s: float = 3.0
    end_action: str = "land"                # "land" | "hold" (hover in GUIDED until the pilot takes over)
    abort_action: str = "land"              # on Ctrl-C / error: "land" | "hold"
    # --- output ---
    log_dir: str = os.path.join(HERE, "logs")
    record: str = ""                        # path of an overlay video to record ("" = off)
    display: bool = True
    dry_run: bool = True                    # set False only with --fly

    def validate(self):
        errs = []
        if not HARD_MIN_ALT <= self.alt <= HARD_MAX_ALT:
            errs.append(f"alt {self.alt} outside {HARD_MIN_ALT}..{HARD_MAX_ALT} m")
        for k in ("forward_speed", "max_vy"):
            if not 0 <= getattr(self, k) <= HARD_MAX_SPEED:
                errs.append(f"{k} {getattr(self, k)} outside 0..{HARD_MAX_SPEED} m/s")
        for k in ("max_yaw_rate_dps", "search_yaw_rate_dps"):
            if not 0 <= getattr(self, k) <= HARD_MAX_YAW_DPS:
                errs.append(f"{k} {getattr(self, k)} outside 0..{HARD_MAX_YAW_DPS} deg/s")
        if not 5.0 <= self.loop_hz <= 30.0:
            errs.append(f"loop_hz {self.loop_hz} outside 5..30 (setpoints must keep flowing)")
        if self.correction not in ("vy", "yaw"):
            errs.append("correction must be 'vy' or 'yaw'")
        for k in ("end_action", "abort_action"):
            if getattr(self, k) not in ("land", "hold"):
                errs.append(f"{k} must be 'land' or 'hold'")
        if not 0.2 <= self.gimbal_check_s <= 5.0:
            errs.append(f"gimbal_check_s {self.gimbal_check_s} outside 0.2..5 s")
        if self.gimbal_lost_abort_s <= self.gimbal_check_s:
            errs.append("gimbal_lost_abort_s must be larger than gimbal_check_s")
        if errs:
            sys.exit("[!] Refusing config:\n    " + "\n    ".join(errs))

    def stop_width(self):
        """Width fraction at which FORWARD stops (computed from the banner size if it is known)."""
        if self.banner_width_m > 0:
            frac = self.banner_width_m / (2.0 * self.stop_distance_m * math.tan(math.radians(self.camera_hfov_deg) / 2))
            return min(frac, 0.95)
        return self.stop_width_frac

    def est_distance(self, width_frac):
        if self.banner_width_m <= 0 or not width_frac:
            return None
        return self.banner_width_m / (2.0 * math.tan(math.radians(self.camera_hfov_deg) / 2) * width_frac)


CHOICES = {"correction": ("vy", "yaw"), "end_action": ("land", "hold"), "abort_action": ("land", "hold")}


def parse_config():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON file with MissionConfig overrides (CLI flags win)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fly", action="store_true", help="REALLY send MAVLink commands")
    g.add_argument("--dry-run", action="store_true", help="(default) simulate the vehicle, print commands")
    for f in fields(MissionConfig):
        if f.name == "dry_run":
            continue
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None,
                            help=f"(default {f.default})")
        else:
            ap.add_argument(flag, type=type(f.default), default=None, choices=CHOICES.get(f.name),
                            help=f"(default {f.default})")
    args = ap.parse_args()

    cfg = MissionConfig()
    if args.config:
        with open(args.config) as fh:
            for k, v in json.load(fh).items():
                if k == "dry_run":
                    continue                     # only --fly can turn dry-run off
                if not hasattr(cfg, k):
                    sys.exit(f"[!] unknown key {k!r} in {args.config}")
                setattr(cfg, k, v)
    for f in fields(MissionConfig):
        v = getattr(args, f.name, None)
        if v is not None and f.name != "dry_run":
            setattr(cfg, f.name, v)
    cfg.dry_run = not args.fly
    cfg.validate()
    return cfg


# =====================================================================
# HELPERS
# =====================================================================
class Abort(Exception):
    """Mission must stop (lost link / camera, disarmed, user quit)."""


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def slew(current, target, max_step):
    return current + clamp(target - current, -max_step, max_step)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


GIMBAL_CONFIRM_S = 8.0      # keep commanding / reading back the gimbal this long
GIMBAL_TOL_DEG = 5.0        # reported pitch within this of the target = confirmed


def set_gimbal_pitch(cfg, log):
    """Point the SIYI gimbal (yaw 0, pitch cfg.gimbal_pitch_deg) and CONFIRM it by reading its attitude back.
    The angle command is a single UDP packet over the HM30 radio, which loses packets in bursts: it is
    re-sent every 0.5 s until the reported pitch is within GIMBAL_TOL_DEG (same as the final QR mission).
    Returns True (confirmed), False (not confirmed) or None (not tried: set_gimbal off / not the SIYI stream)."""
    if not cfg.set_gimbal or not str(cfg.camera).startswith("rtsp"):
        return None
    target, pitch = cfg.gimbal_pitch_deg, None
    try:
        sys.path.insert(0, HERE)
        from gimbal_control import SiyiGimbal
        g = SiyiGimbal(timeout=0.3)
    except Exception as exc:
        log.warning(f"gimbal NOT set ({exc}). Set pitch {target} deg by hand.")
        return False
    try:
        end = time.time() + GIMBAL_CONFIRM_S
        while time.time() < end:
            g.set_angle(0.0, target)
            t_cmd = time.time()
            while time.time() - t_cmd < 0.5:
                att = g.get_attitude()
                if att is not None:
                    pitch = att[1]
                    if abs(pitch - target) <= GIMBAL_TOL_DEG:
                        log.info(f"gimbal confirmed: pitch {pitch:.1f} deg (target {target} deg)")
                        return True
    except Exception as exc:
        log.warning(f"gimbal error: {exc}")
    finally:
        g.close()
    log.warning(f"gimbal NOT confirmed at pitch {target} deg in {GIMBAL_CONFIRM_S:.0f} s (last reported: "
                f"{'no reply' if pitch is None else f'{pitch:.1f} deg'}). Check the HM30 link, or set it in the SIYI app.")
    return False


class GimbalKeeper:
    """Background thread: every check_s re-sends the gimbal pitch and reads it back.
    preflight confirms the pitch once, but the A8 mini comes back from a reset (power dip, reboot) looking
    forward, and the HM30 radio loses UDP packets in bursts. off_for() > 0 while the reported pitch is
    off target: the mission then holds (its positions assume this pitch) and lands after gimbal_lost_abort_s."""

    def __init__(self, target_deg, check_s, log):
        sys.path.insert(0, HERE)
        from gimbal_control import SiyiGimbal
        self.g = SiyiGimbal(timeout=0.3)
        self.target, self.check_s, self.log = target_deg, check_s, log
        self.pitch = None                           # last reported pitch (deg), None = no reply yet
        self.off_since = None                       # when the reported pitch left the target, None = on target
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop.wait(self.check_s):
            try:
                self.g.set_angle(0.0, self.target)  # re-sent every time: a single UDP packet can be lost
                att = self.g.get_attitude()
            except OSError as exc:
                self.log.warning(f"gimbal: {exc}")
                continue
            if att is None:
                continue                            # no reply: keep the last known state
            now, self.pitch = time.time(), att[1]
            if abs(self.pitch - self.target) > GIMBAL_TOL_DEG:
                if self.off_since is None:
                    self.off_since = now
                    self.log.warning(f"gimbal at pitch {self.pitch:.1f} deg, not {self.target} deg - "
                                     f"holding and re-commanding it")
            elif self.off_since is not None:
                self.log.info(f"gimbal back at pitch {self.pitch:.1f} deg after {now - self.off_since:.1f} s")
                self.off_since = None

    def off_for(self):
        """Seconds the camera has been reported off the target pitch (0 = on target)."""
        t = self.off_since
        return 0.0 if t is None else time.time() - t

    def close(self):
        self._stop.set()
        self.thread.join(timeout=1.0)
        self.g.close()


# =====================================================================
# DISPLAY
# =====================================================================
class Display:
    """Background thread: writes the overlay mp4 and shows the window. The mp4v encode of a 1080p frame and the
    imshow/waitKey of a full-screen window are the slow parts of show(); here they can never delay the control
    loop. The window is created, pumped and destroyed by this thread only. submit() never blocks: if the thread
    falls behind, the frame is dropped (counted in .dropped)."""

    NAME = "green_banner_align"

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.q = queue.Queue(maxsize=30)
        self.quit = False                               # 'q' pressed in the window: the control loop checks this
        self.dropped = 0
        self.writer = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, img):
        try:
            self.q.put_nowait(img)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        c, shown = self.cfg, False
        try:
            while True:
                try:
                    out = self.q.get(timeout=0.05)
                except queue.Empty:
                    if shown and cv2.waitKey(1) & 0xFF == ord("q"):     # keep the window alive while idle
                        self.quit = True
                    continue
                if out is None:
                    return
                if c.record:
                    if self.writer is None:
                        self.writer = cv2.VideoWriter(c.record, cv2.VideoWriter_fourcc(*"mp4v"), c.loop_hz,
                                                      (out.shape[1], out.shape[0]))
                    self.writer.write(out)
                if c.display and self.q.empty():        # behind? show only the newest, but still write every one
                    if not shown:
                        # display only: stretch the window to the laptop's full screen (recording keeps native size)
                        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
                        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        shown = True
                    cv2.imshow(self.NAME, out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.quit = True
        except Exception as exc:                        # a display problem must never stop the flight
            self.log.error(f"display stopped: {exc!r}")
        finally:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            if shown:
                cv2.destroyAllWindows()

    def close(self):
        try:
            self.q.put(None, timeout=1.0)
        except queue.Full:
            pass
        self.thread.join(timeout=5.0)                   # lets the overlay mp4 be finalised
        if self.dropped:
            self.log.warning(f"display: {self.dropped} frames dropped (thread behind the control loop)")


# =====================================================================
# MISSION
# =====================================================================
PREFLIGHT, TAKEOFF, SEARCH, ALIGN, FORWARD, DONE = "PREFLIGHT", "TAKEOFF", "SEARCH", "ALIGN", "FORWARD", "DONE"

CSV_COLUMNS = ["t_wall", "t_mission", "frame_age", "new_frame", "state", "detected", "confirmed",
               "confidence", "offset_raw", "offset_ema", "width_frac", "width_ema", "est_dist_m",
               "vx", "vy", "vz", "yaw_rate_dps", "mode", "alt", "heading", "fwd_dist", "note"]


class Mission:
    accept_candidate = None     # optional extra detector gate, see BannerDetector.detect(accept=...)

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.drone, self.cam = None, None
        self.det = BannerDetector(DetectorConfig.load(cfg.detector_config))
        self.trk = BannerTracker(cfg.confirm_frames, cfg.lost_frames, cfg.ema_alpha)
        self.state, self.state_t0 = PREFLIGHT, time.time()
        self.vx = self.vy = self.vz = self.yaw_dps = 0.0  # last commanded (after limits)
        self.note = ""
        self.res = None
        self.display = None                              # Display thread (started by the first show())
        self.flying = False                              # True once airborne in GUIDED
        self.gimbal = None                               # GimbalKeeper (started by the ground mission)
        self.loop_fps = 0.0
        os.makedirs(cfg.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(cfg.log_dir, f"banner_{stamp}.csv")
        self.csv_f = open(self.csv_path, "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(CSV_COLUMNS)
        self.t_start = time.time()

    # ------------------------------------------------------------ state + commands
    def set_state(self, new, reason):
        self.log.info(f"STATE {self.state} -> {new}: {reason}")
        self.state, self.state_t0 = new, time.time()
        self.on_enter(new)

    def elapsed(self):
        return time.time() - self.state_t0

    def send(self, vx, vy, yaw_dps, vz=0.0):
        """The ONLY place a velocity setpoint is produced. Hard clamps, telemetry check.
        vz is DOWN positive; never below HARD_MIN_ALT, never above HARD_MAX_ALT."""
        vx = clamp(vx, -HARD_MAX_SPEED, HARD_MAX_SPEED)
        vy = clamp(vy, -HARD_MAX_SPEED, HARD_MAX_SPEED)
        vz = clamp(vz, -HARD_MAX_VZ, HARD_MAX_VZ)
        alt = self.drone.rel_alt
        if (vz > 0 and alt <= HARD_MIN_ALT) or (vz < 0 and alt >= HARD_MAX_ALT):
            vz = 0.0
        yaw_dps = clamp(yaw_dps, -HARD_MAX_YAW_DPS, HARD_MAX_YAW_DPS)
        ok, why = self.drone.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)
        if not ok:
            vx = vy = vz = yaw_dps = 0.0
            self.note = why
        self.vx, self.vy, self.vz, self.yaw_dps = vx, vy, vz, yaw_dps
        self.drone.send_body_velocity(vx, vy, vz, math.radians(yaw_dps))

    def zero(self, note=None):
        if note:
            self.note = note
        self.send(0.0, 0.0, 0.0)

    def lateral(self, offset, dt):
        """P-controller with deadband, clamp and rate limit -> (vy, yaw_dps) targets slewed from current."""
        c = self.cfg
        e = 0.0 if abs(offset) <= c.deadband else offset - math.copysign(c.deadband, offset)
        vy_t = clamp(c.kp_vy * e, -c.max_vy, c.max_vy) if c.correction == "vy" else 0.0
        yaw_t = clamp(c.kp_yaw_dps * e, -c.max_yaw_rate_dps, c.max_yaw_rate_dps) if c.correction == "yaw" else 0.0
        return slew(self.vy, vy_t, c.vy_accel * dt), slew(self.yaw_dps, yaw_t, c.yaw_accel_dps2 * dt)

    def on_enter(self, s):
        d = self.drone
        if s == SEARCH:
            self.zero()
            self.scan_heading0 = d.heading
            self.scan_dir, self.scan_est = 1.0, 0.0
        elif s == ALIGN:
            self.aligned_count = 0
        elif s == FORWARD:
            self.fwd_x0, self.fwd_y0 = d.lx, d.ly
            self.log.info(f"FORWARD: stop at width_frac >= {self.cfg.stop_width():.2f}, "
                          f"max {self.cfg.forward_max_dist} m / {self.cfg.forward_max_time_s} s")
        elif s == DONE:
            self.zero()

    def fwd_dist(self):
        if self.state != FORWARD:
            return 0.0
        return math.hypot(self.drone.lx - self.fwd_x0, self.drone.ly - self.fwd_y0)

    # ------------------------------------------------------------ preflight / takeoff
    def preflight(self):
        c, log = self.cfg, self.log
        log.info(f"STATE {PREFLIGHT}: {'DRY-RUN (nothing is sent)' if c.dry_run else '*** LIVE: --fly ***'}")
        if set_gimbal_pitch(c, log) is False and not c.dry_run:
            raise Abort(f"gimbal not confirmed at {c.gimbal_pitch_deg} deg - not flying. Check the gimbal and "
                        f"the HM30 link, or point it in the SIYI app and run again")
        log.info(f"opening camera {c.camera!r}")
        self.cam = CameraStream(c.camera, c.frame_width, c.frame_height, loop=c.loop_video)
        if not self.cam.wait_first_frame(c.preflight_camera_timeout):
            raise Abort(f"camera: no frame in {c.preflight_camera_timeout} s ({self.cam.error})")
        n0, t0 = self.cam.frame_count, time.time()
        time.sleep(2.0)
        fps = (self.cam.frame_count - n0) / (time.time() - t0)
        if fps < 5 or self.cam.age() > c.max_frame_age:
            raise Abort(f"camera not streaming well: {fps:.1f} fps, newest frame {self.cam.age():.2f} s old")
        log.info(f"camera OK: {fps:.1f} fps, frame {self.cam.read()[0].shape[1]}x{self.cam.read()[0].shape[0]}")

        if c.dry_run:
            from drone_control import DryRunDrone
            self.drone = DryRunDrone(c.conn)
        else:
            from drone_control import Drone
            self.drone = Drone(c.conn)
        d = self.drone
        # same sequence as takeoff_forward_land.py
        # LOCAL_POSITION_NED only flows once the EKF has an origin (can take a while after FC boot), and a
        # single SET_MESSAGE_INTERVAL can be lost on the HM30 link: re-request every 1 s, wait up to 20 s.
        local_wait_s = 20.0
        end = time.time() + local_wait_s
        while True:
            d.request_streams()
            d.wait(1)                # let messages arrive; aborts if radio failsafe active
            if d.have_local:
                break
            if time.time() > end:
                raise Abort(f"No LOCAL_POSITION_NED in {local_wait_s:.0f} s - EKF has no origin yet "
                            f"(wait for GPS lock / 'EKF3 IMU0 is using GPS', or reboot the FC) - cannot measure "
                            f"the move. Not flying.")
            log.info("waiting for LOCAL_POSITION_NED (EKF origin) ...")
        d.wait_gps()
        ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
        if not ok:
            raise Abort(f"telemetry not fresh: {why}")
        if d.armed():
            raise Abort(f"drone is already armed (mode {d.flightmode}) - not taking over. Start on the ground, disarmed.")

    def takeoff(self):
        self.set_state(TAKEOFF, "preflight OK")
        d = self.drone
        d.set_mode("GUIDED")
        d.arm()
        d.takeoff(self.cfg.alt)      # must follow arm quickly (auto-disarm if idle)
        self.flying = True

    # ------------------------------------------------------------ main loop
    def run(self):
        c = self.cfg
        self.preflight()
        self.takeoff()
        self.set_state(SEARCH, f"airborne at {self.drone.rel_alt:.1f} m")
        period = 1.0 / c.loop_hz
        next_t = time.time()
        last_ts, last_tick = 0.0, time.time()
        stale_since, link_bad_since = None, None
        mission_t0 = time.time()

        while True:
            now = time.time()
            dt, last_tick = max(now - last_tick, 1e-3), now
            self.loop_fps = 0.9 * self.loop_fps + 0.1 / dt
            self.note = ""
            d = self.drone

            # 1) pilot / failsafe / arming: never fight the pilot
            d.check_pilot()                                  # raises PilotTookOver
            if not d.armed():
                raise Abort("vehicle disarmed")

            # 2) newest frame -> detector -> tracker (only on a NEW, fresh frame)
            frame, ts = self.cam.read()
            age = now - ts
            new_frame = ts != last_ts
            if new_frame and age <= c.max_frame_age:
                last_ts = ts
                self.res = self.det.detect(frame, self.accept_candidate)
                self.trk.update(self.res)

            # 3) freshness gates
            tel_ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
            if not tel_ok:
                link_bad_since = link_bad_since or now
                self.zero(why)
                if now - link_bad_since > c.link_lost_abort_s:
                    raise Abort(f"telemetry lost for {now - link_bad_since:.1f} s")
            elif age > c.max_frame_age:
                link_bad_since = None
                stale_since = stale_since or now
                self.zero(f"stale frame {age:.2f} s")
                if now - stale_since > c.camera_lost_abort_s:
                    raise Abort(f"camera stale for {now - stale_since:.1f} s")
            elif not new_frame:
                link_bad_since = stale_since = None
                self.send(self.vx, self.vy, self.yaw_dps, self.vz)   # keep the setpoint stream alive
                self.note = "no new frame"
            else:
                link_bad_since = stale_since = None
                if self.state != DONE and now - mission_t0 > c.mission_timeout_s:
                    self.set_state(DONE, f"mission timeout {c.mission_timeout_s} s")
                if self.step(dt):
                    break

            self.log_row(now, age, new_frame)
            self.show(frame)
            next_t += period
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.time()

    def step(self, dt):
        """One state-machine tick on a fresh frame. Returns True when the mission is finished."""
        c, trk, d = self.cfg, self.trk, self.drone

        if self.state == SEARCH:
            if trk.confirmed:
                self.set_state(ALIGN, f"banner confirmed, offset {trk.offset:+.3f}")
                return self.step(dt)
            if self.elapsed() > c.search_timeout_s:
                self.set_state(DONE, f"search timeout {c.search_timeout_s} s - giving up")
                return False
            if self.elapsed() < c.search_hold_s or trk.fresh:
                self.zero("search: holding" if not trk.fresh else "search: candidate seen, holding")
                return False
            # slow yaw scan between +/- search_max_yaw_deg around the entry heading
            if d.heading is not None and self.scan_heading0 is not None:
                self.scan_est = wrap180(d.heading - self.scan_heading0)
            else:
                self.scan_est += self.yaw_dps * dt           # no heading: integrate the command
            if self.scan_dir > 0 and self.scan_est >= c.search_max_yaw_deg:
                self.scan_dir = -1.0
            elif self.scan_dir < 0 and self.scan_est <= -c.search_max_yaw_deg:
                self.scan_dir = 1.0
            self.send(0.0, 0.0, self.scan_dir * c.search_yaw_rate_dps)
            self.note = f"scan {self.scan_est:+.0f} deg"
            return False

        if self.state == ALIGN:
            if trk.lost:
                self.zero()
                self.set_state(SEARCH, "banner lost during ALIGN")
                return False
            if self.elapsed() > c.align_timeout_s:
                self.set_state(DONE, f"align timeout {c.align_timeout_s} s")
                return False
            if not trk.fresh:
                self.zero("align: missed frame, holding")
                return False
            vy, yaw = self.lateral(trk.offset, dt)
            self.send(0.0, vy, yaw)
            self.aligned_count = self.aligned_count + 1 if abs(trk.offset) < c.align_threshold else 0
            if self.aligned_count >= c.align_frames:
                self.set_state(FORWARD, f"aligned for {self.aligned_count} frames, offset {trk.offset:+.3f}")
            return False

        if self.state == FORWARD:
            last = trk.last
            if trk.lost:
                self.zero()
                if c.near_loss_is_arrival and last is not None and last.width_frac >= c.arrival_width_frac:
                    self.set_state(DONE, f"banner left the view when close (width {last.width_frac:.2f}) - arrived")
                else:
                    self.set_state(SEARCH, "banner lost during FORWARD")
                return False
            dist, t = self.fwd_dist(), self.elapsed()
            if dist >= c.forward_max_dist:
                self.set_state(DONE, f"max forward distance {dist:.2f} m")
                return False
            if t >= c.forward_max_time_s:
                self.set_state(DONE, f"max forward time {t:.1f} s")
                return False
            if trk.fresh:
                if trk.width_frac >= c.stop_width():
                    self.set_state(DONE, f"banner width {trk.width_frac:.2f} >= {c.stop_width():.2f} - close")
                    return False
                if last.touches.get("left") and last.touches.get("right"):
                    self.set_state(DONE, "banner fills the frame width - close")
                    return False
                if abs(trk.offset) > c.forward_realign_offset:
                    self.zero()
                    self.set_state(ALIGN, f"offset {trk.offset:+.3f} too large in FORWARD - re-align")
                    return False
                vy, yaw = self.lateral(trk.offset, dt)
            else:
                vy, yaw = 0.0, 0.0                            # coasting: keep going, no lateral correction
                self.note = "forward: missed frame, no correction"
            vx = slew(self.vx, c.forward_speed, c.vx_accel * dt)
            self.send(vx, vy, yaw)
            return False

        if self.state == DONE:
            self.zero()
            if self.elapsed() < c.done_hold_s:
                return False
            if c.end_action == "land":
                self.log.info("DONE: landing")
                self.flying = False
                self.drone.land()
                return True
            self.note = "holding - switch mode on the RC to take over"
            return False
        return False

    # ------------------------------------------------------------ logging / display
    def log_row(self, now, age, new_frame):
        r, t, d = self.res, self.trk, self.drone
        det = r is not None and r.detected
        width_ema = t.width_frac
        est = self.cfg.est_distance(width_ema) if width_ema else None
        self.csv.writerow([
            f"{now:.3f}", f"{now - self.t_start:.3f}", f"{age:.3f}", int(new_frame), self.state, int(det),
            int(t.confirmed), f"{r.confidence:.3f}" if det else "", f"{r.offset_norm:+.4f}" if det else "",
            "" if t.offset is None else f"{t.offset:+.4f}", f"{r.width_frac:.4f}" if det else "",
            "" if width_ema is None else f"{width_ema:.4f}", "" if est is None else f"{est:.2f}",
            f"{self.vx:.3f}", f"{self.vy:.3f}", f"{self.vz:.3f}", f"{self.yaw_dps:.2f}", d.flightmode,
            f"{d.rel_alt:.2f}", "" if d.heading is None else f"{d.heading:.1f}", f"{self.fwd_dist():.2f}",
            self.note])

    def show(self, frame):
        """Control-loop side of the picture: draws the overlay (cheap) and hands it to the Display thread, which does
        the mp4 encode and the window."""
        c = self.cfg
        if self.display is not None and self.display.quit:
            raise KeyboardInterrupt("q pressed in the window")
        if not c.display and not c.record:
            return
        if frame is None or self.res is None:
            return
        lines = [f"STATE {self.state}   mode {self.drone.flightmode}   alt {self.drone.rel_alt:.1f} m"
                 f"{'   DRY-RUN' if c.dry_run else ''}",
                 f"cmd vx {self.vx:+.2f}  vy {self.vy:+.2f}  yaw {self.yaw_dps:+.1f} deg/s",
                 f"frame age {1000 * self.cam.age():.0f} ms   loop {self.loop_fps:.1f} Hz   cam {self.cam.fps:.0f} fps"]
        if self.note:
            lines.append(self.note)
        out = draw_overlay(frame, self.res, self.trk, None, lines)
        if self.display is None:
            self.display = Display(c, self.log)
        self.display.submit(out)

    # ------------------------------------------------------------ shutdown
    def emergency(self, reason):
        """Ctrl-C / error: zero velocity, then LAND or hold. Only while WE own the vehicle (GUIDED + armed)."""
        c, d, log = self.cfg, self.drone, self.log
        log.error(f"ABORT: {reason}")
        if d is None:
            return
        try:
            d.pump()
            if d.flightmode != "GUIDED" or not d.armed():
                log.info(f"mode {d.flightmode}, armed={d.armed()} - not commanding anything")
                return
            for _ in range(3):
                d.send_body_velocity(0.0, 0.0, 0.0, 0.0)
                time.sleep(0.05)
            if c.abort_action == "land":
                log.info("commanding LAND")
                d.command_mode("LAND")
            else:
                log.info("holding in GUIDED (vehicle stops when setpoints stop) - pilot must take over")
        except Exception as exc:
            log.error(f"emergency command failed: {exc}")

    def close(self):
        try:
            if self.gimbal is not None:
                self.gimbal.close()
            if self.cam:
                self.cam.release()
        finally:
            if self.display:
                self.display.close()
            self.csv_f.close()
            cv2.destroyAllWindows()
            self.log.info(f"per-frame log: {self.csv_path}")


def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger("banner")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(log_dir, time.strftime("banner_%Y%m%d_%H%M%S.log")))):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def main():
    cfg = parse_config()
    log = setup_logging(cfg.log_dir)
    log.info("config: " + json.dumps(asdict(cfg)))
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    from drone_control import PilotTookOver
    m = Mission(cfg, log)
    try:
        m.run()
        log.info("mission finished")
    except PilotTookOver as e:
        log.warning(f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
    finally:
        m.close()


if __name__ == "__main__":
    main()
