#!/usr/bin/env python3
"""
final_qr_mission.py  --  SAE AeroTHON 2026, Team VaanYukthi
Register a QR on the way, find the SAME QR further on, centre over it, drop the payload, land.

Start it early: it loads everything ONCE (CUDA, ultralytics + YOLO warm-up, camera, gimbal pointed down, MAVLink
link, GPS, spool check), runs the pre-flight checks, and then waits:

    >>> READY. Type GO to ARM AND FLY (--fly), Q to quit:

GO -> quick re-check (not armed yet? telemetry, GPS, camera, vision, gimbal), then it arms and takes off at once.
A failed re-check prints "NOT READY: ..." and asks again. Q (or Ctrl-C / q in the window) quits, nothing flown.
--no-wait-go skips the wait (arms right after the pre-flight checks).

    PREFLIGHT -> [wait for GO] -> TAKEOFF (5 m) -> START_HOVER (3 s)
      -> MOVE 1 m -> REGISTER   hover, 8 sharp views of the QR below -> reference (no QR in 20 s: LAND)
      -> MOVE 2 m -> CHECK 1/2  hover 3 s, compare every QR with the reference
                       same QR -> ALIGN (5 m) -> DESCEND straight down to 2 m (no centring)
                               -> HOVER (hold 1 s, no alignment) -> PAYLOAD_DELIVERY -> LAND in place
                       no match -> MOVE 1 m -> CHECK 2/2 -> same QR: ALIGN ... / no match: LAND

  * Distances are flown straight ahead (heading held) and measured with LOCAL_POSITION_NED:
    takeoff point -> 1 m register -> 3 m check 1 -> 4 m check 2.
  * REGISTER uses the QR nearest the image centre. The reference (module grid .npz/.png) and a photo
    of the frame are saved in logs/.
  * CHECK only accepts the QR when the hybrid matcher confirms it (module grid >= 0.90, SIFT second
    opinion, 4 of the last 6 frames). A match within exclude_radius_m of the registered QR's ground
    position is that QR seen again and is ignored.
  * The registered QR is dropped from every frame BEFORE matching (by its ground position): from 5 m the
    camera sees ~+-2.4 m forward / back, so it is often in view next to the target.
  * ALIGN (at alt only): P-control on the solvePnP position, constant altitude. QR lost -> SEARCH (hover
    search_timeout_s) -> LAND if it does not come back.
  * DESCEND (after ALIGN at alt): straight down at descend_speed (0.3 m/s, slower over the last metre,
    hard limit 0.5 m/s), zero horizontal velocity, no centring. The camera is not used from here on:
    a lost QR, a frozen camera or the gimbal off target do not stop it (telemetry is still checked).
    At drop_alt_m: HOVER (hold still drop_hold_s, no alignment), then the drop. A climb is never commanded.
  * PAYLOAD_DELIVERY at drop_alt_m: zero velocity, spool lower -> settle -> retract, then LAND.

DRY-RUN IS THE DEFAULT (nothing is sent to the drone, commands are printed):
    python final_qr_mission.py
    python final_qr_mission.py --fly                                    # REAL FLIGHT
    python final_qr_mission.py --fly --check-dist-m 2.5 --check-s 4

40 cm QR (black finder squares edge to edge): ~87 px wide at 5 m (matching), ~217 px at 2 m (drop).
Switching mode on the RC (LOITER etc.) stops the script at any time; Ctrl-C -> spool neutral, LAND.
"""
import math
import os
import threading
import time
from dataclasses import dataclass, fields, replace

import cv2
import numpy as np

import qr_pnp_align as base
from green_banner_align import GIMBAL_TOL_DEG, Abort, set_gimbal_pitch, slew
from qr_pnp_align import ALIGN, HM, SEARCH, AlignConfig, Mission, Vision, VisionOut, cam_to_body
from drone_control import DEFAULT_DRONE_CONFIG, DroneConfig, load_section
from spool_servo import (LOWER_TIME_S, MAX_RUN_S, PWM_NEUTRAL, RAISE_TIME_S, SERVO_NUM, SETTLE_S, SpoolError,
                         SpoolServo)

START_HOVER, MOVE, REGISTER, CHECK, HOVER = "START_HOVER", "MOVE", "REGISTER", "CHECK", "HOVER"
MOVE_SLOW_GAIN = 0.8        # 1/s: forward speed per metre still to go near the end of a move
MOVE_MIN_SPEED = 0.15       # m/s: slowest forward speed at the end of a move
DESCEND, PAYLOAD_DELIVERY, LAND = "DESCEND", "PAYLOAD_DELIVERY", "LAND"


# =====================================================================
# CONFIG  (every field is also a CLI flag: check_dist_m -> --check-dist-m)
# =====================================================================
@dataclass
class FinalConfig(AlignConfig):
    # --- changed defaults ---
    qr_size_m: float = 0.40                 # outer edge of the black finder squares, NOT the white border
    alt: float = 5.0                        # takeoff, register, check and first alignment altitude (m)
    register_timeout_s: float = 20.0       # no reference after this long at the register point -> LAND
    register_settle_s: float = 4.0          # hover this long at the register point BEFORE registering: the drone
                                            # has stopped swaying, so the views are sharp (logs: "blur 23 < 40")
    search_timeout_s: float = 10.0          # QR lost during ALIGN / HOVER: wait this long for it -> LAND
    align_timeout_s: float = 30.0
    # --- route (straight ahead, heading held, distances from LOCAL_POSITION_NED) ---
    start_hover_s: float = 3.0              # hover after takeoff
    register_dist_m: float = 1.0            # takeoff point -> register point
    check_dist_m: float = 2.0               # register point -> check point 1
    retry_dist_m: float = 1.0               # check point -> next check point
    checks: int = 2                         # check points in total; no match at the last one -> LAND
    check_s: float = 3.0                    # hover and match at each check point
    forward_speed: float = 0.3              # m/s
    move_timeout_s: float = 20.0
    exclude_radius_m: float = 0.8           # a match this close to the registered QR is that QR again
    # --- after ALIGN at alt: straight down (no centring), hold, drop ---
    drop_alt_m: float = 2.0                 # descend to this altitude, then drop the payload
    descend_speed: float = 0.3              # m/s down (hard limit HARD_MAX_DESCENT), slows near drop_alt_m
    alt_tol_m: float = 0.15                 # drop altitude reached when within this
    descend_timeout_s: float = 30.0         # not at drop_alt_m after this long in DESCEND -> LAND
    # --- drop ---
    drop_hold_s: float = 1.0                # hold still at drop_alt_m (no alignment), then the drop
    hover_s: float = 3.0                    # not used by this mission (test_match_drop.py: aligned hold)
    servo_num: int = SERVO_NUM
    lower_time_s: float = LOWER_TIME_S
    settle_s: float = SETTLE_S
    raise_time_s: float = RAISE_TIME_S
    # --- gimbal: keep the camera looking down for the whole flight ---
    gimbal_check_s: float = 1.0             # re-send the pitch and read it back this often
    gimbal_lost_abort_s: float = 5.0        # camera reported off the pitch this long -> LAND in place
    # --- bench only (dry-run) ---
    bench_forward_camera: bool = False      # gimbal at 0 deg (forward), maths still as if looking down:
                                            # hold the QR `alt` m in front of the camera, up in the image = ahead

    UNUSED = ("ref", "hold_time_s", "done_hold_s", "end_action")
    # set in another section of drone_config.json (one place each), not in "final_qr_mission":
    # the spool in "spool", the MAVLink link and its freshness timeouts in "drone"
    FROM_SPOOL = ("servo_num", "lower_time_s", "settle_s", "raise_time_s")
    FROM_DRONE = ("conn", "hb_timeout", "pos_timeout")

    @classmethod
    def from_file(cls, path=DEFAULT_DRONE_CONFIG):
        """Defaults <- section "final_qr_mission" of drone_config.json (any field; CLI flags override this)."""
        cfg = cls()
        drone = DroneConfig.load(path)
        cfg.conn, cfg.hb_timeout, cfg.pos_timeout = drone.conn, drone.hb_timeout, drone.pos_timeout
        names = [f.name for f in fields(cls)
                 if f.name != "dry_run" and f.name not in cls.FROM_SPOOL + cls.FROM_DRONE]
        p = load_section("final_qr_mission", {k: getattr(cfg, k) for k in names}, path)
        for k in names:
            setattr(cfg, k, p[k])
        return cfg

    def check(self):
        errs = super().check()
        if not 0 < self.forward_speed <= base.HARD_MAX_SPEED:
            errs.append(f"forward_speed {self.forward_speed} outside 0..{base.HARD_MAX_SPEED} m/s")
        for k in ("register_dist_m", "check_dist_m", "retry_dist_m"):
            if not 0 < getattr(self, k) <= 10.0:
                errs.append(f"{k} {getattr(self, k)} outside 0..10 m")
        if self.checks < 1:
            errs.append("checks must be >= 1")
        for k in ("start_hover_s", "check_s", "hover_s", "register_timeout_s", "move_timeout_s"):
            if getattr(self, k) <= 0:
                errs.append(f"{k} must be > 0")
        if not 0 <= self.register_settle_s <= 10.0:
            errs.append(f"register_settle_s {self.register_settle_s} outside 0..10 s")
        if not 0 <= self.drop_hold_s <= 10.0:
            errs.append(f"drop_hold_s {self.drop_hold_s} outside 0..10 s")
        for k in ("lower_time_s", "raise_time_s"):
            if not 0 < getattr(self, k) <= MAX_RUN_S:
                errs.append(f"{k} {getattr(self, k)} outside 0..{MAX_RUN_S} s")
        if not 0 <= self.settle_s <= 30.0:
            errs.append(f"settle_s {self.settle_s} outside 0..30 s")
        if not base.HARD_MIN_ALT <= self.drop_alt_m <= self.alt:
            errs.append(f"drop_alt_m {self.drop_alt_m} outside {base.HARD_MIN_ALT}..alt ({self.alt}) m")
        if self.drop_alt_m < 2.0 * self.qr_size_m:
            errs.append(f"drop_alt_m {self.drop_alt_m} m < 2 x qr_size_m: the QR will not stay fully in view")
        if not 0 < self.descend_speed <= base.HARD_MAX_DESCENT:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{base.HARD_MAX_DESCENT} m/s")
        if not 0.05 <= self.alt_tol_m <= 0.5:
            errs.append(f"alt_tol_m {self.alt_tol_m} outside 0.05..0.5 m")
        if self.descend_timeout_s <= 0:
            errs.append("descend_timeout_s must be > 0")
        if not 0.2 <= self.gimbal_check_s <= 5.0:
            errs.append(f"gimbal_check_s {self.gimbal_check_s} outside 0.2..5 s")
        if self.gimbal_lost_abort_s <= self.gimbal_check_s:
            errs.append("gimbal_lost_abort_s must be larger than gimbal_check_s")
        if self.bench_forward_camera and not self.dry_run:
            errs.append("--bench-forward-camera is for the bench only: never with --fly")
        if self.bench_forward_camera and self.gimbal_pitch_deg != -90.0:
            errs.append("--bench-forward-camera needs the maths at --gimbal-pitch-deg -90 (the default)")
        return errs


# =====================================================================
# VISION: register in flight, then match against that reference
# =====================================================================
class FinalVision(Vision):
    """One background thread, mode set by the mission:
      idle      YOLO boxes only (display)
      register  Registrar on the QR nearest the image centre -> self.ref, + its position for the exclusion
      match     hybrid Verifier against self.ref -> pose of the confirmed QR (Vision._process)"""

    def __init__(self, cfg, cam, log):
        super().__init__(cfg, cam, log)
        self.mode = "idle"
        self.reg = None
        self.ref = None
        self.ref_pose = None                        # (fwd, right) of the registered QR when registered, m
        self.ref_frame = None
        # set by the mission once the reference is registered: exclude(fwd, right) -> True for the
        # registered QR itself. Its boxes are dropped BEFORE matching: from 5 m the camera sees about
        # +-2.4 m forward / back, so the reference is often in view next to the target, and two identical
        # QRs in one frame are never confirmed (the best must beat the second best by MARGIN).
        self.exclude = None
        self.excluded = 0                           # boxes dropped in the newest frame (display / log)

    def detect(self, frame):
        boxes, confs = super().detect(frame)
        self.excluded = 0
        if self.mode != "match" or self.exclude is None or not len(boxes):
            return boxes, confs
        c = self.cfg
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        keep = np.ones(len(boxes), bool)
        for i, b in enumerate(boxes):
            quad, _ = HM.get_quad(gray, b)
            pose = self.pnp.solve(quad, w, h) if quad is not None else None
            if pose is not None:                    # no pose -> kept: the matcher decides
                fwd, right, _ = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
                keep[i] = not self.exclude(fwd + c.cam_offset_fwd_m, right + c.cam_offset_right_m)
        self.excluded = int((~keep).sum())
        return boxes[keep], confs[keep]

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_mode(self, mode):
        if mode == "register":
            self.reg, self.ref, self.ref_pose = HM.Registrar(), None, None
        elif mode == "match":
            self.ver = HM.Verifier(self.ref)        # fresh vote history: only frames from now on count
        self.mode = mode                            # set last: the vision thread reads it per frame

    def _process(self, frame, ts):
        if self.mode == "match":
            return super()._process(frame, ts)
        c = self.cfg
        boxes, confs = self.detect(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        out = VisionOut(0, ts, frame, boxes, {"cands": []}, K=self.pnp.K(w, h))
        if self.mode != "register" or self.ref is not None:
            return out
        if not len(boxes):
            out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: no QR in view"
            return out
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        box = boxes[int(np.argmin(np.hypot(centres[:, 0] - w / 2, centres[:, 1] - h / 2)))]
        ref, msg = self.reg.add(gray, box)
        out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: {msg}"
        if ref is not None:
            quad, _ = HM.get_quad(gray, box)
            pose = self.pnp.solve(quad, w, h) if quad is not None else None
            if pose is not None:
                fwd, right, _ = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
                self.ref_pose = (fwd + c.cam_offset_fwd_m, right + c.cam_offset_right_m)
            self.ref_frame = frame.copy()
            self.ref = ref                          # last: the mission polls this
        return out


# =====================================================================
# GIMBAL: keep the camera looking down for the whole flight
# =====================================================================
class GimbalKeeper:
    """Background thread: every check_s re-sends the gimbal pitch and reads it back.
    preflight confirms the pitch once, but the A8 mini comes back from a reset (power dip, reboot) looking
    forward, and the HM30 radio loses UDP packets in bursts. While the reported pitch is off target the
    mission holds (every position assumes the camera looks down) and lands after gimbal_lost_abort_s."""

    def __init__(self, target_deg, check_s, log):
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
        """Seconds the camera has been reported off the target pitch (0 = looking down)."""
        t = self.off_since
        return 0.0 if t is None else time.time() - t

    def close(self):
        self._stop.set()
        self.thread.join(timeout=1.0)
        self.g.close()


# =====================================================================
# MISSION
# =====================================================================
class FinalMission(Mission):
    NAME = "final_qr_mission"

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.spool = None
        self.gimbal = None                          # GimbalKeeper, started at the end of preflight
        self.move_x0 = self.move_y0 = 0.0
        self.move_dist, self.move_next = 0.0, None
        self.checks_done = 0
        self.ref_ned = None                         # (north, east) of the registered QR, LOCAL_POSITION_NED
        self._tick_t = 0.0

    def make_vision(self):
        return FinalVision(self.cfg, self.cam, self.log)

    def start_vision(self):
        self.vision.start()

    def preflight(self):
        c = self.cfg
        if c.bench_forward_camera:
            set_gimbal_pitch(replace(c, gimbal_pitch_deg=0.0), self.log)
            c.set_gimbal = False                    # the base preflight must not point it down again
            self.log.warning(f"BENCH: gimbal forward (0 deg), maths as if looking down. Hold the QR {c.alt} m "
                             f"in front of the camera: up in the image = ahead of the drone, right = right")
        super().preflight()
        self.spool = SpoolServo(self.drone, servo_num=c.servo_num, lower_time_s=c.lower_time_s,
                                settle_s=c.settle_s, raise_time_s=c.raise_time_s)
        self.spool.request_output()
        try:
            self.spool.set_pwm(PWM_NEUTRAL)
        except SpoolError as exc:
            raise Abort(f"spool servo check failed: {exc}")
        self.log.info(f"spool servo {c.servo_num} OK: neutral accepted, FC output {self.spool.read_output()}")
        if c.set_gimbal and str(c.camera).startswith("rtsp"):     # off on the bench (bench_forward_camera)
            self.gimbal = GimbalKeeper(c.gimbal_pitch_deg, c.gimbal_check_s, self.log)
            self.log.info(f"gimbal: re-commanding pitch {c.gimbal_pitch_deg} deg every {c.gimbal_check_s} s "
                          f"for the whole flight")

    def gimbal_problem(self):
        g = self.gimbal
        if g is None:
            return ""                               # not watched (bench / video file)
        if g.pitch is None:
            self.log.warning("gimbal: no reply yet - continuing (gimbal is still re-commanded every "
                             f"{self.cfg.gimbal_check_s} s)")
            return ""
        if g.off_for() > 0:
            return f"gimbal at pitch {g.pitch:.1f} deg, not {self.cfg.gimbal_pitch_deg} deg"
        return ""

    def on_airborne(self):
        self.set_state(START_HOVER, f"airborne at {self.drone.rel_alt:.1f} m, hovering {self.cfg.start_hover_s} s")

    def set_state(self, new, reason):
        super().set_state(new, reason)
        if new == CHECK:
            self.est, self.misses = None, self.cfg.lost_results     # only matches seen here count
            self.vision.set_mode("match")

    # ------------------------------------------------------------ helpers
    def start_move(self, dist, next_state, reason):
        self.move_x0, self.move_y0 = self.drone.lx, self.drone.ly
        self.move_dist, self.move_next = dist, next_state
        self.vision.set_mode("idle")
        self.set_state(MOVE, f"{reason} - flying {dist} m forward")

    def moved(self):
        return math.hypot(self.drone.lx - self.move_x0, self.drone.ly - self.move_y0)

    def to_ned(self, fwd, right):
        """Body offset (forward, right) from the drone -> (north, east) in LOCAL_POSITION_NED."""
        d = self.drone
        h = math.radians(d.heading)
        return (d.lx + fwd * math.cos(h) - right * math.sin(h),
                d.ly + fwd * math.sin(h) + right * math.cos(h))

    def is_reference(self, fwd, right):
        """True if a QR at this body offset is the registered one (within exclude_radius_m of its ground
        position). Called by the vision thread for every box while matching."""
        if self.ref_ned is None or self.drone.heading is None:
            return False
        n, e = self.to_ned(fwd, right)
        return math.hypot(n - self.ref_ned[0], e - self.ref_ned[1]) < self.cfg.exclude_radius_m

    def ref_seen_again(self):
        return self.est is not None and self.is_reference(*self.est)

    def save_reference(self):
        c, v, log = self.cfg, self.vision, self.log
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(c.log_dir, f"reference_{stamp}.npz")
        v.ref.save(path)                            # also writes the module grid as .png
        cv2.imwrite(os.path.join(c.log_dir, f"reference_{stamp}.jpg"), v.ref_frame)
        log.info(f"reference QR ({v.ref.n}x{v.ref.n} modules) saved to {path} (+ .png, .jpg)")
        if v.ref_pose is not None and self.drone.heading is not None:
            self.ref_ned = self.to_ned(*v.ref_pose)
            v.exclude = self.is_reference           # from now on the reference never takes part in a match
            log.info(f"registered QR at fwd {v.ref_pose[0]:+.2f} m, right {v.ref_pose[1]:+.2f} m "
                     f"-> N {self.ref_ned[0]:.2f}, E {self.ref_ned[1]:.2f}")
        else:
            log.warning("registered QR position unknown (no pose / heading): it is not excluded at the checks")

    def land(self, reason):
        self.zero()
        self.set_state(LAND, reason)
        self.drone.land()                           # LAND mode: straight down
        return True

    # ------------------------------------------------------------ state machine
    def step(self, dt, new):
        """One state-machine tick with a fresh vision result. Returns True when the mission is finished."""
        c = self.cfg

        off = self.gimbal.off_for() if self.gimbal is not None and self.uses_vision() else 0.0
        if off > 0:
            if off > c.gimbal_lost_abort_s:
                return self.land(f"camera not looking down for {off:.1f} s (pitch {self.gimbal.pitch:.1f} deg) "
                                 f"- landing in place")
            # every QR position assumes the camera looks down: drop the track, re-acquire once it does again
            self.est, self.misses = None, c.lost_results
            self.zero(f"camera not looking down (pitch {self.gimbal.pitch:.1f} deg): holding, re-commanding")
            return False

        if self.state == START_HOVER:
            self.zero(f"hover {self.elapsed():.1f} / {c.start_hover_s} s")
            if self.elapsed() >= c.start_hover_s:
                self.start_move(c.register_dist_m, REGISTER, f"hovered {c.start_hover_s} s")
            return False

        if self.state == MOVE:
            dist = self.moved()
            if dist >= self.move_dist:
                self.zero()
                if self.move_next == REGISTER:
                    self.set_state(REGISTER, f"flew {dist:.2f} m - hovering {c.register_settle_s} s, then "
                                             f"registering the QR below (max {c.register_timeout_s} s)")
                else:
                    self.set_state(CHECK, f"flew {dist:.2f} m - check {self.checks_done + 1}/{c.checks}: "
                                          f"hovering {c.check_s} s, matching")
                return False
            if self.elapsed() > c.move_timeout_s:
                return self.land(f"move timeout {c.move_timeout_s} s at {dist:.2f} / {self.move_dist} m")
            # slow down before the point instead of braking after it (logs: 1 m moves ended at up to 1.36 m):
            # MOVE_SLOW_GAIN m/s per metre still to go, at least MOVE_MIN_SPEED so it always arrives
            target = min(c.forward_speed, max(MOVE_MIN_SPEED, MOVE_SLOW_GAIN * (self.move_dist - dist)))
            self.send(slew(self.vx, target, c.accel * dt), 0.0)
            self.note = f"forward {dist:.2f} / {self.move_dist} m"
            return False

        if self.state == REGISTER:
            if self.elapsed() < c.register_settle_s:    # hover still first: views taken while swaying are blurred
                self.zero(f"settling {self.elapsed():.1f} / {c.register_settle_s} s before registering")
                return False
            if self.vision.mode != "register":
                self.vision.set_mode("register")        # collect views only from now on
                self.log.info(f"register: hovered {c.register_settle_s} s at {self.drone.rel_alt:.1f} m - collecting views")
            if self.vision.ref is None:
                if self.elapsed() > c.register_settle_s + c.register_timeout_s:
                    return self.land(f"QR not registered in {c.register_timeout_s} s - landing in place")
                self.zero()
                return False
            self.save_reference()
            self.start_move(c.check_dist_m, CHECK, "QR registered")
            return False

        if self.state == CHECK:
            self.zero()
            if not self.lost():
                if not self.ref_seen_again():
                    self.set_state(ALIGN, f"SAME QR at check {self.checks_done + 1}/{c.checks}: "
                                          f"fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                    return False
                self.note = "registered QR seen again - ignored"
            if self.elapsed() >= c.check_s:
                self.checks_done += 1
                if self.checks_done < c.checks:
                    self.start_move(c.retry_dist_m, CHECK, f"no matching QR at check {self.checks_done}/{c.checks}")
                    return False
                return self.land(f"no matching QR at {c.checks} check points - landing in place")
            if not self.note:
                self.note = f"check {self.checks_done + 1}/{c.checks}: matching {self.elapsed():.1f} / {c.check_s} s"
            return False

        if self.state == SEARCH:
            if not self.lost():
                self.set_state(ALIGN, f"QR back at fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return False
            if self.elapsed() > c.search_timeout_s:
                return self.land(f"QR lost for {c.search_timeout_s} s - landing in place")
            self.zero("QR lost: hovering, waiting for it")
            return False

        if self.state == ALIGN:                     # only at alt: the one and only alignment
            if self.lost():
                self.set_state(SEARCH, f"QR lost during ALIGN - hovering {c.search_timeout_s} s")
                return False
            if self.elapsed() > c.align_timeout_s:
                return self.land(f"align timeout {c.align_timeout_s} s - landing in place")
            if self.misses:
                self.zero("QR missed this frame, holding")
                return False
            self.send(*self.control(dt))
            if not new:
                return False                        # count alignment once per vision result
            e = self.err()
            self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
            if self.aligned_count >= c.align_results:
                alt = self.drone.rel_alt
                if alt > c.drop_alt_m + c.alt_tol_m:
                    self.set_state(DESCEND, f"within {c.align_radius_m} m for {self.aligned_count} frames "
                                            f"(error {e:.2f} m) at {alt:.1f} m - straight down to {c.drop_alt_m} m")
                else:
                    self.set_state(HOVER, f"within {c.align_radius_m} m for {self.aligned_count} frames "
                                          f"(error {e:.2f} m) at {alt:.1f} m - holding {c.drop_hold_s} s, then the drop")
            return False

        if self.state == DESCEND:
            # straight down from the alignment point: no centring, and the QR is not needed any more
            # (lost QR / frozen camera do not stop it: uses_vision() is False here)
            alt = self.drone.rel_alt
            if alt <= c.drop_alt_m + c.alt_tol_m:
                self.zero()
                self.set_state(HOVER, f"at {alt:.2f} m (drop altitude {c.drop_alt_m} m) - holding "
                                      f"{c.drop_hold_s} s, then the drop")
                return False
            if self.elapsed() > c.descend_timeout_s:
                return self.land(f"descend timeout {c.descend_timeout_s} s at {alt:.1f} m - landing in place")
            # slow down over the last metre: 0.5 m/s per m above the drop altitude, at least 0.1 m/s
            target = min(c.descend_speed, max(0.1, 0.5 * (alt - c.drop_alt_m)))
            self.send(0.0, 0.0, slew(self.vz, target, c.accel * dt))
            self.note = f"straight down {alt:.2f} -> {c.drop_alt_m} m"
            return False

        if self.state == HOVER:                     # hold still at the drop altitude, no alignment
            self.zero(f"hold {self.elapsed():.1f} / {c.drop_hold_s} s before the drop")
            if self.elapsed() >= c.drop_hold_s:
                return self.deliver(f"held {c.drop_hold_s} s at {self.drone.rel_alt:.2f} m")
            return False

        return False

    def alt_hold_target(self):
        """Hold the takeoff altitude until the descent, the drop altitude from the hold before the drop to the end of
        the payload delivery. DESCEND commands its own vertical speed."""
        if self.state in (START_HOVER, MOVE, REGISTER, CHECK, SEARCH, ALIGN):
            return self.cfg.alt
        if self.state in (HOVER, PAYLOAD_DELIVERY):
            return self.cfg.drop_alt_m
        return None

    def uses_vision(self):
        """DESCEND and the hold before the drop fly blind (straight down, then hold still): a lost QR, a
        frozen camera or a gimbal off target must not stop them. Telemetry is still checked."""
        return self.state not in (DESCEND, HOVER)

    # ------------------------------------------------------------ payload
    def deliver(self, reason):
        c = self.cfg
        self.zero()
        self.set_state(PAYLOAD_DELIVERY, f"{reason} - lowering {c.lower_time_s} s, settling {c.settle_s} s, "
                                         f"retracting {c.raise_time_s} s")
        self.spool.deliver(self.delivery_interlock, self.delivery_tick)
        self.log.info("payload delivered, rope retracted")
        return self.land("payload delivered - landing in place")

    def delivery_interlock(self):
        """(ok, why) for lowering / settling. A mode change by the pilot raises PilotTookOver."""
        d = self.drone
        d.check_pilot()
        if not d.armed():
            return False, "vehicle disarmed"
        return d.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)

    def delivery_tick(self):
        """Every ~50 ms while the spool runs: at loop_hz, hold position, log and update the display."""
        now = time.time()
        if now - self._tick_t < 1.0 / self.cfg.loop_hz:
            return
        self._tick_t = now
        d = self.drone
        if d.flightmode == "GUIDED" and d.armed() and not d.rc_failsafe:   # never command after a takeover
            self.send(0.0, 0.0)
        out = self.vision.latest()
        if out is not None:
            self.out = out                          # live picture only, no tracking / control
        self.note = f"payload: {self.spool.phase} {now - self.spool.phase_t0:.1f} s"
        self.log_row(now, now - self.out.ts if self.out is not None else float("nan"), False)
        self.show()

    def emergency(self, reason):
        if self.spool is not None:
            self.spool.stop()
        super().emergency(reason)

    def close(self):
        if self.gimbal is not None:
            self.gimbal.close()
        super().close()


if __name__ == "__main__":
    base.main(FinalConfig, FinalMission, __doc__)
