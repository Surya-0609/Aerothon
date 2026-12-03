#!/usr/bin/env python3
"""
qr_pnp_align.py  --  SAE AeroTHON 2026, Team VaanYukthi
Hover exactly above the registered target QR on the ground, using solvePnP for a metric position.

    PREFLIGHT -> TAKEOFF -> SEARCH -> ALIGN -> HOLD (keeps correcting over the QR)
                              ^         |        |
                              +--lost---+--lost--+

How the position is measured:
  YOLO box -> hybrid matcher (ONLY the registered target QR is accepted; corners refined on the
  finder patterns) -> cv2.solvePnP(SOLVEPNP_IPPE_SQUARE) with the A8 mini calibration and the real
  QR size -> QR centre in the camera frame (metres) -> rotated by the gimbal pitch into the body
  frame (forward, right, down) -> P-controller on forward / right velocity.
  Altitude is never changed (vz = 0) and heading is held (yaw rate 0).

  * The camera matrix is scaled from the calibration size (1920x1080) to the stream size. If the
    aspect ratio differs the script refuses: the metres would be wrong.
  * The 4-way rotation of the QR does not change its centre, so it does not matter here.
  * The A8 mini keeps its pitch level-stabilised, so -90 deg looks straight down while the drone tilts.

Target QR: loaded from --ref (target_ref_hybrid.npz, as saved by qr_hybrid_matcher_fast.py).
If that file does not exist, PREFLIGHT registers the target live: show the QR to the camera before
takeoff, it is saved to --ref.

DRY-RUN IS THE DEFAULT: vision + state machine run, a simulated vehicle is used, and every MAVLink
command is only PRINTED. Nothing is sent until you pass --fly.

    python qr_pnp_align.py                                     # dry-run on the SIYI stream
    python qr_pnp_align.py --camera test.mp4 --loop-video      # dry-run on a recording
    python qr_pnp_align.py --fly                               # REAL FLIGHT (same link as set_mode.py)

BENCH-CHECK THE SIGNS BEFORE THE FIRST FLIGHT (dry-run, gimbal down, QR on the floor):
    move the QR towards the drone's nose  -> "fwd" must go POSITIVE and vx must be +
    move the QR to the drone's right      -> "right" must go POSITIVE and vy must be +
    hold the camera 2.00 m above the QR   -> "height" must read ~2.00 m (checks --qr-size-m)
    If fwd AND right are both inverted, the video is upside down: --image-rotated-180.

Every AlignConfig field below is also a command-line flag (qr_size_m -> --qr-size-m, ...).
A JSON file of overrides can be given with --config.

Safety (same rules as green_banner_align.py):
  * Pilot changes mode (LOITER/RTL/LAND/...) or radio failsafe -> stop, send NOTHING more, exit.
    This is also how HOLD normally ends: switch to LOITER on the RC.
  * Stale camera frame / stale vision result / stale telemetry -> zero velocity.
  * Target lost -> zero velocity immediately, back to SEARCH (hover in place).
  * Ctrl-C / q in the window / any error -> zero velocity, then LAND (or hold: --abort-action hold).
  * Hard limits below cannot be raised from the command line. vz is always 0.
"""
import argparse
import csv
import importlib.util
import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OFFBOARD_DIR = os.path.dirname(HERE)                        # .../offboard processing
AERO_DIR = os.path.dirname(OFFBOARD_DIR)                    # .../aero
GREEN_BANNER_DIR = os.path.join(OFFBOARD_DIR, "green banner")
# banner_detector, camera_stream, green_banner_align and set_mode live in the green banner folder
if GREEN_BANNER_DIR not in sys.path:
    sys.path.insert(0, GREEN_BANNER_DIR)

from banner_detector import AMBER, GREEN, GREY, RED, WHITE, put
from camera_stream import CAMERA_SOURCE, FRAME_HEIGHT, FRAME_WIDTH, CameraStream
from green_banner_align import Abort, clamp, set_gimbal_pitch, slew
from set_mode import DEFAULT_CONN


def first_existing(*paths):
    """First path that exists (the first one if none does, so the error message names it)."""
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]

# ---- HARD LIMITS (not overridable) ----
HARD_MAX_ALT = 5.0          # m
HARD_MIN_ALT = 1.0          # m
HARD_MAX_SPEED = 1.0        # m/s, horizontal speed (vector)


def load_matcher():
    """qr_hybrid_matcher_fast.py, imported from its file (a download may have added ' (1)' to the name)."""
    for folder in (HERE, OFFBOARD_DIR, AERO_DIR):
        for name in ("qr_hybrid_matcher_fast.py", "qr_hybrid_matcher_fast (1).py"):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                spec = importlib.util.spec_from_file_location("qr_hybrid_matcher_fast", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    raise ImportError(f"qr_hybrid_matcher_fast.py not found in {HERE}, {OFFBOARD_DIR} or {AERO_DIR}")


HM = load_matcher()


# =====================================================================
# CONFIG
# =====================================================================
@dataclass
class AlignConfig:
    # --- links ---
    conn: str = DEFAULT_CONN                # same link as set_mode.py (udpout to the HM30)
    camera: str = CAMERA_SOURCE
    frame_width: int = FRAME_WIDTH          # webcam only
    frame_height: int = FRAME_HEIGHT
    loop_video: bool = False
    # --- vision ---
    model: str = os.path.join(HERE, "best.pt")
    imgsz: int = 640
    conf: float = 0.30
    ref: str = os.path.join(HERE, "target_ref_hybrid.npz")   # registered live in PREFLIGHT if missing
    register_timeout_s: float = 60.0
    # --- solvePnP ---
    calib: str = first_existing(os.path.join(HERE, "..", "calib", "a8mini_calib.json"),
                                os.path.join(AERO_DIR, "a8mini_calib.json"),
                                os.path.join(AERO_DIR, "skyscan_mission", "calibration", "a8mini_calib.json"))
    qr_size_m: float = 1.0                  # outer edge of the finder squares, NOT the white border
    max_reproj_px: float = 5.0              # pose rejected if the corners reproject worse than this
    max_height_err: float = 0.4             # pose rejected if its height differs from rel_alt by > 40 %
                                            # (bad corners, or a wrong qr_size_m)
    image_rotated_180: bool = False         # video upside down (ROTATE_IMAGE_180 in gimbal_control.py)
    cam_offset_fwd_m: float = 0.0           # camera position relative to the drone centre
    cam_offset_right_m: float = 0.0
    # --- gimbal (SIYI SDK via gimbal_control.py, RTSP source only) ---
    set_gimbal: bool = True
    gimbal_pitch_deg: float = -90.0         # -90 = straight down. Also used for the camera->body rotation
    # --- flight ---
    alt: float = 4.0                        # takeoff / hover altitude AGL (m)
    loop_hz: float = 10.0                   # control + setpoint rate
    # --- freshness ---
    max_frame_age: float = 0.3              # s; older newest camera frame -> zero velocity
    max_result_age: float = 0.6             # s; older vision result (frame arrival -> now) -> zero velocity
    camera_lost_abort_s: float = 5.0
    vision_lost_abort_s: float = 5.0        # no fresh vision result this long -> abort (the state timeouts
                                            # only run on fresh results, so without this it hovers forever)
    hb_timeout: float = 2.5
    pos_timeout: float = 1.0
    link_lost_abort_s: float = 5.0
    preflight_camera_timeout: float = 30.0
    # --- tracking ---
    lost_results: int = 5                   # consecutive vision results without the target = lost
    ema_alpha: float = 0.5                  # smoothing of the measured position (1 = none)
    # --- SEARCH (hover in place, wait for the target) ---
    search_timeout_s: float = 60.0
    # --- ALIGN / HOLD controller ---
    kp: float = 0.4                         # m/s per metre of horizontal error
    deadband_m: float = 0.05
    max_speed: float = 0.4                  # m/s, horizontal speed clamp
    accel: float = 0.4                      # m/s^2 rate limit on each axis
    align_radius_m: float = 0.15            # horizontal error below this counts as aligned
    align_results: int = 10                 # K consecutive aligned results -> HOLD
    align_timeout_s: float = 60.0
    realign_radius_m: float = 0.40          # error above this in HOLD -> back to ALIGN
    # --- HOLD / end ---
    hold_time_s: float = 0.0                # 0 = hover over the QR until the pilot switches mode
    done_hold_s: float = 3.0
    end_action: str = "hold"                # after hold_time_s or a timeout: "hold" | "land"
    abort_action: str = "land"              # on Ctrl-C / error: "land" | "hold"
    # --- output ---
    log_dir: str = os.path.join(HERE, "logs")
    record: str = ""                        # path of an overlay video to record ("" = off)
    display: bool = True
    dry_run: bool = True                    # set False only with --fly

    CHOICES = {"end_action": ("land", "hold"), "abort_action": ("land", "hold")}
    UNUSED = ()                             # fields a subclass does not use: no CLI flag for them

    def validate(self):
        errs = self.check()
        if errs:
            sys.exit("[!] Refusing config:\n    " + "\n    ".join(errs))

    def check(self):
        """List of config errors (subclasses add their own)."""
        errs = []
        if not HARD_MIN_ALT <= self.alt <= HARD_MAX_ALT:
            errs.append(f"alt {self.alt} outside {HARD_MIN_ALT}..{HARD_MAX_ALT} m")
        if self.alt < 2.0 * self.qr_size_m:
            errs.append(f"alt {self.alt} m < 2 x qr_size_m: a {self.qr_size_m} m QR will not stay fully in view")
        if not 0 < self.max_speed <= HARD_MAX_SPEED:
            errs.append(f"max_speed {self.max_speed} outside 0..{HARD_MAX_SPEED} m/s")
        if not 0.05 <= self.qr_size_m <= 5.0:
            errs.append(f"qr_size_m {self.qr_size_m} outside 0.05..5 m")
        if not 5.0 <= self.loop_hz <= 30.0:
            errs.append(f"loop_hz {self.loop_hz} outside 5..30 (setpoints must keep flowing)")
        if not 0.0 < self.ema_alpha <= 1.0:
            errs.append(f"ema_alpha {self.ema_alpha} outside 0..1")
        if self.vision_lost_abort_s <= self.max_result_age:
            errs.append("vision_lost_abort_s must be larger than max_result_age")
        if self.realign_radius_m <= self.align_radius_m:
            errs.append("realign_radius_m must be larger than align_radius_m")
        for k in ("end_action", "abort_action"):
            if getattr(self, k) not in ("land", "hold"):
                errs.append(f"{k} must be 'land' or 'hold'")
        if not os.path.exists(self.calib):
            errs.append(f"calibration file not found: {self.calib}")
        return errs


def parse_config(cls=AlignConfig, description=__doc__):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help=f"JSON file with {cls.__name__} overrides (CLI flags win)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fly", action="store_true", help="REALLY send MAVLink commands")
    g.add_argument("--dry-run", action="store_true", help="(default) simulate the vehicle, print commands")
    for f in fields(cls):
        if f.name == "dry_run" or f.name in cls.UNUSED:
            continue
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None,
                            help=f"(default {f.default})")
        else:
            ap.add_argument(flag, type=type(f.default), default=None, choices=cls.CHOICES.get(f.name),
                            help=f"(default {f.default})")
    args = ap.parse_args()

    cfg = cls()
    if args.config:
        with open(args.config) as fh:
            for k, v in json.load(fh).items():
                if k == "dry_run":
                    continue                     # only --fly can turn dry-run off
                if not hasattr(cfg, k):
                    sys.exit(f"[!] unknown key {k!r} in {args.config}")
                setattr(cfg, k, v)
    for f in fields(cls):
        v = getattr(args, f.name, None)
        if v is not None and f.name != "dry_run":
            setattr(cfg, f.name, v)
    cfg.dry_run = not args.fly
    cfg.validate()
    return cfg


# =====================================================================
# POSE  (solvePnP)
# =====================================================================
class QRPose:
    """solvePnP on the 4 QR corners, with the a8mini_calibrate.py calibration scaled to the stream size."""

    def __init__(self, calib_path, qr_size_m):
        with open(calib_path) as f:
            cal = json.load(f)
        self.K0 = np.array(cal["camera_matrix"], np.float64)
        self.dist = np.array(cal["dist_coeffs"], np.float64).reshape(-1, 1)
        self.size0 = (int(cal["image_width"]), int(cal["image_height"]))
        s = qr_size_m / 2.0
        # SOLVEPNP_IPPE_SQUARE order: top-left, top-right, bottom-right, bottom-left.
        # order_corners() gives exactly that order on screen (clockwise from the top-left).
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
        self._K = {}

    def K(self, w, h):
        if (w, h) not in self._K:
            w0, h0 = self.size0
            if abs(w / h - w0 / h0) > 0.01:
                raise ValueError(f"stream is {w}x{h} but the calibration is {w0}x{h0}: different aspect "
                                 f"ratio, the camera matrix cannot be scaled. Calibrate at this resolution.")
            K = self.K0.copy()
            K[0] *= w / w0                      # fx, cx
            K[1] *= h / h0                      # fy, cy
            self._K[(w, h)] = K
        return self._K[(w, h)]

    def solve(self, quad, w, h):
        """quad (4x2 px) -> dict(rvec, tvec, t, reproj) or None.
        t = QR centre in the camera frame: x right, y down, z along the optical axis (m)."""
        K = self.K(w, h)
        img = HM.order_corners(quad).astype(np.float64).reshape(4, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(self.obj, img, K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2, 0] <= 0:
            return None
        proj, _ = cv2.projectPoints(self.obj, rvec, tvec, K, self.dist)
        err = float(np.linalg.norm(proj.reshape(4, 2) - img.reshape(4, 2), axis=1).mean())
        return {"rvec": rvec, "tvec": tvec, "t": tvec.ravel(), "reproj": err}


def cam_to_body(t, pitch_deg, rotated_180=False):
    """Camera frame (x right, y down, z optical axis) -> body (forward, right, down), gimbal yaw 0.
    pitch_deg: gimbal pitch, negative = looking down (-90: image top = nose, so forward = -y)."""
    x, y, z = (float(v) for v in t)
    if rotated_180:
        x, y = -x, -y
    th = math.radians(pitch_deg)
    return (y * math.sin(th) + z * math.cos(th),
            x,
            y * math.cos(th) - z * math.sin(th))


# =====================================================================
# VISION  (background thread)
# =====================================================================
@dataclass
class VisionOut:
    seq: int
    ts: float                   # arrival time of the frame this result is from
    frame: np.ndarray
    boxes: np.ndarray
    res: dict                   # hybrid Verifier result
    pose: dict = None           # None = target not confirmed / pose rejected
    K: np.ndarray = None
    ms: float = 0.0
    note: str = ""


class Vision:
    """Newest camera frame -> YOLO -> target check (hybrid matcher) -> solvePnP, in its own thread.
    The control loop only reads the newest result, so slow vision never delays the setpoint stream."""

    MAX_ERRORS = 10             # consecutive processing errors before the thread gives up

    def __init__(self, cfg, cam, log):
        from ultralytics import YOLO
        self.cfg, self.cam, self.log = cfg, cam, log
        if not os.path.exists(cfg.model):
            raise Abort(f"model not found: {cfg.model}")
        log.info(f"loading YOLO model {cfg.model}")
        self.model = YOLO(cfg.model, task="detect")
        self.predict_kw = {}
        if str(cfg.model).endswith(".pt"):
            import torch
            if torch.cuda.is_available():
                self.model.to("cuda:0")
                self.predict_kw = dict(device=0, half=True)
                log.info(f"YOLO on GPU: {torch.cuda.get_device_name(0)}")
            else:
                log.info("CUDA not available - YOLO on CPU")
        self.pnp = QRPose(cfg.calib, cfg.qr_size_m)
        self.ver = None
        self.lock = threading.Lock()
        self.out, self.seq, self.error = None, 0, None
        self._stop = threading.Event()
        self.thread = None

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=self.cfg.imgsz, conf=self.cfg.conf, verbose=False,
                               **self.predict_kw)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def register(self, timeout, show):
        """PREFLIGHT, main thread: collect HM.REG_SHOTS good views of the target QR -> HM.Reference."""
        reg, t0, last_ts = HM.Registrar(), time.time(), 0.0
        self.log.info(f"REGISTER: show the TARGET QR to the camera ({HM.REG_SHOTS} sharp views needed)")
        while time.time() - t0 < timeout:
            frame, ts = self.cam.read()
            if frame is None or ts == last_ts:
                time.sleep(0.005)
                continue
            last_ts = ts
            boxes, confs = self.detect(frame)
            msg = "no QR"
            if len(boxes):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ref, msg = reg.add(gray, boxes[int(np.argmax(confs))])
                if ref is not None:
                    return ref
            if show:
                out = frame.copy()
                for b in boxes:
                    x1, y1, x2, y2 = [int(v) for v in b]
                    cv2.rectangle(out, (x1, y1), (x2, y2), AMBER, 2)
                put(out, f"REGISTER target QR  {reg.progress()}/{HM.REG_SHOTS}  ({msg})", (20, 40), AMBER, 0.8)
                cv2.imshow("qr_pnp_align", fit_display(out))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt("q pressed in the window")
        raise Abort(f"target QR not registered in {timeout} s")

    def start(self, ref):
        self.ver = HM.Verifier(ref)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def latest(self):
        with self.lock:
            return self.out

    def close(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=2.0)

    def _run(self):
        last_ts, errors = 0.0, 0
        while not self._stop.is_set():
            frame, ts = self.cam.read()
            if frame is None or ts == last_ts:
                time.sleep(0.003)
                continue
            last_ts = ts
            t0 = time.perf_counter()
            try:
                out = self._process(frame, ts)
                errors = 0
            except Exception as exc:                    # one bad frame must not kill the mission...
                errors += 1
                self.log.warning(f"vision error ({errors}/{self.MAX_ERRORS}): {exc!r}")
                if errors >= self.MAX_ERRORS:           # ...but a permanent problem must stop it
                    self.error = repr(exc)
                    return
                out = VisionOut(0, ts, frame, np.zeros((0, 4)), {"cands": []}, note=f"error {exc!r}")
            out.ms = 1000.0 * (time.perf_counter() - t0)
            with self.lock:
                self.seq += 1
                out.seq = self.seq
                self.out = out

    def _process(self, frame, ts):
        c = self.cfg
        boxes, confs = self.detect(frame)
        if len(boxes) > HM.MATCH_MAX_BOXES:
            boxes = boxes[np.argsort(-confs)[:HM.MATCH_MAX_BOXES]]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        res = self.ver.update(gray, boxes)
        out = VisionOut(0, ts, frame, boxes, res, K=self.pnp.K(w, h))
        if not res["confirmed"]:
            return out
        best = res["cands"][0]
        pose = self.pnp.solve(best["quad"], w, h)
        if pose is None:
            out.note = "solvePnP failed"
            return out
        if pose["reproj"] > c.max_reproj_px:
            out.note = f"pose rejected: reprojection {pose['reproj']:.1f} px"
            return out
        fwd, right, down = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
        pose.update(fwd=fwd + c.cam_offset_fwd_m, right=right + c.cam_offset_right_m, height=down,
                    quad=best["quad"], score=best["grid"], sift=best["sift"])
        out.pose = pose
        return out


def fit_display(img, max_w=1280):
    if img.shape[1] <= max_w:
        return img
    return cv2.resize(img, None, fx=max_w / img.shape[1], fy=max_w / img.shape[1])


# =====================================================================
# MISSION
# =====================================================================
PREFLIGHT, TAKEOFF, SEARCH, ALIGN, HOLD, DONE = "PREFLIGHT", "TAKEOFF", "SEARCH", "ALIGN", "HOLD", "DONE"

CSV_COLUMNS = ["t_wall", "t_mission", "result_age", "new_result", "vision_ms", "state", "confirmed",
               "score", "sift", "reproj_px", "fwd_raw", "right_raw", "height_m", "fwd_est", "right_est",
               "err_m", "vx", "vy", "mode", "alt", "heading", "note"]


class Mission:
    NAME = "qr_pnp_align"                           # window title, log / csv file prefix

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.drone, self.cam, self.vision = None, None, None
        self.state, self.state_t0 = PREFLIGHT, time.time()
        self.vx = self.vy = 0.0                         # last commanded (after limits)
        self.out = None                                 # newest vision result
        self.est = None                                 # smoothed (fwd, right) of the QR, m
        self.misses = cfg.lost_results                  # starts "lost"
        self.aligned_count = 0
        self.note = ""
        self.writer = None
        self.loop_fps = 0.0
        os.makedirs(cfg.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(cfg.log_dir, f"{self.NAME}_{stamp}.csv")
        self.csv_f = open(self.csv_path, "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(CSV_COLUMNS)
        self.t_start = time.time()

    # ------------------------------------------------------------ state + commands
    def set_state(self, new, reason):
        self.log.info(f"STATE {self.state} -> {new}: {reason}")
        self.state, self.state_t0 = new, time.time()
        if new in (SEARCH, DONE):
            self.zero()
        if new == ALIGN:
            self.aligned_count = 0

    def elapsed(self):
        return time.time() - self.state_t0

    def send(self, vx, vy):
        """The ONLY place a velocity setpoint is produced. Hard clamp, vz = 0, yaw rate 0, telemetry check."""
        sp = math.hypot(vx, vy)
        if sp > HARD_MAX_SPEED:
            vx, vy = vx * HARD_MAX_SPEED / sp, vy * HARD_MAX_SPEED / sp
        ok, why = self.drone.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)
        if not ok:
            vx = vy = 0.0
            self.note = why
        self.vx, self.vy = vx, vy
        self.drone.send_body_velocity(vx, vy, 0.0, 0.0)

    def zero(self, note=None):
        if note:
            self.note = note
        self.send(0.0, 0.0)

    def control(self, dt):
        """P-controller on the smoothed QR position, with deadband, clamp and rate limit."""
        c = self.cfg

        def axis(err, current):
            e = 0.0 if abs(err) <= c.deadband_m else err - math.copysign(c.deadband_m, err)
            return slew(current, clamp(c.kp * e, -c.max_speed, c.max_speed), c.accel * dt)

        vx, vy = axis(self.est[0], self.vx), axis(self.est[1], self.vy)
        sp = math.hypot(vx, vy)
        if sp > c.max_speed:
            vx, vy = vx * c.max_speed / sp, vy * c.max_speed / sp
        return vx, vy

    # ------------------------------------------------------------ tracking
    def update_track(self, out):
        """Called once per NEW vision result."""
        p = out.pose
        if p is None:
            self.misses += 1
            return
        alt = self.drone.rel_alt
        if alt > 0.5 and abs(p["height"] - alt) > self.cfg.max_height_err * alt:
            self.misses += 1
            self.note = f"pose rejected: height {p['height']:.2f} m vs alt {alt:.2f} m (check qr_size_m)"
            return
        a = self.cfg.ema_alpha
        if self.lost():
            self.est = [p["fwd"], p["right"]]           # re-acquired: no smoothing from a stale value
        else:
            self.est = [a * p["fwd"] + (1 - a) * self.est[0], a * p["right"] + (1 - a) * self.est[1]]
        self.misses = 0

    def lost(self):
        return self.est is None or self.misses >= self.cfg.lost_results

    def err(self):
        return None if self.est is None else math.hypot(*self.est)

    # ------------------------------------------------------------ preflight / takeoff
    def preflight(self):
        c, log = self.cfg, self.log
        log.info(f"STATE {PREFLIGHT}: {'DRY-RUN (nothing is sent)' if c.dry_run else '*** LIVE: --fly ***'}")
        set_gimbal_pitch(c, log)
        # YOLO is imported, loaded and warmed up BEFORE the stream is opened: that work starves the RTSP
        # reader thread for seconds, after which the SIYI stream could freeze for 10 s (camera stale -> abort).
        # Measured on the bench: camera first -> 1 of 2 starts froze 10.1 s; model first -> 0 of 2.
        self.load_vision()
        log.info(f"opening camera {c.camera!r}")
        self.cam = CameraStream(c.camera, c.frame_width, c.frame_height, loop=c.loop_video)
        if not self.cam.wait_first_frame(c.preflight_camera_timeout):
            raise Abort(f"camera: no frame in {c.preflight_camera_timeout} s ({self.cam.error})")
        n0, t0 = self.cam.frame_count, time.time()
        time.sleep(2.0)
        fps = (self.cam.frame_count - n0) / (time.time() - t0)
        if fps < 5 or self.cam.age() > c.max_frame_age:
            raise Abort(f"camera not streaming well: {fps:.1f} fps, newest frame {self.cam.age():.2f} s old")
        frame = self.cam.read()[0]
        h, w = frame.shape[:2]
        log.info(f"camera OK: {fps:.1f} fps, frame {w}x{h}")
        self.vision.cam = self.cam
        self.setup_vision(frame)

        if c.dry_run:
            from drone_control import DryRunDrone
            self.drone = DryRunDrone(c.conn)
        else:
            from drone_control import Drone
            self.drone = Drone(c.conn)
        d = self.drone
        d.request_streams()
        d.wait(2)                    # let messages arrive; aborts if radio failsafe active
        if not d.have_local:
            raise Abort("No LOCAL_POSITION_NED received. Not flying.")
        d.wait_gps()
        ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
        if not ok:
            raise Abort(f"telemetry not fresh: {why}")

    def make_vision(self):
        return Vision(self.cfg, self.cam, self.log)

    def load_vision(self):
        """YOLO loaded + warmed up on a blank 1920x1080 frame (CUDA set-up), before any camera is open."""
        t0 = time.perf_counter()
        self.vision = self.make_vision()                # self.cam is still None: set once the stream is open
        blank = np.zeros((1080, 1920, 3), np.uint8)
        for _ in range(3):
            self.vision.detect(blank)
        self.log.info(f"YOLO loaded and warmed up in {time.perf_counter() - t0:.1f} s")

    def setup_vision(self, frame):
        """Camera-matrix check + one detection on the real stream size, then start the vision thread."""
        c, log = self.cfg, self.log
        h, w = frame.shape[:2]
        try:
            K = self.vision.pnp.K(w, h)
        except ValueError as exc:
            raise Abort(str(exc))
        log.info(f"camera matrix scaled to {w}x{h}: fx {K[0, 0]:.0f}  fy {K[1, 1]:.0f}  "
                 f"cx {K[0, 2]:.0f}  cy {K[1, 2]:.0f}.  A {c.qr_size_m} m QR at {c.alt} m "
                 f"= {c.qr_size_m * K[0, 0] / c.alt:.0f} px wide")
        t0 = time.perf_counter()
        self.vision.detect(frame)                       # real shape (the warm-up was on a blank 1920x1080)
        log.info(f"YOLO on the stream: {1000 * (time.perf_counter() - t0):.0f} ms per frame")
        self.start_vision()

    def start_vision(self):
        c, log = self.cfg, self.log
        if os.path.exists(c.ref):
            ref = HM.Reference.load(c.ref)
            log.info(f"target QR loaded from {c.ref} (N={ref.n})")
        else:
            log.info(f"no target file {c.ref} - registering live")
            ref = self.vision.register(c.register_timeout_s, c.display)
            ref.save(c.ref)
            log.info(f"target QR registered (N={ref.n}), saved to {c.ref}")
        self.vision.start(ref)

    def takeoff(self):
        self.set_state(TAKEOFF, "preflight OK")
        d = self.drone
        d.set_mode("GUIDED")
        d.arm()
        d.takeoff(self.cfg.alt)      # must follow arm quickly (auto-disarm if idle)

    # ------------------------------------------------------------ main loop
    def run(self):
        c = self.cfg
        self.preflight()
        self.takeoff()
        self.on_airborne()
        period = 1.0 / c.loop_hz
        next_t = time.time()
        last_seq, last_tick = 0, time.time()
        stale_since, link_bad_since, vision_bad_since = None, None, None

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
            if self.vision.error:
                raise Abort(f"vision stopped: {self.vision.error}")

            # 2) newest vision result
            out = self.vision.latest()
            new = out is not None and out.seq != last_seq
            if new:
                last_seq, self.out = out.seq, out
                self.update_track(out)
                if out.note:
                    self.note = out.note
            age = now - out.ts if out is not None else float("inf")

            # 3) freshness gates
            tel_ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
            if not tel_ok:
                link_bad_since = link_bad_since or now
                self.zero(why)
                if now - link_bad_since > c.link_lost_abort_s:
                    raise Abort(f"telemetry lost for {now - link_bad_since:.1f} s")
            elif self.cam.age() > c.max_frame_age:
                link_bad_since = None
                stale_since = stale_since or now
                self.zero(f"stale frame {self.cam.age():.2f} s")
                if now - stale_since > c.camera_lost_abort_s:
                    raise Abort(f"camera stale for {now - stale_since:.1f} s")
            elif age > c.max_result_age:
                link_bad_since = stale_since = None
                vision_bad_since = vision_bad_since or now
                self.zero(f"vision result {age:.2f} s old")
                if now - vision_bad_since > c.vision_lost_abort_s:
                    raise Abort(f"no fresh vision result for {now - vision_bad_since:.1f} s (vision too slow?)")
            else:
                link_bad_since = stale_since = vision_bad_since = None
                if self.step(dt, new):
                    break

            self.log_row(now, age, new)
            self.show()
            next_t += period
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.time()

    def on_airborne(self):
        self.set_state(SEARCH, f"airborne at {self.drone.rel_alt:.1f} m")

    def step(self, dt, new):
        """One state-machine tick with a fresh vision result. Returns True when the mission is finished."""
        c = self.cfg

        if self.state == SEARCH:
            if not self.lost():
                self.set_state(ALIGN, f"target QR at fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return self.step(dt, new)
            if self.elapsed() > c.search_timeout_s:
                self.set_state(DONE, f"search timeout {c.search_timeout_s} s - target not found")
                return False
            self.zero("search: hovering, waiting for the target QR")
            return False

        if self.state in (ALIGN, HOLD):
            if self.lost():
                self.set_state(SEARCH, f"target lost during {self.state}")
                return False
            if self.state == ALIGN and self.elapsed() > c.align_timeout_s:
                self.set_state(DONE, f"align timeout {c.align_timeout_s} s")
                return False
            if self.misses:
                self.zero("target missed this frame, holding")
                return False
            self.send(*self.control(dt))
            if not new:
                return False                             # count alignment once per vision result
            e = self.err()
            if self.state == ALIGN:
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
                if self.aligned_count >= c.align_results:
                    self.set_state(HOLD, f"within {c.align_radius_m} m for {self.aligned_count} results "
                                         f"(error {e:.2f} m)")
            elif e > c.realign_radius_m:
                self.set_state(ALIGN, f"error {e:.2f} m > {c.realign_radius_m} m - re-align")
            elif c.hold_time_s > 0 and self.elapsed() >= c.hold_time_s:
                self.set_state(DONE, f"held over the QR for {c.hold_time_s} s")
            return False

        if self.state == DONE:
            self.zero()
            if self.elapsed() < c.done_hold_s:
                return False
            if c.end_action == "land":
                self.log.info("DONE: landing")
                self.drone.land()
                return True
            self.note = "holding - switch mode on the RC to take over"
            return False
        return False

    # ------------------------------------------------------------ logging / display
    def log_row(self, now, age, new):
        o, d = self.out, self.drone
        p = o.pose if o is not None else None
        e = self.err()
        self.csv.writerow([
            f"{now:.3f}", f"{now - self.t_start:.3f}", f"{age:.3f}", int(new),
            "" if o is None else f"{o.ms:.0f}", self.state, int(p is not None),
            "" if p is None else f"{p['score']:.3f}", "" if p is None or p["sift"] is None else p["sift"],
            "" if p is None else f"{p['reproj']:.2f}", "" if p is None else f"{p['fwd']:+.3f}",
            "" if p is None else f"{p['right']:+.3f}", "" if p is None else f"{p['height']:.2f}",
            "" if self.est is None else f"{self.est[0]:+.3f}", "" if self.est is None else f"{self.est[1]:+.3f}",
            "" if e is None else f"{e:.3f}", f"{self.vx:.3f}", f"{self.vy:.3f}", d.flightmode,
            f"{d.rel_alt:.2f}", "" if d.heading is None else f"{d.heading:.1f}", self.note])

    def show(self):
        c, o = self.cfg, self.out
        if (not c.display and not c.record) or o is None:
            return
        img = o.frame.copy()
        K = o.K
        if K is not None:                               # principal point = where the QR centre is driven to
            cv2.drawMarker(img, (int(K[0, 2]), int(K[1, 2])), WHITE, cv2.MARKER_CROSS, 40, 2)
        for b in o.boxes:
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
        for cand in o.res.get("cands", []):
            q = cand["quad"].astype(np.int32)
            cv2.polylines(img, [q], True, AMBER, 2)
            put(img, cand.get("label") or f"grid {cand['grid']:.2f}", tuple(q[0]), AMBER, 0.6)
        p = o.pose
        if p is not None:
            cv2.polylines(img, [p["quad"].astype(np.int32)], True, GREEN, 3)
            cv2.drawFrameAxes(img, K, self.vision.pnp.dist, p["rvec"], p["tvec"], c.qr_size_m / 2, 3)
        d = self.drone
        lines = [(f"STATE {self.state}   mode {d.flightmode}   alt {d.rel_alt:.1f} m"
                  f"{'   DRY-RUN' if c.dry_run else ''}", WHITE)]
        if p is not None:
            lines.append((f"QR  fwd {p['fwd']:+.2f} m   right {p['right']:+.2f} m   height {p['height']:.2f} m"
                          f"   reproj {p['reproj']:.1f} px", GREEN))
        else:
            lines.append(("target QR not confirmed", RED))
        if self.est is not None:
            lines.append((f"est fwd {self.est[0]:+.2f}  right {self.est[1]:+.2f}  error {self.err():.2f} m", WHITE))
        lines.append((f"cmd vx {self.vx:+.2f}  vy {self.vy:+.2f} m/s", WHITE))
        lines.append((f"vision {o.ms:.0f} ms  age {1000 * (time.time() - o.ts):.0f} ms   "
                      f"loop {self.loop_fps:.1f} Hz   cam {self.cam.fps:.0f} fps", WHITE))
        if self.note:
            lines.append((self.note, AMBER))
        for i, (text, col) in enumerate(lines):
            put(img, text, (15, 32 + 30 * i), col, 0.7)
        if c.record:
            if self.writer is None:
                self.writer = cv2.VideoWriter(c.record, cv2.VideoWriter_fourcc(*"mp4v"), c.loop_hz,
                                              (img.shape[1], img.shape[0]))
            self.writer.write(img)
        if c.display:
            cv2.imshow(self.NAME, fit_display(img))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt("q pressed in the window")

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
            if self.vision:
                self.vision.close()
            if self.cam:
                self.cam.release()
        finally:
            if self.writer:
                self.writer.release()
            self.csv_f.close()
            cv2.destroyAllWindows()
            self.log.info(f"per-frame log: {self.csv_path}")


def setup_logging(log_dir, name):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(log_dir, time.strftime(f"{name}_%Y%m%d_%H%M%S.log")))):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def main(cfg_cls=AlignConfig, mission_cls=Mission, description=__doc__):
    cfg = parse_config(cfg_cls, description)
    log = setup_logging(cfg.log_dir, mission_cls.NAME)
    log.info("config: " + json.dumps(asdict(cfg)))
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    from drone_control import PilotTookOver
    m = mission_cls(cfg, log)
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
