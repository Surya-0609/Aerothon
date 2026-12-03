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
import collections
import csv
import importlib.util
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
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# final qr/ is self-contained: every module, the model and the calibration are in this folder
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from banner_detector import AMBER, GREEN, GREY, RED, WHITE, put
from camera_stream import CAMERA_SOURCE, FRAME_HEIGHT, FRAME_WIDTH, CameraStream
from green_banner_align import Abort, clamp, set_gimbal_pitch, slew
from set_mode import DEFAULT_CONN

# ---- HARD LIMITS (not overridable) ----
HARD_MAX_ALT = 12.0         # m (final_aerothon: the zigzag is flown at 10 m)
HARD_MIN_ALT = 1.0          # m
HARD_MAX_SPEED = 1.5        # m/s, horizontal speed (vector). final_aerothon: only the red-zone dash goes faster
HARD_MAX_DESCENT = 0.5      # m/s, vertical descent. The ONLY climb is the altitude hold's (ALT_HOLD_MAX_CLIMB)
ALT_HOLD_KP = 1.0           # 1/s: correction speed per metre outside the hold band (see Mission.alt_hold_vz)
ALT_HOLD_MAX_VZ = 0.3       # m/s: fastest correction DOWN
ALT_HOLD_MAX_CLIMB = 0.25   # m/s: fastest correction UP - only back to the target altitude, never above HARD_MAX_ALT


def load_matcher():
    """qr_hybrid_matcher_fast.py, imported from its file (a download may have added ' (1)' to the name)."""
    for name in ("qr_hybrid_matcher_fast.py", "qr_hybrid_matcher_fast (1).py"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("qr_hybrid_matcher_fast", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"qr_hybrid_matcher_fast.py not found in {HERE}")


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
    calib: str = os.path.join(HERE, "a8mini_calib.json")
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
    alt_hold_tol_m: float = 0.3             # hovering more than this ABOVE the target altitude -> descend gently
                                            # back (takeoff overshoots; never climbs). Logs showed 5.2..6.2 m for 5 m.
    loop_hz: float = 10.0                   # control + setpoint rate
    # --- freshness ---
    max_frame_age: float = 0.3              # s; older newest camera frame -> zero velocity
    max_result_age: float = 0.6             # s; older vision result (frame arrival -> now) -> zero velocity
    camera_lost_abort_s: float = 10.0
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
    record: str = ""                        # path of the overlay video ("" = logs/<name>_<time>_overlay.mp4 if record_video)
    record_video: bool = True               # flight footage: logs/<name>_<time>_overlay.mp4 (annotated) and
                                            # logs/<name>_<time>_raw.mp4 (camera as received), from GO to the end
    display: bool = True
    wait_go: bool = True                    # after PREFLIGHT: wait for GO, re-check, then arm (--no-wait-go: at once)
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
        if not 0.1 <= self.alt_hold_tol_m <= 1.0:
            errs.append(f"alt_hold_tol_m {self.alt_hold_tol_m} outside 0.1..1 m")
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
    base_cfg = cls.from_file() if hasattr(cls, "from_file") else cls()     # drone_config.json values, if any
    for f in fields(cls):
        if f.name == "dry_run" or f.name in cls.UNUSED:
            continue
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None,
                            help=f"(default {getattr(base_cfg, f.name)})")
        else:
            ap.add_argument(flag, type=type(f.default), default=None, choices=cls.CHOICES.get(f.name),
                            help=f"(default {getattr(base_cfg, f.name)})")
    args = ap.parse_args()

    cfg = base_cfg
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


def fp16_kwargs():
    """FP16 on the GPU in the spelling the INSTALLED Ultralytics knows: quantize=16 (8.4.80 and newer) or
    half=True (older, e.g. 8.4.48). A wrong one stops predict() with "'...' is not a valid YOLO argument"."""
    try:
        from ultralytics.cfg import get_cfg
        if "quantize" in vars(get_cfg()):
            return dict(quantize=16)
    except Exception:
        pass
    return dict(half=True)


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
                self.predict_kw = dict(device=0, **fp16_kwargs())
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


class RawRecorder:
    """Background thread: writes every NEW camera frame, untouched, to an mp4 (the flight footage)."""

    def __init__(self, cam, path, fps, log):
        self.cam, self.path, self.fps, self.log = cam, path, fps, log
        self.frames = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        log.info(f"recording raw camera video to {path} at {fps:.0f} fps")

    def _run(self):
        writer, last_ts = None, 0.0
        try:
            while not self._stop.is_set():
                frame, ts = self.cam.read()
                if frame is None or ts == last_ts:
                    time.sleep(0.003)
                    continue
                last_ts = ts
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    if not writer.isOpened():
                        self.log.error(f"raw video: cannot write {self.path}")
                        return
                writer.write(frame)
                self.frames += 1
        except Exception as exc:                        # a recording problem must never stop the flight
            self.log.error(f"raw video stopped: {exc!r}")
        finally:
            if writer is not None:
                writer.release()

    def close(self):
        self._stop.set()
        self.thread.join(timeout=3.0)
        self.log.info(f"raw video saved: {self.path} ({self.frames} frames)")


class Display:
    """Background thread: draws the overlay on the newest vision frame, writes the overlay mp4 and shows the
    window. All the heavy per-tick picture work (1080p copy, drawing, mp4v encode, imshow/waitKey) lives here,
    so it can never delay the control loop. The window is created, pumped and destroyed by this thread only.
    submit() never blocks: if the thread falls behind, the snapshot is dropped (counted in .dropped)."""

    def __init__(self, cfg, name, log):
        self.cfg, self.name, self.log = cfg, name, log
        self.q = queue.Queue(maxsize=30)
        self.quit = False                               # 'q' pressed in the window: the control loop checks this
        self.dropped = 0
        self.writer = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, out, lines, dist, recording, msgs=()):
        try:
            self.q.put_nowait((out, lines, dist, recording, msgs))
        except queue.Full:
            self.dropped += 1

    def _draw(self, o, lines, dist, msgs=()):
        c = self.cfg
        img = o.frame.copy()
        K = o.K
        if K is not None:                               # principal point = where the QR centre is driven to
            cv2.drawMarker(img, (int(K[0, 2]), int(K[1, 2])), (0, 0, 0), cv2.MARKER_CROSS, 90, 5)   # black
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
            cv2.drawFrameAxes(img, K, dist, p["rvec"], p["tvec"], c.qr_size_m / 2, 3)
        for i, (text, col) in enumerate(lines):
            put(img, text, (15, 32 + 30 * i), col, 0.7)
        h = img.shape[0]                                # newest log lines at the bottom (what Mission Planner
        for i, (text, col) in enumerate(reversed(msgs)):   # would have shown): newest last, at the very bottom
            put(img, text, (15, h - 20 - 28 * i), col, 0.65)
        return img

    def _run(self):
        c, shown = self.cfg, False
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.05)
                except queue.Empty:
                    if shown and cv2.waitKey(1) & 0xFF == ord("q"):     # keep the window alive while idle
                        self.quit = True
                    continue
                if item is None:
                    return
                o, lines, dist, recording, msgs = item
                img = self._draw(o, lines, dist, msgs)
                if c.record and recording:
                    if self.writer is None:
                        self.writer = cv2.VideoWriter(c.record, cv2.VideoWriter_fourcc(*"mp4v"), c.loop_hz,
                                                      (img.shape[1], img.shape[0]))
                    self.writer.write(img)
                if c.display and self.q.empty():        # behind? show only the newest, but still write every one
                    cv2.imshow(self.name, fit_display(img))
                    shown = True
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


class Keyboard:
    """One thread reads the terminal, so the main thread can keep the drone link and the window alive
    while it waits for GO."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            self.q.put(line.strip())
        self.q.put(None)                            # terminal closed

    def ask(self, prompt, keep_alive):
        """Print prompt, return the next line typed (None = terminal closed). Lines typed earlier are dropped."""
        while not self.q.empty():
            self.q.get_nowait()
        print(prompt, flush=True)
        while True:
            try:
                return self.q.get(timeout=0.05)
            except queue.Empty:
                keep_alive()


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
               "err_m", "vx", "vy", "vz", "mode", "alt", "heading", "frame_age", "cam_fps", "batt_v", "batt_a",
               "note"]


class Mission:
    NAME = "qr_pnp_align"                           # window title, log / csv file prefix

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.drone, self.cam, self.vision = None, None, None
        self.state, self.state_t0 = PREFLIGHT, time.time()
        self.vx = self.vy = 0.0                         # last commanded (after limits)
        self.vz = 0.0                                   # last commanded vertical speed, + = down
        self.out = None                                 # newest vision result
        self.est = None                                 # smoothed (fwd, right) of the QR, m
        self.misses = cfg.lost_results                  # starts "lost"
        self.aligned_count = 0
        self.note = ""
        self.display = None                             # Display thread (started by the first show())
        self.loop_fps = 0.0
        self.cam_fps = 0.0                              # frames received per second (cam_rate)
        self._fps_n0, self._fps_t0 = 0, 0.0
        os.makedirs(cfg.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.raw, self.recording = None, False          # RawRecorder / overlay writer: both start at GO
        self.raw_path = os.path.join(cfg.log_dir, f"{self.NAME}_{stamp}_raw.mp4")
        if cfg.record_video and not cfg.record:
            cfg.record = os.path.join(cfg.log_dir, f"{self.NAME}_{stamp}_overlay.mp4")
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

    def send(self, vx, vy, vz=0.0):
        """The ONLY place a velocity setpoint is produced. Hard clamps, yaw rate 0, telemetry check.
        vz (+ = down) is only used to descend (0..HARD_MAX_DESCENT); it is 0 everywhere else, except the gentle
        altitude-hold correction (alt_hold_vz): down when above the target band, up (max ALT_HOLD_MAX_CLIMB) when
        below it - the only climb this program ever commands."""
        sp = math.hypot(vx, vy)
        if sp > HARD_MAX_SPEED:
            vx, vy = vx * HARD_MAX_SPEED / sp, vy * HARD_MAX_SPEED / sp
        vz = min(max(vz, 0.0), HARD_MAX_DESCENT)
        if vz == 0.0:
            vz = self.alt_hold_vz()
        ok, why = self.drone.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)
        if not ok:
            vx = vy = vz = 0.0
            self.note = why
        self.vx, self.vy, self.vz = vx, vy, vz
        self.drone.send_body_velocity(vx, vy, vz, 0.0)

    def zero(self, note=None):
        if note:
            self.note = note
        self.send(0.0, 0.0)

    def alt_hold_target(self):
        """Altitude (m) the current state must hold, or None = no altitude correction. Base: the takeoff altitude."""
        return self.cfg.alt if self.state in (SEARCH, ALIGN, HOLD) else None

    def alt_hold_vz(self):
        """Vertical speed (m/s, + = down) that keeps the drone inside target +- alt_hold_tol_m: gently down when
        above the band, gently up (max ALT_HOLD_MAX_CLIMB) when below it, 0 inside it. Takeoff overshoots and the
        hover sinks or floats (logs: 5.96 -> 4.0 m), and a zero climb-rate setpoint alone never corrects that.
        A climb only ever goes back to the target altitude and never above HARD_MAX_ALT."""
        target = self.alt_hold_target()
        if target is None:
            return 0.0
        alt, tol = self.drone.rel_alt, self.cfg.alt_hold_tol_m
        if alt > target + tol:
            return min(ALT_HOLD_MAX_VZ, ALT_HOLD_KP * (alt - target - tol))
        if alt < target - tol and alt < HARD_MAX_ALT:
            return -min(ALT_HOLD_MAX_CLIMB, ALT_HOLD_KP * (target - tol - alt))
        return 0.0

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
        if set_gimbal_pitch(c, log) is False and not c.dry_run:
            # every position is computed for this pitch: with the camera elsewhere they would all be wrong
            raise Abort(f"gimbal not confirmed at {c.gimbal_pitch_deg} deg - not flying. Check the gimbal and "
                        f"the HM30 link, or point it in the SIYI app and run again")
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
        self.cam_fps_pre = fps
        self.vision.cam = self.cam
        self.setup_vision(frame)

        if c.dry_run:
            from drone_control import DryRunDrone
            self.drone = DryRunDrone(c.conn)
        else:
            from drone_control import Drone
            self.drone = Drone(c.conn)
        d = self.drone
        mp = getattr(self.log, "mp_handler", None)
        if mp is not None:
            mp.attach(d)                    # from here every log line also goes to Mission Planner's Messages tab
            log.info("log lines are also sent to Mission Planner (Messages tab)")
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
                            f"(wait for GPS lock / 'EKF3 IMU0 is using GPS', or reboot the FC). Not flying.")
            log.info("waiting for LOCAL_POSITION_NED (EKF origin) ...")
        d.wait_gps()
        ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
        if not ok:
            raise Abort(f"telemetry not fresh: {why}")
        bv = getattr(d, "batt_v", None)
        log.info(f"battery before takeoff: {'unknown (no SYS_STATUS yet)' if bv is None else f'{bv:.2f} V'}")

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

    def start_recording(self):
        """From GO on (not during the wait): the raw camera video here, the overlay video in show()."""
        self.recording = True
        if self.cfg.record_video and self.raw is None:
            self.raw = RawRecorder(self.cam, self.raw_path, max(5.0, round(self.cam_fps_pre)), self.log)
        if self.cfg.record:
            self.log.info(f"recording overlay video to {self.cfg.record} at {self.cfg.loop_hz:.0f} fps")

    def gimbal_problem(self):
        """'' if the camera is known to look down (or is not watched), else why not. FinalMission overrides."""
        return ""

    def recheck(self):
        """The quick checks right before arming (the pre-flight ones may be minutes old): list of problems,
        empty = ready."""
        c, d = self.cfg, self.drone
        d.pump()
        bad = []
        if d.armed():
            bad.append("vehicle is already armed - disarm it first")
        if d.rc_failsafe:
            bad.append("radio failsafe active")
        ok, why = d.telemetry_ok(c.hb_timeout, c.pos_timeout)
        if not ok:
            bad.append(f"telemetry: {why}")
        if d.fix_type < d.cfg.gps_min_fix or d.sats < d.cfg.gps_min_sats:
            bad.append(f"GPS: fix {d.fix_type}, {d.sats} sats (need fix >= {d.cfg.gps_min_fix}, "
                       f">= {d.cfg.gps_min_sats} sats)")
        if self.cam.age() > c.max_frame_age:
            bad.append(f"camera: newest frame {self.cam.age():.2f} s old ({self.cam.error or 'stream stalled'})")
        out = self.vision.latest()
        if self.vision.error:
            bad.append(f"vision stopped: {self.vision.error}")
        elif out is None or time.time() - out.ts > c.max_result_age + 0.5:
            bad.append("vision: no fresh result")
        g = self.gimbal_problem()
        if g:
            bad.append(g)
        return bad

    def wait_go(self):
        """After PREFLIGHT: GO -> quick re-check -> True (arm and take off at once). Q / Ctrl-C / q in the window /
        terminal closed -> False. A failed re-check is printed and the prompt comes back."""
        kb, last_show = Keyboard(), [0.0]

        def keep_alive():
            self.drone.pump()                       # GCS heartbeat + telemetry stay fresh while waiting
            now = time.time()
            if now - last_show[0] >= 0.1:           # keeps the window alive (and shows the live picture)
                last_show[0] = now
                self.out = self.vision.latest() or self.out
                self.show()

        what = "ARM AND FLY (--fly)" if not self.cfg.dry_run else "start the DRY-RUN"
        try:
            while True:
                ans = kb.ask(f"\n>>> READY. Type GO to {what}, Q to quit:", keep_alive)
                if ans is None or ans.upper() == "Q":
                    return False
                if ans.upper() != "GO":
                    print(f"    '{ans}' - type GO or Q")
                    continue
                bad = self.recheck()
                if not bad:
                    self.log.info("GO: re-check OK")
                    return True
                for b in bad:
                    self.log.error(f"NOT READY: {b}")
        except KeyboardInterrupt:
            return False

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
        if c.wait_go and not self.wait_go():
            return False                                     # quit before takeoff: nothing was flown
        self.start_recording()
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
            elif self.uses_vision() and self.cam.age() > c.max_frame_age:
                link_bad_since = None
                stale_since = stale_since or now
                self.zero(f"stale frame {self.cam.age():.2f} s")
                if now - stale_since > c.camera_lost_abort_s:
                    bv = getattr(d, "batt_v", None)
                    raise Abort(f"camera stale for {now - stale_since:.1f} s "
                                f"(battery {'unknown' if bv is None else f'{bv:.2f} V'})")
            elif self.uses_results() and age > c.max_result_age:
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

    def uses_vision(self):
        """False in a state that flies without the camera: the frame / vision-result freshness gates
        are then skipped (telemetry is always checked)."""
        return True

    def uses_results(self):
        """False in a state whose commands do not depend on the newest vision result: the result-age gate is then
        skipped (the camera-frame gate still follows uses_vision)."""
        return self.uses_vision()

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
    def cam_rate(self, now):
        """Frames received per second over the last ~1 s. Drops to 0 while the stream is frozen
        (cam.fps is only updated when frames arrive, so it keeps its last value)."""
        if now - self._fps_t0 >= 1.0:
            n = self.cam.frame_count
            if self._fps_t0:
                self.cam_fps = (n - self._fps_n0) / (now - self._fps_t0)
            self._fps_n0, self._fps_t0 = n, now
        return self.cam_fps

    def log_row(self, now, age, new):
        o, d = self.out, self.drone
        p = o.pose if o is not None else None
        e = self.err()
        bv, ba = getattr(d, "batt_v", None), getattr(d, "batt_a", None)
        self.csv.writerow([
            f"{now:.3f}", f"{now - self.t_start:.3f}", f"{age:.3f}", int(new),
            "" if o is None else f"{o.ms:.0f}", self.state, int(p is not None),
            "" if p is None else f"{p['score']:.3f}", "" if p is None or p["sift"] is None else p["sift"],
            "" if p is None else f"{p['reproj']:.2f}", "" if p is None else f"{p['fwd']:+.3f}",
            "" if p is None else f"{p['right']:+.3f}", "" if p is None else f"{p['height']:.2f}",
            "" if self.est is None else f"{self.est[0]:+.3f}", "" if self.est is None else f"{self.est[1]:+.3f}",
            "" if e is None else f"{e:.3f}", f"{self.vx:.3f}", f"{self.vy:.3f}", f"{self.vz:.3f}", d.flightmode,
            f"{d.rel_alt:.2f}", "" if d.heading is None else f"{d.heading:.1f}", f"{self.cam.age():.3f}",
            f"{self.cam_rate(now):.1f}", "" if bv is None else f"{bv:.2f}", "" if ba is None else f"{ba:.1f}",
            self.note])

    def show(self):
        """Control-loop side of the picture: only builds the text lines (cheap) and hands them to the
        Display thread, which does the 1080p copy, drawing, mp4 writing and imshow."""
        c, o = self.cfg, self.out
        if self.display is not None and self.display.quit:
            raise KeyboardInterrupt("q pressed in the window")
        if (not c.display and not c.record) or o is None:
            return
        p = o.pose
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
        lines.append((f"cmd vx {self.vx:+.2f}  vy {self.vy:+.2f}  vz {self.vz:+.2f} m/s (vz + = down)", WHITE))
        bv = getattr(d, "batt_v", None)
        lines.append((f"vision {o.ms:.0f} ms  age {1000 * (time.time() - o.ts):.0f} ms   "
                      f"loop {self.loop_fps:.1f} Hz   cam {self.cam_fps:.0f} fps   "
                      f"batt {'--' if bv is None else f'{bv:.2f}'} V", WHITE))
        if self.note:
            lines.append((self.note, AMBER))
        if self.display is None:
            cv2.destroyAllWindows()                     # a window made by the main thread (register) can't be pumped by the Display thread
            self.display = Display(c, self.NAME, self.log)
        self.display.submit(o, lines, self.vision.pnp.dist, self.recording, recent_messages(self.log))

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
            if self.raw:
                self.raw.close()
            if self.vision:
                self.vision.close()
            if self.cam:
                self.cam.release()
        finally:
            if self.display:
                self.display.close()
            self.csv_f.close()
            cv2.destroyAllWindows()
            self.log.info(f"per-frame log: {self.csv_path}")


class MissionPlannerHandler(logging.Handler):
    """Every log line -> a STATUSTEXT to the flight controller -> Mission Planner's Messages tab (and HUD).
    Lines logged before the drone link exists wait and are sent once attach() is called. Sending is done by
    Drone.pump() in the thread that owns the link, so logging from any thread is safe and never blocks."""

    SEVERITY = {logging.INFO: 6, logging.WARNING: 4, logging.ERROR: 3, logging.CRITICAL: 2}   # MAV_SEVERITY
    PREFIX = "QR: "
    MAX_PENDING = 30

    def __init__(self):
        super().__init__(logging.INFO)
        self.drone, self.pending = None, []

    def attach(self, drone):
        self.drone = drone
        for item in self.pending:
            drone.send_text(*item)
        self.pending.clear()

    def emit(self, record):
        try:
            text = record.getMessage().strip()
            if not text or text.startswith("config:"):          # the config dump is far too long for a radio link
                return
            if "\n" in text:                                    # a traceback: keep its first and its last line
                lines = [ln for ln in text.splitlines() if ln.strip()]
                text = f"{lines[0].strip()}: {lines[-1].strip()}"
            item = (self.SEVERITY.get(record.levelno, 6), self.PREFIX + text)
            if self.drone is not None:
                self.drone.send_text(*item)
            elif len(self.pending) < self.MAX_PENDING:
                self.pending.append(item)
        except Exception:
            pass                                                # a status line must never break the mission


class RecentLines(logging.Handler):
    """Keeps the last few log lines for the video window (Mission Planner does not show companion messages)."""

    COLOURS = {logging.WARNING: AMBER, logging.ERROR: RED, logging.CRITICAL: RED}
    N, MAX_CHARS = 6, 100

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = collections.deque(maxlen=self.N)

    def emit(self, record):
        try:
            text = record.getMessage().strip()
            if not text or text.startswith("config:"):
                return
            if "\n" in text:                                    # a traceback: keep its first and its last line
                rows = [r for r in text.splitlines() if r.strip()]
                text = f"{rows[0].strip()}: {rows[-1].strip()}"
            stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
            self.lines.append((f"{stamp} {text}"[:self.MAX_CHARS], self.COLOURS.get(record.levelno, WHITE)))
        except Exception:
            pass                                                # a display line must never break the mission

    def snapshot(self):
        self.acquire()                                          # emit() runs under the same lock
        try:
            return list(self.lines)
        finally:
            self.release()


def recent_messages(log):
    h = getattr(log, "recent", None)
    return h.snapshot() if h is not None else []


def setup_logging(log_dir, name):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(log_dir, time.strftime(f"{name}_%Y%m%d_%H%M%S.log")))):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.recent = RecentLines()                                  # the last log lines, shown in the video window
    log.addHandler(log.recent)
    log.mp_handler = MissionPlannerHandler()                    # attached to the drone in Mission.preflight()
    log.addHandler(log.mp_handler)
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
        if m.run() is False:
            log.info("quit before takeoff - nothing was flown")
        else:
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
