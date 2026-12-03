"""
qr_vision.py  --  SAE AeroTHON 2026, Team VaanYukthi
QR vision for the final mission: YOLO -> hybrid matcher -> solvePnP, in one background thread.
(QRPose / cam_to_body / Vision from qr_pnp_align.py and FinalVision from final_qr_mission.py.)

The camera looks straight down (gimbal -90 deg) whenever this runs. The mission sets the mode:
  off       nothing is processed (banner phases: the CPU is left to the banner detector)
  idle      YOLO boxes only (display)
  register  Registrar on the QR nearest the image centre -> self.ref (8 sharp views) + its body position
  scan      YOLO boxes -> ground position of every QR (ray through the box centre, flat ground at the
            current altitude) -> out.qrs. Used while following the zigzag to notice a QR.
  match     hybrid Verifier against self.ref -> solvePnP pose of the confirmed QR (out.pose)
In scan and match, boxes for which exclude(fwd, right) is True (the registered QR, QRs already checked and
found wrong) are dropped BEFORE anything else: two identical QRs in one frame are never confirmed.
"""
import importlib.util
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from util import Abort

HERE = os.path.dirname(os.path.abspath(__file__))


def load_matcher():
    """qr_hybrid_matcher_fast.py, imported from its file next to this one."""
    path = os.path.join(HERE, "qr_hybrid_matcher_fast.py")
    spec = importlib.util.spec_from_file_location("qr_hybrid_matcher_fast", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HM = load_matcher()


# =====================================================================
# POSE  (solvePnP)
# =====================================================================
class QRPose:
    """solvePnP on the 4 QR corners, with the A8 mini calibration scaled to the stream size."""

    def __init__(self, calib_path, qr_size_m):
        with open(calib_path) as f:
            cal = json.load(f)
        self.K0 = np.array(cal["camera_matrix"], np.float64)
        self.dist = np.array(cal["dist_coeffs"], np.float64).reshape(-1, 1)
        self.size0 = (int(cal["image_width"]), int(cal["image_height"]))
        s = qr_size_m / 2.0
        # SOLVEPNP_IPPE_SQUARE order: top-left, top-right, bottom-right, bottom-left (= HM.order_corners)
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
        """quad (4x2 px) -> dict(rvec, tvec, t, reproj) or None. t = QR centre, camera frame (m)."""
        K = self.K(w, h)
        img = HM.order_corners(quad).astype(np.float64).reshape(4, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(self.obj, img, K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tvec[2, 0] <= 0:
            return None
        proj, _ = cv2.projectPoints(self.obj, rvec, tvec, K, self.dist)
        err = float(np.linalg.norm(proj.reshape(4, 2) - img.reshape(4, 2), axis=1).mean())
        return {"rvec": rvec, "tvec": tvec, "t": tvec.ravel(), "reproj": err}

    def ground(self, u, v, w, h, alt, pitch_deg, rotated_180=False):
        """Pixel -> (forward, right) metres on flat ground `alt` below the camera, or None (above horizon)."""
        K = self.K(w, h)
        xn, yn = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, self.dist)[0, 0]
        fwd, right, down = cam_to_body((xn, yn, 1.0), pitch_deg, rotated_180)
        if down <= 0.05:
            return None
        s = alt / down
        return fwd * s, right * s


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
    pose: dict = None           # match: confirmed target pose (None = not confirmed / rejected)
    K: np.ndarray = None
    ms: float = 0.0
    note: str = ""
    mode: str = ""
    qrs: list = field(default_factory=list)     # scan: [dict(fwd, right, conf, box)]


class QRVision:
    """Newest camera frame -> YOLO -> (register | ground positions | target check + solvePnP), own thread.
    The control loop only reads the newest result, so slow vision never delays the setpoint stream."""

    MAX_ERRORS = 10             # consecutive processing errors before the thread gives up

    def __init__(self, cfg, log, alt_fn):
        from ultralytics import YOLO
        self.cfg, self.log, self.alt_fn = cfg, log, alt_fn
        self.cam = None                             # set once the stream is open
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
        self.mode = "off"
        self.reg = self.ref = self.ref_pose = self.ref_frame = None
        self.ver = None
        self.exclude = None                         # exclude(fwd, right) -> True: drop this box
        self.excluded = 0
        self.lock = threading.Lock()
        self.out, self.seq, self.error = None, 0, None
        self._stop = threading.Event()
        self.thread = None

    # ------------------------------------------------------------ control
    def set_mode(self, mode):
        if mode == "register":
            self.reg, self.ref, self.ref_pose = HM.Registrar(), None, None
        elif mode == "match":
            if self.ref is None:
                raise Abort("match mode without a registered reference QR")
            self.ver = HM.Verifier(self.ref)        # fresh vote history: only frames from now on count
        if mode != self.mode:
            self.log.info(f"QR vision: {self.mode} -> {mode}")
        self.mode = mode                            # set last: the vision thread reads it per frame

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def latest(self):
        with self.lock:
            return self.out

    def close(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=2.0)

    # ------------------------------------------------------------ detection
    def yolo(self, frame):
        r = self.model.predict(frame, imgsz=self.cfg.imgsz, conf=self.cfg.conf, verbose=False, **self.predict_kw)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def ground_of(self, box, w, h):
        c = self.cfg
        g = self.pnp.ground((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, w, h, self.alt_fn(),
                            c.gimbal_pitch_deg, c.image_rotated_180)
        if g is None:
            return None
        return g[0] + c.cam_offset_fwd_m, g[1] + c.cam_offset_right_m

    def detect(self, frame, mode):
        """YOLO boxes (+ their ground positions); in scan / match the excluded QRs are dropped."""
        boxes, confs = self.yolo(frame)
        h, w = frame.shape[:2]
        grounds = [self.ground_of(b, w, h) for b in boxes]
        self.excluded = 0
        if mode in ("scan", "match") and self.exclude is not None and len(boxes):
            keep = np.array([g is None or not self.exclude(*g) for g in grounds], bool)
            self.excluded = int((~keep).sum())
            boxes, confs = boxes[keep], confs[keep]
            grounds = [g for g, k in zip(grounds, keep) if k]
        return boxes, confs, grounds

    # ------------------------------------------------------------ thread
    def _run(self):
        last_ts, errors, was_off = 0.0, 0, True
        while not self._stop.is_set():
            mode = self.mode
            frame, ts = self.cam.read() if self.cam is not None else (None, 0.0)
            if mode == "off":
                was_off = True
            if mode == "off" or frame is None or ts == last_ts:
                time.sleep(0.005)
                continue
            last_ts = ts
            t0 = time.perf_counter()
            try:
                out = self._process(frame, ts, mode)
                errors = 0
            except Exception as exc:                    # one bad frame must not kill the mission...
                errors += 1
                self.log.warning(f"vision error ({errors}/{self.MAX_ERRORS}): {exc!r}")
                if errors >= self.MAX_ERRORS:           # ...but a permanent problem must stop it
                    self.error = repr(exc)
                    return
                out = VisionOut(0, ts, frame, np.zeros((0, 4)), {"cands": []}, note=f"error {exc!r}")
            out.ms = 1000.0 * (time.perf_counter() - t0)
            out.mode = mode
            if was_off:                                 # the model stays loaded while off: this shows the restart cost
                self.log.info(f"QR vision back on ({mode}): first result in {out.ms:.0f} ms")
                was_off = False
            with self.lock:
                self.seq += 1
                out.seq = self.seq
                self.out = out

    def _process(self, frame, ts, mode):
        c = self.cfg
        boxes, confs, grounds = self.detect(frame, mode)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        out = VisionOut(0, ts, frame, boxes, {"cands": []}, K=self.pnp.K(w, h))
        if mode == "scan":
            out.qrs = [dict(fwd=g[0], right=g[1], conf=float(cf), box=b)
                       for b, cf, g in zip(boxes, confs, grounds) if g is not None]
            return out
        if mode == "register":
            if self.ref is not None:
                return out
            if not len(boxes):
                out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: no QR in view"
                return out
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2.0
            i = int(np.argmin(np.hypot(centres[:, 0] - w / 2, centres[:, 1] - h / 2)))
            ref, msg = self.reg.add(gray, boxes[i])
            out.note = f"register {self.reg.progress()}/{HM.REG_SHOTS}: {msg}"
            if ref is not None:
                self.ref_pose = grounds[i]
                self.ref_frame = frame.copy()
                self.ref = ref                          # last: the mission polls this
            return out
        if mode != "match":
            return out
        if len(boxes) > HM.MATCH_MAX_BOXES:
            boxes = boxes[np.argsort(-confs)[:HM.MATCH_MAX_BOXES]]
            out.boxes = boxes
        res = self.ver.update(gray, boxes)
        out.res = res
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
