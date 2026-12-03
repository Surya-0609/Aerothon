"""
banner_detector.py  --  SAE AeroTHON 2026, Team VaanYukthi
Green AeroTHON banner detection with classical OpenCV only (no ML). No drone code in here.

Two plain green (#00B140) foam boards, no text on them:
  ARCH   board  11.5 x 1.5 ft (3.51 x 0.46 m) on the entry corridor arch  -> width/height ~7.7
  GROUND board  11.5 x 1   ft (3.51 x 0.30 m) flat on the ground          -> width/height 11.5, and much
                thinner in the image because it is seen at a low angle (16-60 from 3 m altitude)
Every candidate is sorted by its width/height: min_aspect..max_aspect = ARCH, above that = GROUND.

Pipeline:  resize -> blur -> HSV -> green inRange -> open/close -> external contours -> shape gates
           -> score every survivor -> best ARCH candidate -> BannerResult (best GROUND -> result.ground)
Temporal:  BannerTracker = N consecutive hits to confirm, EMA on offset/width, M misses = lost.

Grass/trees are also green. They are rejected by:
  * tighter S/V limits (printed banner green is more saturated than grass)  -> tune with hsv_tuner.py
  * shape: min/max area, wide aspect ratio, near-horizontal, rectangularity, solidity, ~4 corners
  * big blobs touching the bottom edge are treated as ground

Offline test (video, image, folder of images, camera index or RTSP):
    python banner_detector.py --source flight.mp4
    python banner_detector.py --source frames/ --config banner_config.json
    python banner_detector.py --source flight.mp4 --no-display --save-video out.mp4 --csv det.csv
Keys: space = pause, n = next frame while paused / next image, q = quit
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "..", "config", "green_banner_detector.json")   # the tuned green config
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# =====================================================================
# CONFIG  (saved / loaded as JSON; hsv_tuner.py writes the same file)
# =====================================================================
@dataclass
class DetectorConfig:
    # HSV thresholds, OpenCV ranges: H 0-179, S 0-255, V 0-255.   TUNE ON REAL FOOTAGE.
    h_lo: int = 40
    h_hi: int = 85
    s_lo: int = 100             # high saturation floor = main grass rejection
    s_hi: int = 255
    v_lo: int = 60
    v_hi: int = 255
    # pre-processing
    proc_width: int = 640       # detect on a frame resized to this width (0 = full size). Lower = faster.
    blur: int = 5               # Gaussian kernel size (odd), 0/1 = off
    open_k: int = 5             # morphological open kernel (removes speckle), 0 = off
    close_k: int = 11           # morphological close kernel (fills text/logo holes), 0 = off
    # shape gates
    min_area_frac: float = 0.003    # contour area / frame area
    max_area_frac: float = 0.90
    min_aspect: float = 3.0         # ARCH board: long side / short side of the min-area rectangle.
    max_aspect: float = 10.0        #   The board is 7.7; 3 still allows a view 67 deg from the side.
    max_tilt_deg: float = 30.0      # long side must be within this of horizontal
    min_rectangularity: float = 0.65  # contour area / min-area-rectangle area
    min_solidity: float = 0.80      # contour area / convex hull area
    approx_eps_frac: float = 0.02   # approxPolyDP epsilon as a fraction of the perimeter
    max_corners: int = 8            # more polygon corners than this = not a rectangle
    ground_area_frac: float = 0.10  # blob touching the bottom edge AND bigger than this = ground
    split_s_boost: int = 50         # a "ground"/"too big" blob is re-checked with S min raised by this,
                                    # to separate the banner when it touches the grass (0 = off)
    edge_margin_px: int = 3         # "touching the edge" margin (in processed pixels)
    size_ref_frac: float = 0.02     # area fraction at which the size score reaches 1
    min_confidence: float = 0.50    # best candidate must score at least this
    # GROUND board: thinner than max_aspect, up to ground_max_aspect, is the board lying on the ground
    ground_enabled: bool = True
    ground_max_aspect: float = 60.0
    ground_min_area_frac: float = 0.001
    # WHITE BORDER (final mission: every AeroTHON board has a 1-inch white border). A candidate must have white
    # (low S, high V) pixels in a thin ring just outside its coloured area. Only checked when the border is wide
    # enough to be seen: border_frac x long side >= border_check_min_px (processed pixels); further away the shape
    # and colour checks decide alone. Rejects grass / shirts / tarps of the same colour.
    border_check: bool = False
    border_frac: float = 0.00725            # border width / long side of the coloured part (1 in / 136 in)
    border_check_min_px: float = 1.5
    min_border_white: float = 0.30          # fraction of the ring that must be white
    white_s_max: int = 70                   # "white": saturation at most this ...
    white_v_min: int = 140                  # ... and brightness at least this

    @classmethod
    def load(cls, path):
        cfg = cls()
        if not path or not os.path.exists(path):
            print(f"[DETECTOR] config {path!r} not found - using built-in defaults (tune with hsv_tuner.py)")
            return cfg
        with open(path) as f:
            data = json.load(f)
        names = {f.name: f.type for f in fields(cls)}
        for k, v in data.items():
            if k in names:
                setattr(cfg, k, type(getattr(cfg, k))(v))
            else:
                print(f"[DETECTOR] ignoring unknown config key {k!r}")
        return cfg

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


# =====================================================================
# RESULT
# =====================================================================
@dataclass
class BannerResult:
    detected: bool = False
    bbox: tuple = None              # (x, y, w, h) in full-frame pixels
    center: tuple = None            # banner centroid (px)
    frame_center: tuple = None      # (px)
    offset_px: float = 0.0          # + = banner is RIGHT of the image centre
    offset_norm: float = 0.0        # -1 .. 1
    width_frac: float = 0.0         # bbox width / frame width
    area_frac: float = 0.0
    confidence: float = 0.0         # 0 .. 1 from the shape checks
    aspect: float = 0.0
    rectangularity: float = 0.0
    solidity: float = 0.0
    corners: int = 0
    touches: dict = field(default_factory=dict)   # top / bottom / left / right
    quad: np.ndarray = None         # min-area rectangle corners (px)
    contour: np.ndarray = None      # (px)
    rejects: list = field(default_factory=list)   # [(contour_px, reason)] for the overlay
    mask: np.ndarray = None         # processed-size mask, for the overlay
    proc_ms: float = 0.0
    border_white: float = None      # white fraction of the ring around the board (None = border not checked)
    ground: "BannerResult" = None   # the GROUND board (same fields), None if not seen. The fields above = ARCH.


# =====================================================================
# DETECTOR
# =====================================================================
class BannerDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or DetectorConfig()

    def detect(self, frame):
        t0 = time.perf_counter()
        cfg = self.cfg
        H0, W0 = frame.shape[:2]
        res = BannerResult(frame_center=(W0 / 2.0, H0 / 2.0))

        scale = 1.0
        img = frame
        if cfg.proc_width and W0 > cfg.proc_width:
            scale = cfg.proc_width / W0
            img = cv2.resize(frame, (cfg.proc_width, int(round(H0 * scale))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        raw_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if cfg.border_check else None   # unblurred: thin border
        if cfg.blur >= 3:
            k = cfg.blur | 1
            img = cv2.GaussianBlur(img, (k, k), 0)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = self._mask(hsv, cfg.s_lo)
        res.mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = float(w * h)
        m = cfg.edge_margin_px
        min_af = min(cfg.min_area_frac, cfg.ground_min_area_frac) if cfg.ground_enabled else cfg.min_area_frac
        best = {"arch": None, "ground": None}
        strict = None
        queue = [(c, False) for c in contours]
        while queue:
            c, is_split = queue.pop(0)
            area = cv2.contourArea(c)
            af = area / frame_area
            if af < min_af:
                continue                                    # too small: not even drawn
            c_full = (c / scale).astype(np.int32)

            def reject(reason):
                res.rejects.append((c_full, reason))

            x, y, bw, bh = cv2.boundingRect(c)
            touches = {"top": y <= m, "bottom": y + bh >= h - m,
                       "left": x <= m, "right": x + bw >= w - m}
            too_big = af > cfg.max_area_frac
            grass = touches["bottom"] and af > cfg.ground_area_frac
            if too_big or grass:
                reject("too big" if too_big else "grass")
                if cfg.split_s_boost > 0 and not is_split:
                    # banner merged with grass? keep only the MORE saturated pixels inside this blob
                    if strict is None:
                        strict = self._mask(hsv, min(255, cfg.s_lo + cfg.split_s_boost))
                    roi = np.zeros_like(mask)
                    cv2.drawContours(roi, [c], -1, 255, -1)
                    sub, _ = cv2.findContours(cv2.bitwise_and(strict, roi), cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_SIMPLE)
                    queue.extend((s, True) for s in sub)
                continue

            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            e1, e2 = box[1] - box[0], box[2] - box[1]
            long_e, short_len = (e1, np.linalg.norm(e2)) if np.linalg.norm(e1) >= np.linalg.norm(e2) \
                else (e2, np.linalg.norm(e1))
            long_len = float(np.linalg.norm(long_e))
            aspect = long_len / max(float(short_len), 1.0)
            tilt = math.degrees(math.atan2(abs(long_e[1]), abs(long_e[0]) + 1e-9))
            if tilt > cfg.max_tilt_deg:
                reject(f"tilt {tilt:.0f}"); continue
            if cfg.min_aspect <= aspect <= cfg.max_aspect:
                kind = "arch"
            elif cfg.ground_enabled and cfg.max_aspect < aspect <= cfg.ground_max_aspect:
                kind = "ground"
            else:
                reject(f"aspect {aspect:.1f}"); continue
            if af < (cfg.min_area_frac if kind == "arch" else cfg.ground_min_area_frac):
                continue                                    # too small for this board: not drawn

            rect_area = max(long_len * float(short_len), 1.0)
            rectangularity = area / rect_area
            if rectangularity < cfg.min_rectangularity:
                reject(f"rect {rectangularity:.2f}"); continue
            hull_area = max(cv2.contourArea(cv2.convexHull(c)), 1.0)
            solidity = area / hull_area
            if solidity < cfg.min_solidity:
                reject(f"solid {solidity:.2f}"); continue
            approx = cv2.approxPolyDP(c, cfg.approx_eps_frac * cv2.arcLength(c, True), True)
            n_corners = len(approx)
            if n_corners > cfg.max_corners:
                reject(f"corners {n_corners}"); continue
            border_white = None
            if cfg.border_check and long_len * cfg.border_frac >= cfg.border_check_min_px:
                border_white = self._border_white(c, raw_hsv, long_len * cfg.border_frac, (x, y, bw, bh))
                if border_white < cfg.min_border_white:
                    reject(f"border {border_white:.2f}"); continue

            # ---- score (each term 0..1) ----
            s_rect = np.clip((rectangularity - cfg.min_rectangularity) / (1.0 - cfg.min_rectangularity), 0, 1)
            s_sol = np.clip((solidity - cfg.min_solidity) / (1.0 - cfg.min_solidity), 0, 1)
            s_corn = {4: 1.0, 5: 0.7, 6: 0.5}.get(n_corners, 0.3)
            s_tilt = 1.0 - tilt / max(cfg.max_tilt_deg, 1e-6)
            s_size = min(1.0, af / max(cfg.size_ref_frac, 1e-6))
            conf = float(0.30 * s_rect + 0.20 * s_sol + 0.20 * s_corn + 0.15 * s_tilt + 0.15 * s_size)
            if conf < cfg.min_confidence:
                reject(f"conf {conf:.2f}"); continue

            b = best[kind]
            if b is None or conf > b["conf"]:
                if b is not None:
                    res.rejects.append((b["c_full"], f"2nd {b['conf']:.2f}"))
                mo = cv2.moments(c)
                cx, cy = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]) if mo["m00"] else (x + bw / 2, y + bh / 2)
                best[kind] = dict(conf=conf, c_full=c_full, bbox=(x, y, bw, bh), center=(cx, cy), box=box,
                                  af=af, aspect=aspect, rect=rectangularity, sol=solidity, n=n_corners,
                                  touches=touches, border_white=border_white)
            else:
                reject(f"2nd {conf:.2f}")

        self._fill(res, best["arch"], scale, W0, w)
        if best["ground"] is not None:
            res.ground = self._fill(BannerResult(frame_center=res.frame_center), best["ground"], scale, W0, w)
        res.proc_ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def _fill(res, best, scale, W0, w):
        """Copy the winning candidate (processed pixels) into res (full-frame pixels)."""
        if best is None:
            return res
        x, y, bw, bh = best["bbox"]
        cx, cy = best["center"][0] / scale, best["center"][1] / scale
        res.detected = True
        res.bbox = (int(x / scale), int(y / scale), int(bw / scale), int(bh / scale))
        res.center = (cx, cy)
        res.offset_px = cx - W0 / 2.0
        res.offset_norm = float(np.clip(res.offset_px / (W0 / 2.0), -1.0, 1.0))
        res.width_frac = bw / float(w)
        res.area_frac = best["af"]
        res.confidence = best["conf"]
        res.aspect, res.rectangularity, res.solidity = best["aspect"], best["rect"], best["sol"]
        res.corners, res.touches = best["n"], best["touches"]
        res.border_white = best.get("border_white")
        res.quad = best["box"] / scale
        res.contour = best["c_full"]
        return res

    def _border_white(self, c, hsv, border_px, bbox):
        """White fraction of a ring about 1.5 border widths wide just outside contour c (processed pixels)."""
        cfg = self.cfg
        r = max(2, int(round(1.5 * border_px)))
        x, y, bw, bh = bbox
        H, W = hsv.shape[:2]
        x0, y0, x1, y1 = max(0, x - r - 1), max(0, y - r - 1), min(W, x + bw + r + 1), min(H, y + bh + r + 1)
        fill = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(fill, [c - np.array([x0, y0], np.int32)], -1, 255, -1)
        ring = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))) > 0
        ring &= fill == 0
        n = int(ring.sum())
        if n == 0:
            return 0.0
        sub = hsv[y0:y1, x0:x1]
        white = (sub[..., 1] <= cfg.white_s_max) & (sub[..., 2] >= cfg.white_v_min)
        return float((white & ring).sum()) / n

    def _mask(self, hsv, s_lo):
        cfg = self.cfg
        mask = cv2.inRange(hsv, (cfg.h_lo, s_lo, cfg.v_lo), (cfg.h_hi, cfg.s_hi, cfg.v_hi))
        if cfg.open_k >= 2:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.open_k, cfg.open_k)))
        if cfg.close_k >= 2:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.close_k, cfg.close_k)))
        return mask


# =====================================================================
# TEMPORAL FILTER
# =====================================================================
class BannerTracker:
    """confirmed: after `confirm_frames` consecutive detections; stays confirmed while coasting
    through fewer than `lost_frames` misses.  lost: `lost_frames` consecutive misses (or never seen).
    offset / width_frac: EMA of the detections (held while coasting, cleared when lost)."""

    def __init__(self, confirm_frames=3, lost_frames=5, ema_alpha=0.4):
        self.confirm_frames, self.lost_frames, self.alpha = confirm_frames, lost_frames, ema_alpha
        self.reset()

    def reset(self):
        self.hits = 0
        self.misses = self.lost_frames      # start as "lost"
        self.confirmed = False
        self.fresh = False                  # detected on the latest update
        self.offset = None
        self.width_frac = None
        self.last = None                    # last BannerResult that WAS a detection

    @property
    def lost(self):
        return self.misses >= self.lost_frames

    def update(self, res):
        self.fresh = bool(res.detected)
        if res.detected:
            self.hits += 1
            self.misses = 0
            self.last = res
            a = self.alpha
            self.offset = res.offset_norm if self.offset is None else a * res.offset_norm + (1 - a) * self.offset
            self.width_frac = res.width_frac if self.width_frac is None else \
                a * res.width_frac + (1 - a) * self.width_frac
            if self.hits >= self.confirm_frames:
                self.confirmed = True
        else:
            self.hits = 0
            self.misses += 1
            if self.lost:
                self.confirmed = False
                self.offset = self.width_frac = None
        return self


# =====================================================================
# DEBUG OVERLAY
# =====================================================================
def put(img, text, org, col, scale=0.6, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


GREEN, AMBER, RED, GREY, WHITE = (0, 255, 0), (0, 200, 255), (0, 0, 255), (170, 170, 170), (255, 255, 255)
MAGENTA = (255, 0, 255)


def tracker_status(tracker):
    if tracker.confirmed:
        return "CONFIRMED", GREEN
    return ("LOST", RED) if tracker.lost else (f"checking {tracker.hits}", AMBER)


def draw_overlay(frame, res, tracker=None, fps=None, lines=(), show_mask=True, show_rejects=True,
                 ground_tracker=None):
    """Return a copy of the frame with mask inset, candidates, bbox, centre lines and numbers.
    ARCH board in green/amber, GROUND board in magenta."""
    out = frame.copy()
    H, W = out.shape[:2]
    if show_rejects:
        for c, reason in res.rejects[:12]:
            cv2.drawContours(out, [c], -1, RED, 1)
            x, y = c[:, 0, :].min(axis=0)
            put(out, reason, (int(x), max(15, int(y) - 4)), RED, 0.45, 1)
    cv2.line(out, (W // 2, 0), (W // 2, H), WHITE, 1)                 # image centre line
    confirmed = tracker is not None and tracker.confirmed
    if res.detected:
        col = GREEN if confirmed or tracker is None else AMBER
        cv2.drawContours(out, [res.contour], -1, col, 1)
        cv2.polylines(out, [res.quad.astype(np.int32)], True, col, 2)
        x, y, bw, bh = res.bbox
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 1)
        cx, cy = int(res.center[0]), int(res.center[1])
        cv2.line(out, (cx, 0), (cx, H), col, 2)                        # banner centre line
        cv2.arrowedLine(out, (W // 2, cy), (cx, cy), col, 2, tipLength=0.05)
        put(out, f"ARCH conf {res.confidence:.2f}  ar {res.aspect:.1f}  rect {res.rectangularity:.2f}  "
                 f"sol {res.solidity:.2f}  n {res.corners}", (x, max(20, y - 10)), col, 0.5, 1)
    g = res.ground
    if g is not None:
        cv2.drawContours(out, [g.contour], -1, MAGENTA, 1)
        cv2.polylines(out, [g.quad.astype(np.int32)], True, MAGENTA, 2)
        cv2.circle(out, (int(g.center[0]), int(g.center[1])), 5, MAGENTA, -1)
        put(out, f"GROUND conf {g.confidence:.2f}  ar {g.aspect:.1f}", (g.bbox[0], g.bbox[1] + g.bbox[3] + 18),
            MAGENTA, 0.5, 1)

    y0 = 28
    if tracker is not None:
        st, scol = tracker_status(tracker)
        put(out, f"arch board {st}", (10, y0), scol, 0.7, 2)
        y0 += 26
        if tracker.offset is not None:
            put(out, f"offset {tracker.offset:+.3f} (raw {res.offset_norm:+.3f})  "
                     f"width {tracker.width_frac:.2f}", (10, y0), WHITE, 0.6, 1)
            y0 += 22
    elif res.detected:
        put(out, f"offset {res.offset_norm:+.3f} ({res.offset_px:+.0f}px)  width {res.width_frac:.2f}",
            (10, y0), WHITE, 0.6, 1)
        y0 += 22
    if ground_tracker is not None:
        st, _ = tracker_status(ground_tracker)
        put(out, f"ground board {st}", (10, y0), MAGENTA if ground_tracker.confirmed else GREY, 0.7, 2)
        y0 += 26
        if ground_tracker.offset is not None:
            put(out, f"offset {ground_tracker.offset:+.3f}", (10, y0), WHITE, 0.6, 1)
            y0 += 22
    for ln in lines:
        put(out, ln, (10, y0), WHITE, 0.6, 1)
        y0 += 22
    put(out, f"{'' if fps is None else f'{fps:4.1f} fps  '}det {res.proc_ms:.1f} ms", (10, H - 12), GREEN, 0.5, 1)

    if show_mask and res.mask is not None:
        iw = W // 4
        ih = int(res.mask.shape[0] * iw / res.mask.shape[1])
        inset = cv2.cvtColor(cv2.resize(res.mask, (iw, ih), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        out[0:ih, W - iw:W] = inset
        cv2.rectangle(out, (W - iw, 0), (W - 1, ih), WHITE, 1)
    return out


# =====================================================================
# STANDALONE TEST
# =====================================================================
def iter_source(src, loop=False):
    """Yield (frame, name). Video/image/folder are read frame by frame (no dropping), live via CameraStream."""
    s = str(src)
    if os.path.isdir(s):
        files = sorted(f for f in os.listdir(s) if f.lower().endswith(IMAGE_EXTS))
        for f in files:
            img = cv2.imread(os.path.join(s, f))
            if img is not None:
                yield img, f
        return
    if os.path.isfile(s) and s.lower().endswith(IMAGE_EXTS):
        yield cv2.imread(s), os.path.basename(s)
        return
    if os.path.isfile(s):
        cap = cv2.VideoCapture(s)
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            i += 1
            yield f, f"frame {i}"
        cap.release()
        return
    from camera_stream import CameraStream            # live camera / RTSP
    cam = CameraStream(s)
    if not cam.wait_first_frame(30):
        sys.exit(f"no frame from {s!r} ({cam.error})")
    last = 0.0
    try:
        while True:
            f, ts = cam.read()
            if ts == last:
                time.sleep(0.003)
                continue
            last = ts
            yield f, f"live {cam.fps:.0f} fps"
    finally:
        cam.release()


def main():
    ap = argparse.ArgumentParser(description="Run the green banner detector on recorded footage or live.")
    ap.add_argument("--source", required=True, help="video file, image, image folder, camera index or RTSP URL")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="JSON from hsv_tuner.py")
    ap.add_argument("--confirm", type=int, default=3, help="consecutive detections to confirm")
    ap.add_argument("--lost", type=int, default=5, help="consecutive misses to call it lost")
    ap.add_argument("--ema", type=float, default=0.4, help="EMA alpha for offset/width")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save-video", default=None, help="write the overlay video here")
    ap.add_argument("--csv", default=None, help="write per-frame results here")
    ap.add_argument("--loop", action="store_true", help="loop a video file")
    args = ap.parse_args()

    det = BannerDetector(DetectorConfig.load(args.config))
    trk = BannerTracker(args.confirm, args.lost, args.ema)
    gtrk = BannerTracker(args.confirm, args.lost, args.ema)
    is_stills = os.path.isdir(args.source) or str(args.source).lower().endswith(IMAGE_EXTS)
    writer, csv_f, csv_w = None, None, None
    if args.csv:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["name", "detected", "confirmed", "confidence", "offset_norm", "offset_ema",
                        "width_frac", "aspect", "rectangularity", "solidity", "corners", "proc_ms",
                        "ground_detected", "ground_confirmed", "ground_confidence", "ground_offset_norm",
                        "ground_aspect"])
    n = n_det = n_gnd = 0
    fps, t_prev = 0.0, time.perf_counter()
    paused = False
    if not args.no_display:
        # resizable window: a 1080p frame does not fit the screen with Windows display scaling (125 %+)
        cv2.namedWindow("banner_detector", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("banner_detector", 1280, 720)
    try:
        for frame, name in iter_source(args.source, args.loop):
            res = det.detect(frame)
            g = res.ground or BannerResult()
            if not is_stills:
                trk.update(res)
                gtrk.update(g)
            n += 1
            n_det += res.detected
            n_gnd += g.detected
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            if csv_w:
                csv_w.writerow([name, int(res.detected), int(trk.confirmed), f"{res.confidence:.3f}",
                                f"{res.offset_norm:.4f}", "" if trk.offset is None else f"{trk.offset:.4f}",
                                f"{res.width_frac:.4f}", f"{res.aspect:.2f}", f"{res.rectangularity:.3f}",
                                f"{res.solidity:.3f}", res.corners, f"{res.proc_ms:.1f}",
                                int(g.detected), int(gtrk.confirmed), f"{g.confidence:.3f}",
                                f"{g.offset_norm:.4f}", f"{g.aspect:.2f}"])
            if args.no_display and not args.save_video:
                print(f"{name}: ARCH det={int(res.detected)} conf={res.confidence:.2f} "
                      f"off={res.offset_norm:+.3f} width={res.width_frac:.2f} ar={res.aspect:.1f} | "
                      f"GROUND det={int(g.detected)} conf={g.confidence:.2f} off={g.offset_norm:+.3f} "
                      f"ar={g.aspect:.1f}")
            if args.no_display and not args.save_video:
                continue
            out = draw_overlay(frame, res, None if is_stills else trk, fps, [name],
                               ground_tracker=None if is_stills else gtrk)
            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if args.no_display:
                continue
            cv2.imshow("banner_detector", out)
            k = cv2.waitKey(0 if is_stills or paused else 1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" "):
                paused = not paused
            while paused:
                k = cv2.waitKey(30) & 0xFF
                if k == ord(" "):
                    paused = False
                elif k in (ord("n"), ord("q")):
                    break
            if k == ord("q"):
                break
    finally:
        if writer:
            writer.release()
        if csv_f:
            csv_f.close()
        cv2.destroyAllWindows()
    print(f"[DONE] {n} frames, arch board detected in {n_det} ({100.0 * n_det / max(n, 1):.0f} %), "
          f"ground board in {n_gnd} ({100.0 * n_gnd / max(n, 1):.0f} %)")


if __name__ == "__main__":
    main()
