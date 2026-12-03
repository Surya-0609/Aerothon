"""
qr_hybrid_matcher_fast.py  --  SAE AeroTHON 2026, Team VaanYukthi
ONE standalone file (LOW-LATENCY version: matching runs in a background worker).
Needs: pip install av opencv-contrib-python ultralytics; best(1).pt (and optionally gimbal_control.py) in this folder.
Change CAMERA_INDEX below (or pass --camera) and run:

    python qr_hybrid_matcher_fast.py
    python qr_hybrid_matcher_fast.py --camera 1
    python qr_hybrid_matcher_fast.py --camera rtsp://192.168.144.25:8554/main.264

No QR value is ever decoded. The target is registered automatically, then every QR is compared:

  1. GRID MATCH (decisive): corners refined on the fixed QR patterns, 4-way rotation chosen from
     the finders, then ONLY the data/ECC modules are compared with the reference.
     Same QR ~0.9-1.0, different QR ~0.5. Look-alike text can reach ~0.8, so ACCEPT = 0.90.
  2. SIFT + RANSAC (second opinion): used only when the QR is big enough in the frame. If it is
     big enough and SIFT clearly disagrees, the candidate is VETOED.
  3. Margin over the 2nd-best QR in the frame, and VOTE_NEED of the last VOTE_WINDOW frames.

Keys:  r = register a new target    q = quit    p = save snapshot
       e / z = software zoom in / out (crop of the centre, applied BEFORE detection)
       w / s / a / d = gimbal up / down / left / right    c = centre gimbal    x = look straight down
       = / - = bigger / smaller gimbal step
"""
import os
import sys
import time
import argparse
import threading
from collections import deque

import av
av.logging.set_level(None)                    # hide "Could not find ref with POC" spam while waiting for a keyframe
av.logging.set_libav_level(av.logging.PANIC)  # (set_level(FATAL) actually turned PyAV's logging ON)
import cv2
import numpy as np

# =====================================================================
# CONFIGURATION  (edit here)
# =====================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "best(1).pt")   # same model as yolo.py (GPU, fp16)
CAMERA_INDEX = "rtsp://192.168.144.25:8554/main.264"   # SIYI gimbal camera (same as yolo.py). 0 = laptop webcam
FRAME_WIDTH = 1280          # ask the camera for this size (1920x1080 for the real flight)
FRAME_HEIGHT = 720
YOLO_IMGSZ = 640            # MUST equal the size the NCNN model was exported at
CONF_THRESHOLD = 0.30

REFERENCE_FILE = "target_ref_hybrid.npz"
LOAD_SAVED_REFERENCE = False   # True = skip registration if REFERENCE_FILE already exists

QR_MODULES = None           # None = auto-detect (21/25/29/33). Set 21 or 25 etc. to lock it.
N_CANDIDATES = (21, 25, 29, 33)

# --- registration (auto-lock) ---
REG_SHOTS = 8               # good frames collected, then majority-voted
REG_MIN_FIXED = 0.90        # fixed-pattern agreement required for a registration frame
MIN_SHARPNESS = 40.0        # Laplacian variance of the rectified QR; rejects motion blur

# --- matching ---
ACCEPT = 0.90               # data-module agreement for "same QR"      (TUNE on real frames)
MARGIN = 0.10               # best must beat the 2nd QR in the frame by this
MIN_FIXED = 0.80            # below this the candidate cannot be judged -> never a match
VOTE_WINDOW, VOTE_NEED = 6, 4

# --- SIFT second opinion ---
USE_SIFT = True
SIFT_MIN_SIDE_PX = 90       # only use SIFT when the QR is at least this wide in the frame
SIFT_VETO_INLIERS = 8       # if SIFT is usable and inliers < this, veto the grid match
SIFT_RATIO = 0.80
PATCH = 220

# --- grid sampling ---
C = 8                       # canvas pixels per module
PAD = 8
SAMPLE_LO, SAMPLE_HI = 2, 6
MIN_CONTRAST = 25.0

SHOW_SCALE = 1.0            # shrink the preview window if the frame is large (e.g. 0.5)

# --- gimbal (SIYI A8 mini), reused from gimbal_control.py ---
GIMBAL_ENABLED = True       # False = no gimbal keys / no UDP traffic
GIMBAL_DIR = HERE           # folder that contains gimbal_control.py
GIMBAL_STEP = 5.0           # degrees per key press
GIMBAL_REPLY_TIMEOUT = 0.05  # short, so a missing gimbal reply never stalls detection

# --- software zoom (centre crop before YOLO, so a small QR gets more pixels) ---
ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 1.0, 8.0, 0.25

# --- GPU: used automatically when the model is a .pt file and CUDA is available ---
USE_CUDA_FP16 = True

# --- low latency: the QR matching runs in its own worker thread ---
# The video/YOLO loop never waits for it; the worker always takes the NEWEST frame and skips old ones.
MATCH_MAX_BOXES = 3         # verify at most this many QR boxes per pass (most confident first)
MATCH_IDLE_RATIO = 1.0      # worker sleeps this x its work time after each pass => uses <= ~50 % of a core,
                            # leaving CPU/GIL for the video decoder. 0 = run flat out.

PRINT_TIMING = False        # print per-frame YOLO timings (pre / inf / post) to find the bottleneck
DECODE_QR_TEXT = False      # as in yolo.py: also read the text inside each QR and show it in the label.
                            # Off by default: the matcher is built to work WITHOUT decoding the QR.

ALIGN = {2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
         7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50]}


# =====================================================================
# QR LAYOUT (fixed vs data modules)
# =====================================================================
def _version(n):
    return (n - 17) // 4


def function_mask(n):
    """True = function module (finders, timing, format/version info, alignment): not compared."""
    m = np.zeros((n, n), bool)
    m[:8, :8] = m[:8, -8:] = m[-8:, :8] = True
    m[6, :] = m[:, 6] = True
    m[8, :9] = m[:9, 8] = True
    m[8, n - 8:] = m[n - 8:, 8] = True
    v = _version(n)
    if v >= 2:
        pos = ALIGN[v]
        for r in pos:
            for c in pos:
                if (r, c) in ((6, 6), (6, pos[-1]), (pos[-1], 6)):
                    continue
                m[r - 2:r + 3, c - 2:c + 3] = True
    if v >= 7:
        m[:6, n - 11:n - 8] = True
        m[n - 11:n - 8, :6] = True
    return m


_PATTERN_CACHE = {}


def expected_pattern(n):
    """(expected_bits, score_mask): modules whose value is identical in every QR of this size."""
    if n in _PATTERN_CACHE:
        return _PATTERN_CACHE[n]
    exp = np.zeros((n, n), bool)
    sm = np.zeros((n, n), bool)
    f = np.ones((7, 7), bool)
    f[1:6, 1:6] = False
    f[2:5, 2:5] = True
    for r, c in ((0, 0), (0, n - 7), (n - 7, 0)):
        exp[r:r + 7, c:c + 7] = f
        sm[r:r + 7, c:c + 7] = True
    sm[7, :8] = sm[:8, 7] = True
    sm[7, n - 8:] = sm[:8, n - 8] = True
    sm[n - 8, :8] = sm[n - 8:, 7] = True
    for i in range(8, n - 8):
        sm[6, i] = sm[i, 6] = True
        exp[6, i] = exp[i, 6] = (i % 2 == 0)
    exp[n - 8, 8] = True
    sm[n - 8, 8] = True
    v = _version(n)
    if v >= 2:
        a = np.ones((5, 5), bool)
        a[1:4, 1:4] = False
        a[2, 2] = True
        pos = ALIGN[v]
        for r in pos:
            for c in pos:
                if (r, c) in ((6, 6), (6, pos[-1]), (pos[-1], 6)):
                    continue
                exp[r - 2:r + 3, c - 2:c + 3] = a
                sm[r - 2:r + 3, c - 2:c + 3] = True
    _PATTERN_CACHE[n] = (exp, sm)
    return exp, sm


# =====================================================================
# GEOMETRY
# =====================================================================
def order_corners(pts):
    """Clockwise order at any heading. The 4-way rotation is resolved later from the finders."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0).astype(np.float32)


def quad_side(quad):
    q = order_corners(quad)
    return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))


GET_QUAD_MAX_PX = 640       # longest side of the image the OpenCV QR detector is run on
# corners are accepted when their area is QUAD_MIN_AREA..1.4 x the YOLO box and their centre lies in the box.
# Was 0.4: a small (far) QR in a loose YOLO box (87 px QR, 153x131 box = 0.38) lost its correct corners.
QUAD_MIN_AREA = 0.2


def _quad_fits(q, box, box_area):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = np.asarray(q, np.float32).reshape(-1, 2).mean(axis=0)
    return QUAD_MIN_AREA * box_area <= cv2.contourArea(q) <= 1.4 * box_area and x1 <= cx <= x2 and y1 <= cy <= y2


def get_quad(gray, box):
    """Initial 4 corners from a YOLO box (refined later). Returns (quad, source)."""
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    pad = int(0.2 * max(bw, bh)) + 4
    cx1, cy1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    cx2, cy2 = min(w, int(x2) + pad), min(h, int(y2) + pad)
    crop = gray[cy1:cy2, cx1:cx2]
    if crop.shape[0] < 12 or crop.shape[1] < 12:
        return None, "tiny"
    off = np.float32([cx1, cy1])
    box_area = max(bw * bh, 1.0)

    det = cv2.QRCodeDetector()
    # never run the detector on more than GET_QUAD_MAX_PX: a near QR was detected on a ~1000 px crop and,
    # when that failed, on 2x / 3x enlargements of it (1.8-2.7 s per frame). Big crops are shrunk instead;
    # the corners are refined on the full image afterwards anyway.
    big = max(crop.shape[:2])
    scales = sorted({round(min(s, GET_QUAD_MAX_PX / big), 3) for s in (1, 2, 3)}, key=lambda s: abs(s - 1))
    for scale in scales:
        img = crop if scale == 1 else cv2.resize(crop, None, fx=scale, fy=scale,
                                                 interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        try:
            ok, pts = det.detect(img)
        except cv2.error:
            ok, pts = False, None
        if ok and pts is not None:
            q = pts.reshape(4, 2).astype(np.float32) / scale
            if _quad_fits(q + off, box, box_area):
                return q + off, "detector"

    _, b = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(round(max(bw, bh) / 12)) | 1)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32) + off
        if _quad_fits(q, box, box_area):
            return q, "blob"

    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), "box"


def rectify(gray, quad, n):
    """Warp the QR to an n*C square canvas (+PAD border). Pre-blurs when shrinking."""
    quad = order_corners(quad)
    h, w = gray.shape[:2]
    x0, y0 = np.floor(quad.min(axis=0)).astype(int) - 6
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 6
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = gray[y0:y1, x0:x1]
    q = quad - np.float32([x0, y0])
    side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
    ratio = side / n / C
    if ratio > 1.2:
        crop = cv2.GaussianBlur(crop, (0, 0), 0.55 * ratio)
    s = n * C
    dst = np.float32([[PAD, PAD], [PAD + s, PAD], [PAD + s, PAD + s], [PAD, PAD + s]])
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(crop, M, (s + 2 * PAD, s + 2 * PAD),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sample(g, n, dx=0, dy=0):
    s = n * C
    a = g[PAD + dy:PAD + dy + s, PAD + dx:PAD + dx + s].astype(np.float32)
    return a.reshape(n, C, n, C)[:, SAMPLE_LO:SAMPLE_HI, :, SAMPLE_LO:SAMPLE_HI].mean(axis=(1, 3))


def orient(cells, n):
    """Pick the 4-way rotation from the FIXED patterns. Returns (fixed_score, bits_oriented)."""
    exp, sm = expected_pattern(n)
    blk, wht = exp & sm, (~exp) & sm
    best = (0.0, None)
    for k in range(4):
        r = np.rot90(cells, k)
        b, w = np.median(r[blk]), np.median(r[wht])
        if w - b < MIN_CONTRAST:
            continue
        bits = r < (b + w) / 2.0
        sc = float((bits[sm] == exp[sm]).mean())
        if sc > best[0]:
            best = (sc, bits)
    if best[1] is None:
        return 0.0, np.zeros((n, n), bool)
    return best


def fixed_score(gray, quad, n):
    g = rectify(gray, quad, n)
    return 0.0 if g is None else orient(sample(g, n), n)[0]


REFINE_MAX_SCALE = 1.2      # refine a QR bigger than this x the n*C canvas on a shrunk copy of its region


def refine_quad(gray, quad, n, max_rounds=14):
    """Coordinate descent on the 4 corners to maximise fixed-pattern agreement.
    A big QR (held close to the camera) is refined on a shrunk copy of its region: every one of the up to
    224 tries re-blurs and re-warps the region, which took 1.8-2.7 s per frame for a near QR. The grid is
    read on an n*C canvas anyway, so the extra pixels added nothing but time."""
    quad = order_corners(quad)
    f = REFINE_MAX_SCALE * n * C / quad_side(quad)
    if f >= 1.0:
        return _refine_quad(gray, quad, n, max_rounds)
    h, w = gray.shape[:2]
    x0, y0 = np.maximum(np.floor(quad.min(axis=0)).astype(int) - 8, 0)
    x1, y1 = np.minimum(np.ceil(quad.max(axis=0)).astype(int) + 8, [w, h])
    small = cv2.resize(gray[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    off = np.float32([x0, y0])
    q, best = _refine_quad(small, (quad - off + 0.5) * f - 0.5, n, max_rounds)   # pixel-centre exact scaling
    return ((q + 0.5) / f - 0.5 + off).astype(np.float32), best


def _refine_quad(gray, quad, n, max_rounds):
    quad = quad.copy()
    best = fixed_score(gray, quad, n)
    step = max(0.6, 0.35 * quad_side(quad) / n)
    for _ in range(max_rounds):
        if best >= 0.985:
            break
        improved = False
        for i in range(4):
            for ax in (0, 1):
                for sgn in (-1.0, 1.0):
                    q = quad.copy()
                    q[i, ax] += sgn * step
                    sc = fixed_score(gray, q, n)
                    if sc > best + 1e-6:
                        best, quad, improved = sc, q, True
        if not improved:
            step *= 0.5
            if step < 0.12:
                break
    return quad, best


def bits_of(gray, quad, n):
    g = rectify(gray, quad, n)
    if g is None:
        return 0.0, np.zeros((n, n), bool)
    return orient(sample(g, n), n)


def sharpness_of(gray, quad):
    """Laplacian variance of the QR region, measured on a fixed 128x128 warp (scale independent)."""
    q = order_corners(quad)
    dst = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
    M = cv2.getPerspectiveTransform(q, dst)
    p = cv2.warpPerspective(gray, M, (128, 128), flags=cv2.INTER_AREA)
    return float(cv2.Laplacian(p, cv2.CV_64F).var())


# =====================================================================
# SIFT second opinion
# =====================================================================
_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
_sift = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.03, edgeThreshold=10) \
    if hasattr(cv2, "SIFT_create") else None
_bf = cv2.BFMatcher(cv2.NORM_L2)


def sift_patch(gray, quad):
    q = order_corners(quad)
    dst = np.float32([[0, 0], [PATCH - 1, 0], [PATCH - 1, PATCH - 1], [0, PATCH - 1]])
    M = cv2.getPerspectiveTransform(q, dst)
    p = cv2.warpPerspective(gray, M, (PATCH, PATCH), flags=cv2.INTER_CUBIC)
    return _clahe.apply(p)


def sift_describe(gray, quad):
    if _sift is None:
        return None, None
    kp, des = _sift.detectAndCompute(sift_patch(gray, quad), None)
    if des is None:
        return None, None
    return np.float32([k.pt for k in kp]), des


def sift_inliers(ref_pts, ref_des, gray, quad):
    """RANSAC-verified SIFT inliers between the reference patch and this candidate."""
    if _sift is None or ref_des is None:
        return 0
    pts, des = sift_describe(gray, quad)
    if des is None or len(des) < 8:
        return 0
    good = []
    for pair in _bf.knnMatch(ref_des, des, k=2):
        if len(pair) == 2 and pair[0].distance < SIFT_RATIO * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return len(good) // 2
    src = np.float32([ref_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return 0 if mask is None else int(mask.sum())


# =====================================================================
# REFERENCE + REGISTRATION
# =====================================================================
class Reference:
    def __init__(self, n, bits, sift_pts=None, sift_des=None):
        self.n, self.bits = n, bits.astype(bool)
        self.sift_pts, self.sift_des = sift_pts, sift_des

    def save(self, path=REFERENCE_FILE):
        d = dict(n=self.n, bits=self.bits)
        if self.sift_des is not None:
            d.update(sift_pts=self.sift_pts, sift_des=self.sift_des)
        np.savez(path, **d)
        s, q = 10, 4
        img = np.full(((self.n + 2 * q) * s,) * 2, 255, np.uint8)
        big = np.kron(self.bits, np.ones((s, s), bool))
        img[q * s:q * s + self.n * s, q * s:q * s + self.n * s][big] = 0
        cv2.imwrite(os.path.splitext(path)[0] + ".png", img)
        return img

    @staticmethod
    def load(path=REFERENCE_FILE):
        d = np.load(path)
        return Reference(int(d["n"]), d["bits"],
                         d["sift_pts"] if "sift_pts" in d else None,
                         d["sift_des"] if "sift_des" in d else None)

    def image(self, size=110):
        s, q = 10, 4
        img = np.full(((self.n + 2 * q) * s,) * 2, 255, np.uint8)
        big = np.kron(self.bits, np.ones((s, s), bool))
        img[q * s:q * s + self.n * s, q * s:q * s + self.n * s][big] = 0
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


class Registrar:
    """Collects REG_SHOTS sharp, well-aligned frames of the target and majority-votes the grid."""

    def __init__(self):
        self.n = QR_MODULES
        self.shots = []
        self.best_sharp = -1.0
        self.best_sift = (None, None)

    def progress(self):
        return len(self.shots)

    def add(self, gray, box, quad=None):
        """quad: corners already found for this box by the caller (get_quad is then not run again)."""
        if quad is None:
            quad, _ = get_quad(gray, box)
        if quad is None:
            return None, "no corners"
        sh = sharpness_of(gray, quad)               # cheap: reject a blurred (moving) QR before the search
        if sh < MIN_SHARPNESS:
            return None, f"blur {sh:.0f} < {MIN_SHARPNESS:.0f}"
        if self.n is None:
            # try the module counts in order of their fixed-pattern score at the rough corners and stop at the
            # first that fits: refining a wrong count never fits and runs all 14 rounds (~60-100 ms each)
            ranked = sorted(N_CANDIDATES, key=lambda n: -fixed_score(gray, quad, n))
            best = (0.0, None, None)
            for n in ranked:
                q, fs = refine_quad(gray, quad, n)
                if fs > best[0]:
                    best = (fs, n, q)
                if fs >= REG_MIN_FIXED:
                    break
            fs, n, q = best
            if fs < REG_MIN_FIXED:
                return None, f"alignment {fs:.2f} < {REG_MIN_FIXED}"
            self.n = n
        else:
            q, fs = refine_quad(gray, quad, self.n)
            if fs < REG_MIN_FIXED:
                return None, f"alignment {fs:.2f} < {REG_MIN_FIXED}"
        sh = sharpness_of(gray, q)
        if sh < MIN_SHARPNESS:
            return None, f"blur {sh:.0f} < {MIN_SHARPNESS:.0f}"
        self.shots.append(bits_of(gray, q, self.n)[1])
        if sh > self.best_sharp and USE_SIFT:
            self.best_sharp = sh
            self.best_sift = sift_describe(gray, q)
        if len(self.shots) >= REG_SHOTS:
            return self.finish(), "done"
        return None, "collecting"

    def finish(self):
        cons = np.array(self.shots).mean(axis=0) >= 0.5
        dm = ~function_mask(self.n)
        keep = [s for s in self.shots if (s[dm] == cons[dm]).mean() >= 0.90]
        if len(keep) < max(3, REG_SHOTS // 2):
            self.shots, self.best_sharp = [], -1.0      # inconsistent: start over
            return None
        cons = np.array(keep).mean(axis=0) >= 0.5
        pts, des = self.best_sift
        return Reference(self.n, cons, pts, des)


# =====================================================================
# MATCHING
# =====================================================================
def match_candidate(ref, gray, quad):
    n = ref.n
    q, fs = refine_quad(gray, quad, n)
    out = {"grid": 0.0, "fixed": fs, "quad": q, "side": quad_side(q), "sift": None}
    if fs < MIN_FIXED:
        return out
    g = rectify(gray, q, n)
    if g is None:
        return out
    dm = ~function_mask(n)
    best = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sc, bits = orient(sample(g, n, dx, dy), n)
            if sc >= MIN_FIXED:
                best = max(best, float((bits[dm] == ref.bits[dm]).mean()))
    out["grid"] = best
    if USE_SIFT and ref.sift_des is not None and out["side"] >= SIFT_MIN_SIDE_PX and best >= 0.70:
        out["sift"] = sift_inliers(ref.sift_pts, ref.sift_des, gray, q)
    return out


class Verifier:
    def __init__(self, ref):
        self.ref = ref
        self.hist = deque(maxlen=VOTE_WINDOW)

    def update(self, gray, boxes, quads=None):
        """quads: corners already found for each box by the caller (get_quad is then not run again)."""
        cands = []
        for i, b in enumerate(boxes):
            quad = quads[i] if quads is not None else get_quad(gray, b)[0]
            if quad is None:
                continue
            r = match_candidate(self.ref, gray, quad)
            r["box"] = np.asarray(b, float)
            r["i"] = i                              # index of the box in `boxes` (callers map it to a position)
            r["vetoed"] = r["sift"] is not None and r["sift"] < SIFT_VETO_INLIERS
            r["score"] = 0.0 if r["vetoed"] else r["grid"]
            cands.append(r)
        cands.sort(key=lambda r: r["grid"], reverse=True)
        ok, margin = False, 0.0
        if cands:
            second = cands[1]["grid"] if len(cands) > 1 else 0.0
            margin = cands[0]["grid"] - second
            ok = (cands[0]["score"] >= ACCEPT) and (len(cands) == 1 or margin >= MARGIN)
        self.hist.append(ok)                       # frames with no detection push False
        confirmed = ok and sum(self.hist) >= VOTE_NEED
        res = {"confirmed": bool(confirmed), "frame_ok": ok, "cands": cands, "margin": margin}
        if confirmed:
            cx, cy = cands[0]["quad"].mean(axis=0)
            h, w = gray.shape[:2]
            res["offset_norm"] = (float((cx - w / 2) / (w / 2)), float((cy - h / 2) / (h / 2)))
        return res


# =====================================================================
# VIDEO
# =====================================================================
class LatestFrame:
    """Background reader that always holds the newest frame (no RTSP lag buffer).

    Camera index -> OpenCV.  RTSP URL -> PyAV (handles H.264 and H.265 with a low-delay decoder).
    """

    def __init__(self, src):
        self.fps, self.error = 0.0, None
        self.lock, self.frame, self.ts, self.stop = threading.Lock(), None, 0.0, False
        self.cap = None
        is_idx = str(src).isdigit()
        if not is_idx and str(src).startswith("rtsp"):
            self.url = str(src)
            threading.Thread(target=self._loop_av, daemon=True).start()
            return                                  # connects in the background; no waiting here
        if is_idx:
            self.cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(src))
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        else:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                  "rtsp_transport;udp|fflags;nobuffer|flags;low_delay")
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {src!r}. Change CAMERA_INDEX (0, 1, 2 ...) "
                               f"or close other apps using the camera.")
        threading.Thread(target=self._loop, daemon=True).start()

    def _tick(self, count, start):
        """Update the measured camera/stream FPS once per second."""
        elapsed = time.perf_counter() - start
        if elapsed >= 1.0:
            self.fps = count / elapsed
            return 0, time.perf_counter()
        return count, start

    def _loop(self):
        count, start = 0, time.perf_counter()
        while not self.stop:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.ts = f, time.time()
            count, start = self._tick(count + 1, start)

    def _loop_av(self):
        """Decode the RTSP stream; if it stalls or drops, reconnect instead of freezing."""
        while not self.stop:
            container = None
            try:
                container = av.open(self.url)           # default options, as VideoStream in gimbal_control.py
                stream = container.streams.video[0]
                count, start = 0, time.perf_counter()
                for decoded in container.decode(stream):
                    if self.stop:
                        break
                    img = decoded.to_ndarray(format="bgr24")
                    with self.lock:
                        self.frame, self.ts = img, time.time()
                    self.error = None
                    count, start = self._tick(count + 1, start)
            except Exception as exc:
                self.error = str(exc)
                print(f"[STREAM] {exc} - reconnecting in 1 s")
            finally:
                if container is not None:
                    container.close()
            if not self.stop:
                time.sleep(1.0)

    def read(self):
        with self.lock:
            return self.frame, self.ts

    def release(self):
        self.stop = True
        time.sleep(0.05)
        if self.cap is not None:
            self.cap.release()


# =====================================================================
# DRAWING
# =====================================================================
def decode_qr(detector, frame, box, pad=20):
    """Try to read the QR text inside a YOLO box (with some padding), as in yolo.py."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0:
        return ""
    text, _, _ = detector.detectAndDecode(crop)
    return text


def crop_zoom(frame, zoom):
    """Software zoom: keep the centre 1/zoom of the full-resolution frame."""
    if zoom <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return frame[y0:y0 + ch, x0:x0 + cw]


def put(img, text, org, col, scale=0.6, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th)


GREEN, AMBER, RED, GREY = (0, 255, 0), (0, 200, 255), (0, 0, 255), (170, 170, 170)


def draw_target_panel(out, ref_img, verdict, col):
    """Left panel: the TARGET QR we are looking for, and whether the QR in view is CORRECT or WRONG."""
    if ref_img is None:
        return
    size, x, y = 160, 10, 90
    h, w = out.shape[:2]
    if y + size + 70 > h or x + size > w:
        return
    out[y:y + size, x:x + size] = cv2.cvtColor(cv2.resize(ref_img, (size, size),
                                                          interpolation=cv2.INTER_NEAREST),
                                               cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (x, y), (x + size, y + size), col, 3)
    put(out, "TARGET QR", (x + 2, y + size + 22), (255, 255, 255), 0.6, 2)
    cv2.rectangle(out, (x, y + size + 32), (x + size, y + size + 72), col, -1)
    put(out, verdict, (x + 8, y + size + 62), (0, 0, 0), 0.8, 2)


def draw_matching(frame, res, ref_img):
    out = frame.copy()
    confirmed = res["confirmed"]
    for i, r in enumerate(res["cands"]):
        best_ok = i == 0 and r["score"] >= ACCEPT
        col = GREEN if (best_ok and confirmed) else AMBER if best_ok else RED
        cv2.polylines(out, [order_corners(r["quad"]).astype(np.int32)], True, col, 3 if best_ok else 2)
        sift = "" if r["sift"] is None else f" sift {r['sift']}"
        veto = " VETO" if r["vetoed"] else ""
        text = f" | {r['text']}" if r.get("text") else ""
        word = ("CORRECT" if confirmed else "CHECKING") if best_ok else "WRONG"
        label = f"{word} {r['grid']:.2f}{sift}{veto}{text}"
        put(out, label, (int(r["box"][0]), max(24, int(r["box"][1]) - 8)), col)

    # verdict for the QR currently in view
    if not res["cands"]:
        verdict, vcol = "NO QR", GREY
    elif confirmed:
        verdict, vcol = "CORRECT", GREEN
    elif res["cands"][0]["score"] >= ACCEPT:
        verdict, vcol = "CHECKING", AMBER
    else:
        verdict, vcol = "WRONG", RED
    put(out, {"CORRECT": "CORRECT QR - TARGET CONFIRMED", "CHECKING": "checking...",
              "WRONG": "WRONG QR", "NO QR": "searching"}[verdict], (20, 40), vcol, 1.0, 2)
    if confirmed:
        ox, oy = res["offset_norm"]
        put(out, f"offset x{ox:+.2f} y{oy:+.2f}", (20, 75), GREEN, 0.7)
    draw_target_panel(out, ref_img, verdict, vcol)
    return out


def draw_register(frame, boxes, confs, progress, msg):
    out = frame.copy()
    for b, c in zip(boxes, confs):
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        put(out, f"QR {c:.2f} {x2 - x1}px", (x1, max(24, y1 - 8)), (0, 255, 255))
    pct = int(100 * progress / REG_SHOTS)
    put(out, f"REGISTERING TARGET: {pct}%  ({msg})", (20, 40), (0, 255, 255), 0.8, 2)
    if not len(boxes):
        put(out, "no QR detected - show the target QR", (20, 75), (0, 0, 255), 0.7)
    return out


# =====================================================================
# BACKGROUND MATCH WORKER  (this is what removes the latency)
# =====================================================================
class MatchWorker:
    """Registration + verification in a separate thread.

    The display loop calls submit() (instant, never blocks) and latest() (instant). The worker picks
    up only the newest submitted frame, so slow matching can never queue up or delay the video.
    """

    def __init__(self):
        self.cv = threading.Condition()
        self.job, self.out, self.stop = None, None, False
        self.gen = 0
        self.ref, self.ver, self.ref_img, self.reg = None, None, None, Registrar()
        self.last_print = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # ---- called from the main thread ----
    def load_reference(self, ref):
        with self.cv:
            self.gen += 1
            self.ref, self.ver, self.ref_img = ref, Verifier(ref), ref.image()
            self.job, self.out = None, None

    def reset(self):
        with self.cv:
            self.gen += 1
            self.ref, self.ver, self.ref_img, self.reg = None, None, None, Registrar()
            self.job, self.out = None, None

    def submit(self, frame, boxes, confs, zoom):
        with self.cv:
            self.job = (frame, boxes, confs, zoom)      # replaces any older, unprocessed job
            self.cv.notify()

    def latest(self):
        with self.cv:
            return self.out

    def close(self):
        with self.cv:
            self.stop = True
            self.cv.notify()
        self.thread.join(timeout=1.0)

    # ---- worker thread ----
    def _run(self):
        qr_detector = cv2.QRCodeDetector()
        while True:
            with self.cv:
                while self.job is None and not self.stop:
                    self.cv.wait(0.2)
                if self.stop:
                    return
                job, self.job = self.job, None
                gen, ref, ver, reg = self.gen, self.ref, self.ver, self.reg
            t0 = time.perf_counter()
            try:
                out, new_ref = self._process(job, ref, ver, reg, qr_detector)
            except Exception as exc:                       # never let the worker die silently
                print(f"[MATCH] error: {exc}")
                out, new_ref = None, None
            work = time.perf_counter() - t0
            with self.cv:
                if gen == self.gen:                        # ignore results from before a reset
                    if new_ref is not None:
                        self.ref, self.ver, self.ref_img = new_ref, Verifier(new_ref), new_ref.image()
                    if out is not None:
                        out["ms"] = work * 1000.0
                        out["ref_img"] = self.ref_img
                        self.out = out
            if MATCH_IDLE_RATIO > 0:
                time.sleep(min(0.5, work * MATCH_IDLE_RATIO))   # give CPU/GIL back to the decoder

    def _process(self, job, ref, ver, reg, qr_detector):
        frame, boxes, confs, zoom = job
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if ref is None:                                    # ---- registration ----
            msg = "no QR"
            new_ref = None
            if len(boxes):
                done, msg = reg.add(gray, boxes[int(np.argmax(confs))])
                if done is not None:
                    done.save()
                    new_ref = done
                    print(f"[REGISTERED] N={done.n}  SIFT keypoints="
                          f"{0 if done.sift_des is None else len(done.sift_des)}  saved {REFERENCE_FILE}")
            return {"mode": "register", "progress": reg.progress(), "msg": msg,
                    "zoom": zoom, "t": time.time()}, new_ref
        # ---- verification ----
        if len(boxes) > MATCH_MAX_BOXES:
            keep = np.argsort(-confs)[:MATCH_MAX_BOXES]
            boxes = boxes[keep]
        res = ver.update(gray, boxes)
        if DECODE_QR_TEXT:
            for c in res["cands"]:
                c["text"] = decode_qr(qr_detector, frame, c["box"])
                if c["text"]:
                    print(c["text"])
        if res["confirmed"]:
            # report the offset relative to the FULL camera frame, whatever the zoom is
            res["offset_norm"] = (res["offset_norm"][0] / zoom, res["offset_norm"][1] / zoom)
            if time.time() - self.last_print > 0.5:
                b = res["cands"][0]
                print(f"CONFIRMED grid={b['grid']:.3f} sift={b['sift']} margin={res['margin']:.2f} "
                      f"offset={res['offset_norm']}")
                self.last_print = time.time()
        return {"mode": "match", "res": res, "zoom": zoom, "t": time.time()}, None


def draw_live_boxes(frame, boxes, confs, text, ref_img=None):
    """Plain YOLO boxes on the live frame (used while the matcher has no fresh result)."""
    out = frame.copy()
    for b, c in zip(boxes, confs):
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        put(out, f"QR {c:.2f}", (x1, max(24, y1 - 8)), (0, 200, 255))
    put(out, text, (20, 40), (0, 200, 255), 0.8, 2)
    draw_target_panel(out, ref_img, "CHECKING", AMBER)
    return out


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


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=CAMERA_INDEX, help="camera index (0,1,...) or RTSP URL")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--imgsz", type=int, default=YOLO_IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    args = ap.parse_args()

    # The heavy import first (it hogs the Python GIL for seconds and would starve the stream thread),
    # then connect to the stream so the keyframe wait overlaps with the model load + GPU warm-up
    from ultralytics import YOLO
    print(f"[INFO] Opening camera: {args.camera!r}")
    cam = LatestFrame(args.camera)

    if not os.path.exists(args.model):
        sys.exit(f"Model not found: {args.model}")
    print(f"[INFO] Loading YOLO model: {args.model}")
    model = YOLO(args.model, task="detect")
    predict_kw = {}
    if USE_CUDA_FP16 and str(args.model).endswith(".pt"):
        import torch
        if torch.cuda.is_available():
            model.to("cuda:0")
            predict_kw = dict(device=0, **fp16_kwargs())
            print("[INFO] YOLO on GPU:", torch.cuda.get_device_name(0))
        else:
            print("[INFO] CUDA not available - YOLO on CPU")
    print(f"[INFO] SIFT: {'on' if USE_SIFT and _sift is not None else 'off'}")

    gimbal = None
    if GIMBAL_ENABLED:
        try:
            sys.path.insert(0, GIMBAL_DIR)
            from gimbal_control import (DOWN_PITCH, PITCH_LIMITS, PITCH_READBACK_OFFSET,
                                        YAW_LIMITS, SiyiGimbal, clamp, wrap180)
            gimbal = SiyiGimbal(timeout=GIMBAL_REPLY_TIMEOUT)
        except Exception as exc:
            print(f"[WARN] gimbal disabled: {exc}")
    g_target, g_step, g_reported, g_poll = [0.0, 0.0], GIMBAL_STEP, None, 0.0
    zoom = 1.0
    print("Model classes:", model.names)

    # Warm up on a real frame so CUDA/cuDNN set up for the actual (non-square) shape
    first = None
    while first is None:
        first, _ = cam.read()
        if first is None:
            time.sleep(0.01)      # the reader keeps retrying and prints its own [STREAM] errors
    for _ in range(3):
        model.predict(first, imgsz=args.imgsz, conf=args.conf, verbose=False, **predict_kw)

    worker = MatchWorker()
    if LOAD_SAVED_REFERENCE and os.path.exists(REFERENCE_FILE):
        ref = Reference.load()
        worker.load_reference(ref)
        print(f"[INFO] Loaded saved reference N={ref.n}")
    else:
        print("[*] Show the TARGET QR - it will be registered automatically.")
    print("[*] r = new target   p = snapshot   q = quit   e/z = zoom   WASD/C/X = gimbal\n")

    last_ts = 0.0
    loop_fps, loop_t = 0.0, time.perf_counter()
    disp = None
    while True:
        frame, ts = cam.read()
        if frame is None or ts == last_ts:
            # no new frame: keep the window alive and say so, instead of looking frozen
            if disp is not None and time.time() - last_ts > 1.0:
                stale = disp.copy()
                put(stale, f"NO NEW FRAME for {time.time() - last_ts:.0f}s"
                    + (f" - {cam.error}" if cam.error else ""), (20, stale.shape[0] - 20),
                    (0, 0, 255), 0.7, 2)
                cv2.imshow("QR hybrid matcher", stale)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            time.sleep(0.002)
            continue
        last_ts = ts
        src_h, src_w = frame.shape[:2]
        frame = crop_zoom(frame, zoom)       # zoom BEFORE detection: the QR gets more pixels
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, **predict_kw)[0]
        if PRINT_TIMING:
            s_ = r.speed
            print(f"pre {s_['preprocess']:.1f} ms | inf {s_['inference']:.1f} ms | post {s_['postprocess']:.1f} ms")
        boxes, confs = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

        worker.submit(frame, boxes, confs, zoom)        # instant: the worker takes it when it is free
        out = worker.latest()

        # ---- draw on the LIVE frame, using the newest matcher result ----
        fresh = out is not None and out["zoom"] == zoom and time.time() - out["t"] < 1.0
        if out is None or out["mode"] == "register":
            prog, msg = (0, "starting") if out is None else (out["progress"], out["msg"])
            disp = draw_register(frame, boxes, confs, prog, msg)
        elif fresh:
            disp = draw_matching(frame, out["res"], out["ref_img"])
            put(disp, f"match {out['ms']:.0f} ms  age {1000 * (time.time() - out['t']):.0f} ms",
                (20, disp.shape[0] - 20), (0, 255, 0), 0.5, 1)
        else:
            disp = draw_live_boxes(frame, boxes, confs, "matching...",
                                   None if out is None else out.get("ref_img"))

        if zoom > 1.0:
            disp = cv2.resize(disp, (src_w, src_h))     # keep the window size constant when zoomed

        # status lines: resolution / zoom / FPS, and the gimbal angle
        now = time.perf_counter()
        loop_fps = 0.9 * loop_fps + 0.1 / max(now - loop_t, 1e-6)
        loop_t = now
        put(disp, f"{src_w}x{src_h}  Zoom {zoom:.2f}x  Video FPS {cam.fps:4.1f}  Proc FPS {loop_fps:4.1f}",
            (disp.shape[1] - 640, 25), (0, 255, 0), 0.55, 1)
        if gimbal:
            if time.time() - g_poll > 0.5:
                att = gimbal.get_attitude()
                g_reported = (att[0], wrap180(att[1] - PITCH_READBACK_OFFSET)) if att else None
                g_poll = time.time()
            gtxt = (f"Gimbal yaw {g_reported[0]:6.1f} pitch {g_reported[1]:6.1f}"
                    if g_reported else "Gimbal: no reply")
            put(disp, f"{gtxt}  step {g_step:.0f}", (disp.shape[1] - 640, 50), (0, 255, 0), 0.55, 1)

        if SHOW_SCALE != 1.0:
            disp = cv2.resize(disp, None, fx=SHOW_SCALE, fy=SHOW_SCALE)
        cv2.imshow("QR hybrid matcher", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k in (ord("r"), ord("R")):
            worker.reset()
            print("[RESET] show the new target QR")
        elif k == ord("e"):
            zoom = min(zoom + ZOOM_STEP, ZOOM_MAX)
        elif k == ord("z"):
            zoom = max(zoom - ZOOM_STEP, ZOOM_MIN)
        elif gimbal and k == ord("c"):
            g_target[:] = [0.0, 0.0]
            gimbal.center()
        elif gimbal and k == ord("x"):
            g_target[:] = [0.0, DOWN_PITCH]
            gimbal.set_angle(*g_target)
        elif gimbal and k in (ord("="), ord("+")):
            g_step = min(g_step + 1.0, 30.0)
        elif gimbal and k == ord("-"):
            g_step = max(g_step - 1.0, 1.0)
        elif gimbal and k in (ord("w"), ord("s"), ord("a"), ord("d")):
            if k == ord("w"):
                g_target[1] += g_step
            elif k == ord("s"):
                g_target[1] -= g_step
            elif k == ord("d"):
                g_target[0] += g_step
            else:
                g_target[0] -= g_step
            g_target[0] = clamp(g_target[0], *YAW_LIMITS)
            g_target[1] = clamp(g_target[1], *PITCH_LIMITS)
            gimbal.set_angle(*g_target)
        if k == ord("p"):
            name = time.strftime("snap_%H%M%S.png")
            cv2.imwrite(name, disp)
            print("saved", name)

    worker.close()
    cam.release()
    if gimbal:
        gimbal.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
