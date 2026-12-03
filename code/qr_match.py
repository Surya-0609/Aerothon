"""
Aerothan - match a QR code that has NO decodable value against a saved reference.

Method (module-grid matching):
  corners -> perspective warp -> sample centre of every module -> mask the fixed QR
  patterns -> Hamming match over 4 rotations x small shifts -> accept only with a
  margin over the 2nd-best candidate and a vote across frames.
"""
import cv2
import numpy as np
from collections import deque

# ------------------------------------------------------------------ config
N = 21             # modules per side of YOUR QR (21 = version 1, 25 = version 2). Count on a close photo.
C = 5              # canvas pixels per module
PAD = 5            # shift search +-PAD canvas pixels
ACCEPT = 0.90      # sim: look-alike wrong QR reached 0.83, true QR >= 0.90 down to ~40 px. TUNE on real frames.
MARGIN = 0.08      # best must beat the 2nd-best candidate by this much
VOTE_WINDOW, VOTE_NEED = 5, 3
MIN_FINDER = 0.85  # reference sanity check

FINDER = np.ones((7, 7), bool)
FINDER[1:6, 1:6] = False
FINDER[2:5, 2:5] = True


def build_mask(n=N):
    """True = data/ECC module that differs between QR codes. False = fixed pattern, ignored."""
    m = np.ones((n, n), bool)
    m[:8, :8] = m[:8, -8:] = m[-8:, :8] = False   # 3 finders + separators
    m[6, :] = m[:, 6] = False                     # timing patterns
    m[8, :9] = m[:9, 8] = False                   # format info (top-left)
    m[8, n - 8:] = m[n - 8:, 8] = False           # format info (top-right, bottom-left) + dark module
    if n >= 25:                                   # alignment pattern, versions 2-6 only
        m[n - 9:n - 4, n - 9:n - 4] = False
    return m


MASK = build_mask(N)


# ------------------------------------------------------------------ corners
def get_quad(frame, box, pad=10, up=3):
    """4 corners of the QR inside a YOLO box. detect() only localises, it does not need a successful decode."""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(frame.shape[1], x2 + pad), min(frame.shape[0], y2 + pad)
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    # 1. Try native crop first
    ok, pts = cv2.QRCodeDetector().detect(gray)
    if ok and pts is not None:
        quad = pts.reshape(4, 2)
    else:
        # 2. For distant/low-resolution crops, upscale and retry
        scale = up if max(gray.shape) < 250 else 1
        if scale > 1:
            big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            ok, pts = cv2.QRCodeDetector().detect(big)
            if ok and pts is not None:
                quad = pts.reshape(4, 2) / scale
            else:
                quad = None
        else:
            quad = None

    if quad is None:  # fallback: merge modules, take the biggest blob, fit a rotated rectangle
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mod = max(1.0, min(box[2] - box[0], box[3] - box[1]) / N)
        k = max(3, int(round(2.5 * mod)) | 1)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        quad = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
    return (quad + np.float32([x1, y1])).astype(np.float32)


def order_corners(pts):
    """Clockwise order at any heading (no mirrored warp). Rotation is handled later."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0).astype(np.float32)


# ------------------------------------------------------------------ grid
def warp(frame, quad):
    s = N * C
    dst = np.float32([[PAD, PAD], [PAD + s, PAD], [PAD + s, PAD + s], [PAD, PAD + s]])
    M = cv2.getPerspectiveTransform(order_corners(quad), dst)
    w = cv2.warpPerspective(frame, M, (s + 2 * PAD, s + 2 * PAD),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(w, cv2.COLOR_BGR2GRAY) if w.ndim == 3 else w


def otsu(g):
    return cv2.threshold(g[PAD:-PAD, PAD:-PAD], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]


def sample(g, thr, dx=0, dy=0):
    """Average only the centre 3x3 pixels of each module cell, then threshold. True = black."""
    s = g[PAD + dy: PAD + dy + N * C, PAD + dx: PAD + dx + N * C]
    cells = s.reshape(N, C, N, C)[:, 1:4, :, 1:4].mean(axis=(1, 3))
    return cells < thr


def finder_score(b):
    return ((b[:7, :7] == FINDER).mean() +
            (b[:7, -7:] == FINDER).mean() +
            (b[-7:, :7] == FINDER).mean()) / 3.0


# ------------------------------------------------------------------ reference
def reference_bits(frame, quad):
    """One shot -> module grid locked to canonical orientation (finders at TL, TR, BL)."""
    g = warp(frame, quad)
    thr = otsu(g)
    cands = [np.rot90(sample(g, thr, dx, dy), k)
             for dx in range(-2, 3) for dy in range(-2, 3) for k in range(4)]
    ref = max(cands, key=finder_score)
    if finder_score(ref) < MIN_FINDER:
        raise ValueError("Reference failed finder check: bad corners, blur, wrong N, or inverted QR")
    return ref


def build_reference(shots):
    """shots = [(frame, quad), ...] (3-5 close-range frames). Per-module majority vote."""
    return np.mean([reference_bits(f, q) for f, q in shots], axis=0) >= 0.5


# ------------------------------------------------------------------ matching
def match(ref_bits, frame, quad):
    """Best match fraction 0..1 over shifts and 4 rotations. Wrong QR ~0.5-0.6, same QR high."""
    g = warp(frame, quad)
    thr = otsu(g)
    # rotate reference + mask once (4x) instead of rotating every sample (121x4). Both sides MUST be
    # indexed with the SAME rotated mask: equivalent to ref_bits[MASK] == np.rot90(b, k)[MASK].
    refs = []
    for k in range(4):
        m = np.rot90(MASK, -k)
        refs.append((np.rot90(ref_bits, -k)[m], m))
    best = 0.0
    for dy in range(-PAD, PAD + 1):
        for dx in range(-PAD, PAD + 1):
            b = sample(g, thr, dx, dy)
            for ref_data, m in refs:
                best = max(best, float(np.mean(ref_data == b[m])))
    return best


class Verifier:
    """Per-frame decision: best candidate must pass ACCEPT, beat the 2nd by MARGIN, and win 3 of 5 frames."""

    def __init__(self, ref_bits):
        self.ref = ref_bits
        self.hist = deque(maxlen=VOTE_WINDOW)

    def update(self, frame, quads):
        scores = sorted(((match(self.ref, frame, q), i) for i, q in enumerate(quads)), reverse=True)
        ok = False
        if scores:
            best = scores[0][0]
            second = scores[1][0] if len(scores) > 1 else 0.0
            ok = best >= ACCEPT and (best - second) >= MARGIN
        self.hist.append(ok)
        confirmed = ok and sum(self.hist) >= VOTE_NEED   # current frame must pass too
        return confirmed, scores   # if confirmed, scores[0][1] = index of THIS frame's winning quad


def draw_quad(frame, quad, color=(0, 255, 0), thickness=2):
    """Debug: ALWAYS check the corners by eye before trusting any score."""
    out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    ordered = order_corners(quad).astype(np.int32)
    cv2.polylines(out, [ordered], True, color, thickness)
    for idx, pt in enumerate(ordered):
        cv2.circle(out, tuple(pt), 4, (0, 0, 255) if idx == 0 else (255, 0, 0), -1)
    return out


def draw_detection(frame, box, quad=None, score=None, label="", is_match=False):
    """Draw bounding box, quad polygon, corners, and match stats overlay."""
    out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    x1, y1, x2, y2 = [int(v) for v in box]
    
    # Bounding box
    box_color = (0, 220, 0) if is_match else (0, 140, 255)
    cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 2)
    
    # Quad corners
    if quad is not None:
        ordered = order_corners(quad).astype(np.int32)
        cv2.polylines(out, [ordered], True, (0, 255, 255), 2)
        for idx, pt in enumerate(ordered):
            cv2.circle(out, tuple(pt), 5, (0, 0, 255) if idx == 0 else (255, 100, 0), -1)
    
    # Overlay label
    info = []
    if label:
        info.append(label)
    if score is not None:
        status_text = "MATCH" if is_match else "NO MATCH"
        info.append(f"Score: {score:.2f} ({status_text})")
    
    text = " | ".join(info)
    if text:
        ty = max(25, y1 - 10)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), (20, 20, 20), -1)
        cv2.putText(out, text, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if is_match else (0, 200, 255), 2)
        
    return out


def run_pipeline(model_path="best_ncnn_model", test_dir="test image", output_dir="test_results", ref_image=None):
    """Run detection and matching using YOLO NCNN model on test images."""
    import os
    import glob
    from ultralytics import YOLO

    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading YOLO NCNN model from: {model_path}")
    model = YOLO(model_path)

    # Find test images
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    images = []
    for ext in extensions:
        images.extend(glob.glob(os.path.join(test_dir, ext)))
    images = sorted(images)

    if not images:
        print(f"No images found in {test_dir}!")
        return

    print(f"Found {len(images)} images in {test_dir}: {[os.path.basename(p) for p in images]}")

    # Determine reference image
    if ref_image is None or not os.path.exists(ref_image):
        ref_image = images[0]

    ref_name = os.path.basename(ref_image)
    print(f"\nBuilding reference QR template from: {ref_name}")
    ref_frame = cv2.imread(ref_image)
    ref_res = model(ref_frame, verbose=False)[0]
    
    if len(ref_res.boxes) == 0:
        raise RuntimeError(f"Could not detect any QR code in reference image {ref_image}!")
    
    ref_box = ref_res.boxes.xyxy.cpu().numpy()[0]
    ref_quad = get_quad(ref_frame, ref_box)
    if ref_quad is None:
        raise RuntimeError(f"Could not extract QR quad from reference image {ref_image}!")
    
    ref_bits = reference_bits(ref_frame, ref_quad)
    print(f"Reference QR template established! Finder pattern sanity check score: {finder_score(ref_bits):.3f}")

    verifier = Verifier(ref_bits)

    print("\n" + "=" * 80)
    print(f"{'Image':<25} | {'BBox [x1,y1,x2,y2]':<26} | {'Conf':<6} | {'Score':<6} | {'Status':<10}")
    print("=" * 80)

    for img_path in images:
        img_name = os.path.basename(img_path)
        frame = cv2.imread(img_path)
        res = model(frame, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        annotated = frame.copy()

        if len(boxes) == 0:
            print(f"{img_name:<25} | No QR detected             |  N/A   |  N/A   | REJECTED")
            cv2.imwrite(os.path.join(output_dir, f"result_{img_name}"), annotated)
            continue

        quads = []
        valid_boxes = []
        valid_confs = []

        for box, conf in zip(boxes, confs):
            quad = get_quad(frame, box)
            if quad is not None:
                quads.append(quad)
                valid_boxes.append(box)
                valid_confs.append(conf)

        if not quads:
            print(f"{img_name:<25} | Quad extraction failed    |  N/A   |  N/A   | REJECTED")
            cv2.imwrite(os.path.join(output_dir, f"result_{img_name}"), annotated)
            continue

        # Match quads against reference
        confirmed, scores = verifier.update(frame, quads)

        for score, idx in scores:
            box = valid_boxes[idx]
            conf = valid_confs[idx]
            quad = quads[idx]
            is_match = score >= ACCEPT
            status = "MATCH" if is_match else "DIFFERENT"

            box_str = f"[{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}]"
            print(f"{img_name:<25} | {box_str:<26} | {conf:.2f}   | {score:.3f}  | {status:<10}")

            annotated = draw_detection(annotated, box, quad=quad, score=score,
                                       label=f"Conf: {conf:.2f}", is_match=is_match)

        out_path = os.path.join(output_dir, f"result_{img_name}")
        cv2.imwrite(out_path, annotated)

    print("=" * 80)
    print(f"Results with visual overlays saved to: {os.path.abspath(output_dir)}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Aerothon QR Code Detection & Module Grid Matching")
    parser.add_argument("--model", default="best_ncnn_model", help="Path to NCNN model directory")
    parser.add_argument("--images", default="test image", help="Path to test images folder")
    parser.add_argument("--output", default="test_results", help="Directory to save annotated result images")
    parser.add_argument("--ref", default=None, help="Reference image path (defaults to first test image)")
    parser.add_argument("--camera", default=None, help="Camera index (e.g. 0) or RTSP URL / video file for live tracking")
    args = parser.parse_args()

    if args.camera is not None:
        from run_camera import run_camera
        run_camera(source=args.camera, model_path=args.model, ref_path=args.ref, output_dir=args.output)
    else:
        run_pipeline(model_path=args.model, test_dir=args.images, output_dir=args.output, ref_image=args.ref)

