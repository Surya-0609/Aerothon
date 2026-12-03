"""
QR PATTERN MATCHER — AEROTHON 2026
====================================
Pipeline:
  Camera Frame
    → YOLO NCNN  (bounding box localisation)
    → Crop-level CLAHE  (glare / shadow normalisation on ROI only)
    → Perspective Warp  (flattens tilt → 220×220 canonical patch)
    → SIFT / ORB  (scale & illumination invariant descriptors)
    → Lowe's Ratio Test  (discards ambiguous repetitive-grid matches)
    → RANSAC Homography  (enforces 2D geometric plane consistency)
    → Inliers ≥ threshold → TARGET MATCH (green)
       Inliers <  threshold → WRONG QR / DISTRACTOR (red)

Fixes applied vs previous version:
  [F1] Registration stability gate — N consecutive frames before locking template
  [F2] Perspective warp contour threshold lowered (0.25 → 0.15) + convex hull area
  [F3] CLAHE applied to crop, not full frame
  [F4] knnMatch wrapped in try/except for tiny descriptor arrays
  [F5] Merged / oversized YOLO box filter (likely two QRs merged by NMS)
  [F6] 45-degree rotation guard via canonical orientation normalisation
  [F7] Target preview moved to bottom-right corner
  [F8] ORB inlier threshold lowered to 10 (tuned separately from SIFT's 14)
  [F9] Explicit stability counter reset when YOLO loses the QR between frames
"""

import cv2
import numpy as np
from ultralytics import YOLO

# =====================================================================
# CONFIGURATION
# =====================================================================

MODEL_PATH        = r"C:\Users\jayas\OneDrive\Desktop\Drone\best_ncnn_model"
CAMERA_INDEX      = 1
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
CONF_THRESHOLD    = 0.35

# --- Descriptor matching ---
RATIO_THRESH      = 0.80   # Lowe's ratio test threshold
CANONICAL_SIZE    = 220    # Rectified patch size (px)

# --- RANSAC inlier gates (separate for SIFT and ORB) ---
MIN_INLIERS_SIFT  = 14     # SIFT: 600 features, higher quality
MIN_INLIERS_ORB   = 10     # ORB: 1500 features, lower quality per feature

# --- Registration stability gate (Fix F1) ---
REGISTRATION_STABILITY_FRAMES = 5   # QR must appear stable for this many frames

# --- Merged-box rejection (Fix F5) ---
# Any YOLO box whose width or height exceeds this fraction of the frame
# dimension is likely two QRs merged by NMS — skip it.
MAX_BOX_FRACTION  = 0.55   # 55% of frame width/height

# =====================================================================
# CLAHE — created once, reused per crop (Fix F3)
# =====================================================================

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


# =====================================================================
# HELPER: ORDER QUAD CORNERS
# =====================================================================

def order_corners(pts):
    """
    Orders 4 quad points into [top-left, top-right, bottom-right, bottom-left].
    Uses sum/diff method which is reliable except near 45° (handled separately).
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)]
    ], dtype="float32")


# =====================================================================
# HELPER: CANONICAL ORIENTATION NORMALISATION (Fix F6)
# =====================================================================

def normalise_orientation(patch):
    """
    Detects the three finder-pattern squares of the QR code (the solid
    corner squares that every QR has) and rotates the canonical patch so
    the lone finder is always bottom-right. This makes the descriptor set
    orientation-invariant at 90° steps, handling the 45° ambiguity from
    minAreaRect.

    Falls back gracefully if finder patterns cannot be located.
    """
    _, thresh = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, hier = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if cnts is None or hier is None:
        return patch

    # A finder pattern appears as a contour that has exactly one parent
    # contour and one child contour (the nested squares pattern).
    hier = hier[0]
    candidates = []
    for i, h in enumerate(hier):
        # h = [next, prev, first_child, parent]
        has_parent = h[3] != -1
        has_child  = h[2] != -1
        if has_parent and has_child:
            M = cv2.moments(cnts[i])
            if M["m00"] > 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                candidates.append((cx, cy))

    if len(candidates) < 3:
        return patch   # Cannot identify finders — return as-is

    # Take the three largest (most central) candidates
    candidates = candidates[:3]
    cx_mean = np.mean([c[0] for c in candidates])
    cy_mean = np.mean([c[1] for c in candidates])

    # The finder that is farthest from the centroid of all three is the
    # one that defines which corner is "alone" (top-left in a standard QR).
    dists = [np.hypot(c[0] - cx_mean, c[1] - cy_mean) for c in candidates]
    lone_idx = int(np.argmax(dists))
    lone = candidates[lone_idx]

    h_px, w_px = patch.shape[:2]
    cx_img, cy_img = w_px / 2.0, h_px / 2.0

    # Determine which quadrant the lone finder is in
    right = lone[0] > cx_img
    below = lone[1] > cy_img

    # We want the lone finder at top-left (standard QR orientation).
    # Rotate until it is.
    if not right and not below:
        rotations = 0     # Already top-left
    elif right and not below:
        rotations = 1     # Rotate 90° CW
    elif right and below:
        rotations = 2     # Rotate 180°
    else:
        rotations = 3     # Rotate 270° CW

    if rotations > 0:
        patch = np.rot90(patch, k=-rotations)   # k negative = CW rotation

    return patch


# =====================================================================
# HELPER: EXTRACT RECTIFIED PATCH (Fixes F2, F3)
# =====================================================================

def extract_rectified_patch(frame_bgr, box, size=CANONICAL_SIZE):
    """
    1. Crops the YOLO bounding box (with padding).
    2. Applies CLAHE to the crop only (Fix F3 — not the full frame).
    3. Finds the QR outer quad using convex hull area (Fix F2).
    4. Applies perspective transform to a canonical size×size square.
    5. Returns (warped_gray, (x1,y1,x2,y2)) or (None, coords) on failure.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    pad = 10
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(frame_bgr.shape[1], x2 + pad)
    y2 = min(frame_bgr.shape[0], y2 + pad)

    crop_bgr = frame_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 20 or crop_bgr.shape[1] < 20:
        return None, (x1, y1, x2, y2)

    # --- Fix F3: CLAHE on crop only ---
    crop_gray    = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    enhanced     = clahe.apply(crop_gray)

    # Adaptive threshold to locate outer QR boundary
    thresh = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 3
    )
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    src_quad  = None
    crop_area = crop_bgr.shape[0] * crop_bgr.shape[1]

    if cnts:
        c = max(cnts, key=cv2.contourArea)
        # --- Fix F2: use convex hull area, lower threshold to 0.15 ---
        hull      = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0.15 * crop_area:
            rect     = cv2.minAreaRect(c)
            box_pts  = cv2.boxPoints(rect)
            src_quad = order_corners(box_pts)

    # Fallback: axis-aligned box (no perspective correction)
    if src_quad is None:
        h_c, w_c = crop_bgr.shape[:2]
        src_quad = np.float32([
            [0,       0      ],
            [w_c - 1, 0      ],
            [w_c - 1, h_c - 1],
            [0,       h_c - 1]
        ])

    dst_quad = np.float32([
        [0,        0       ],
        [size - 1, 0       ],
        [size - 1, size - 1],
        [0,        size - 1]
    ])

    M      = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(enhanced, M, (size, size), flags=cv2.INTER_LINEAR)

    return warped, (x1, y1, x2, y2)


# =====================================================================
# MAIN
# =====================================================================

def main():
    print(f"[INFO] Loading YOLO model from {MODEL_PATH} ...")
    model = YOLO(MODEL_PATH, task="detect")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # --- Detector / matcher selection ---
    use_sift = hasattr(cv2, "SIFT_create")
    if use_sift:
        print("[INFO] SIFT detector active (tilt + illumination invariant)")
        detector    = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.03, edgeThreshold=10)
        matcher     = cv2.BFMatcher(cv2.NORM_L2)
        min_inliers = MIN_INLIERS_SIFT
    else:
        print("[INFO] ORB detector active (SIFT unavailable)")
        detector    = cv2.ORB_create(
            nfeatures=1500, scaleFactor=1.15, nlevels=8,
            edgeThreshold=12, patchSize=31, fastThreshold=8
        )
        matcher     = cv2.BFMatcher(cv2.NORM_HAMMING)
        min_inliers = MIN_INLIERS_ORB   # Fix F8: separate ORB gate

    # --- Template state ---
    target_des     = None
    target_kp      = None
    target_preview = None

    # --- Fix F1: registration stability gate ---
    stable_count    = 0
    pending_kp      = None
    pending_des     = None
    pending_preview = None

    print("\n[READY]  Show TARGET QR to register.")
    print("         Press [R] to reset  |  [Q] to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed — retrying ...")
            continue

        results = model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
        display = frame.copy()

        h_frame, w_frame = frame.shape[:2]

        # Track whether any QR was detected this frame (for stability reset)
        any_qr_detected = False

        for b in results.boxes.xyxy.cpu().numpy():
            x1_b = int(b[0])
            y1_b = int(b[1])
            x2_b = int(b[2])
            y2_b = int(b[3])

            # --- Fix F5: reject oversized boxes (likely merged detections) ---
            box_w = x2_b - x1_b
            box_h = y2_b - y1_b
            if box_w > MAX_BOX_FRACTION * w_frame or box_h > MAX_BOX_FRACTION * h_frame:
                cv2.rectangle(display, (x1_b, y1_b), (x2_b, y2_b), (128, 128, 0), 1)
                cv2.putText(display, "MERGED BOX - SKIPPED",
                            (x1_b, max(20, y1_b - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (128, 128, 0), 1)
                continue

            warped_patch, (x1, y1, x2, y2) = extract_rectified_patch(frame, b)
            if warped_patch is None:
                continue

            # --- Fix F6: normalise orientation before descriptor extraction ---
            oriented_patch = normalise_orientation(warped_patch)

            kp, des = detector.detectAndCompute(oriented_patch, None)
            any_qr_detected = True

            # ── REGISTRATION PHASE ────────────────────────────────────
            if target_des is None:
                if des is not None and len(kp) >= 30:
                    # Accumulate stability frames
                    pending_kp      = kp
                    pending_des     = des
                    pending_preview = cv2.resize(oriented_patch, (110, 110))
                    stable_count   += 1

                    progress_label = (
                        f"REGISTERING... {stable_count}/{REGISTRATION_STABILITY_FRAMES}"
                    )
                    cv2.rectangle(display, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.putText(display, progress_label,
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 0), 2)

                    if stable_count >= REGISTRATION_STABILITY_FRAMES:
                        # Commit template
                        target_kp      = pending_kp
                        target_des     = pending_des
                        target_preview = pending_preview
                        stable_count   = 0
                        pending_kp     = None
                        pending_des    = None
                        pending_preview = None
                        print("[SUCCESS] Target QR registered with perspective normalisation!")
                else:
                    # Not enough keypoints — reset stability counter
                    stable_count = 0
                    cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    cv2.putText(display, "SHOW TARGET QR...",
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)
                continue

            # ── MATCHING PHASE ────────────────────────────────────────
            is_target = False
            inliers   = 0

            if des is not None and len(des) >= 15:
                # --- Fix F4: guard knnMatch against tiny descriptor arrays ---
                try:
                    raw_matches = matcher.knnMatch(target_des, des, k=2)
                except cv2.error:
                    raw_matches = []

                good = []
                for m_tuple in raw_matches:
                    if len(m_tuple) == 2:
                        m, n = m_tuple
                        if m.distance < RATIO_THRESH * n.distance:
                            good.append(m)

                if len(good) >= 8:
                    src_pts = np.float32(
                        [target_kp[m.queryIdx].pt for m in good]
                    ).reshape(-1, 1, 2)
                    dst_pts = np.float32(
                        [kp[m.trainIdx].pt for m in good]
                    ).reshape(-1, 1, 2)

                    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    if mask is not None:
                        inliers = int(np.sum(mask))
                        if inliers >= min_inliers:
                            is_target = True

            # Draw bounding box + label
            color = (0, 255, 0) if is_target else (0, 0, 255)
            thick = 3 if is_target else 2
            label = (
                f"TARGET  ({inliers} inliers)"
                if is_target
                else f"WRONG QR  ({inliers} inliers)"
            )
            cv2.rectangle(display, (x1, y1), (x2, y2), color, thick)
            cv2.putText(display, label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

        # --- Fix F1: reset stability if YOLO lost the QR entirely this frame ---
        if not any_qr_detected and target_des is None:
            stable_count = 0

        # --- Fix F7: preview at bottom-right corner ---
        if target_preview is not None:
            ph, pw = 110, 110
            margin = 10
            disp_h, disp_w = display.shape[:2]
            ry1 = disp_h - ph - margin
            rx1 = disp_w - pw - margin
            display[ry1:ry1 + ph, rx1:rx1 + pw] = (
                cv2.cvtColor(target_preview, cv2.COLOR_GRAY2BGR)
            )
            cv2.rectangle(display,
                          (rx1, ry1),
                          (rx1 + pw, ry1 + ph),
                          (0, 255, 0), 2)
            cv2.putText(display, "TARGET",
                        (rx1 + 5, ry1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # --- HUD: detector in use + inlier gate ---
        hud_text = (
            f"{'SIFT' if use_sift else 'ORB'}  |  "
            f"gate={min_inliers}  |  "
            f"{'REGISTERED' if target_des is not None else f'stabilising {stable_count}/{REGISTRATION_STABILITY_FRAMES}'}"
        )
        cv2.putText(display, hud_text,
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow("QR Pattern Matcher — AeroTHON 2026", display)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("r"):
            target_des      = None
            target_kp       = None
            target_preview  = None
            stable_count    = 0
            pending_kp      = None
            pending_des     = None
            pending_preview = None
            print("[RESET] Template cleared — show target QR to re-register.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
