import cv2
import numpy as np
from ultralytics import YOLO

# =====================================================================
# CONFIGURATION
# =====================================================================

# ── Changed: direct .pt file path ────────────────────────────────────
MODEL_PATH = r"C:\Users\jayas\OneDrive\Desktop\Drone\yolo26n.pt"
# ─────────────────────────────────────────────────────────────────────

CAMERA_INDEX   = 1
FRAME_WIDTH    = 640
FRAME_HEIGHT   = 480
CONF_THRESHOLD = 0.35

MIN_RANSAC_INLIERS = 16
RATIO_THRESH       = 0.80
CANONICAL_SIZE     = 220

MIN_SHARPNESS   = 85.0
AUTO_LOCK_FRAMES = 15

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


# =====================================================================
# HELPERS  (unchanged from original)
# =====================================================================

def preprocess_glare(gray_img):
    return clahe.apply(gray_img)


def calculate_sharpness(gray_patch):
    return cv2.Laplacian(gray_patch, cv2.CV_64F).var()


def order_corners_polar(pts):
    pts    = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts_sorted = pts[np.argsort(angles)]
    tl_idx     = np.argmin(pts_sorted.sum(axis=1))
    return np.roll(pts_sorted, -tl_idx, axis=0).astype(np.float32)


def extract_rectified_patch(gray_frame, box, size=CANONICAL_SIZE):
    x1, y1, x2, y2 = [int(v) for v in box]
    pad = 10
    x1  = max(0, x1 - pad)
    y1  = max(0, y1 - pad)
    x2  = min(gray_frame.shape[1], x2 + pad)
    y2  = min(gray_frame.shape[0], y2 + pad)

    crop = gray_frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
        return None, (x1, y1, x2, y2)

    src_quad = None

    # Step 1 — native QR detector for exact corner points
    qr_detector = cv2.QRCodeDetector()
    ok, pts     = qr_detector.detect(crop)
    if ok and pts is not None:
        src_quad = order_corners_polar(pts.reshape(4, 2))

    # Step 2 — adaptive contour fallback
    if src_quad is None:
        thresh = cv2.adaptiveThreshold(
            crop, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 3
        )
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) > 0.15 * (crop.shape[0] * crop.shape[1]):
                rect     = cv2.minAreaRect(c)
                src_quad = order_corners_polar(cv2.boxPoints(rect))

    # Step 3 — axis-aligned fallback
    if src_quad is None:
        h, w     = crop.shape[:2]
        src_quad = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])

    dst_quad = np.float32([
        [0,        0       ],
        [size - 1, 0       ],
        [size - 1, size - 1],
        [0,        size - 1]
    ])

    M      = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped = cv2.warpPerspective(crop, M, (size, size), flags=cv2.INTER_LINEAR)
    return warped, (x1, y1, x2, y2)


# =====================================================================
# MAIN
# =====================================================================

def main():
    print(f"[INFO] Loading YOLO model: {MODEL_PATH}")

    # ── Changed: load .pt directly, no task= argument needed for .pt ──
    model = YOLO(MODEL_PATH)
    # ──────────────────────────────────────────────────────────────────

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Feature detector
    if hasattr(cv2, "SIFT_create"):
        print("[INFO] Using SIFT Feature Detector")
        detector = cv2.SIFT_create(
            nfeatures=600, contrastThreshold=0.03, edgeThreshold=10
        )
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        print("[INFO] Using ORB Feature Detector (SIFT unavailable)")
        detector = cv2.ORB_create(
            nfeatures=1500, scaleFactor=1.15, nlevels=8,
            edgeThreshold=12, patchSize=31, fastThreshold=8
        )
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    target_des     = None
    target_kp      = None
    target_preview = None
    stable_counter = 0

    print("\n=======================================================")
    print(" AEROTHON AUTONOMOUS QR TARGET REGISTRATION & TRACKER  ")
    print("=======================================================")
    print("[*] Show your TARGET QR to auto-register it.")
    print("[*] Press 'r' to reset and register a new target.")
    print("[*] Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed — retrying ...")
            continue

        gray_frame    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced_gray = preprocess_glare(gray_frame)

        # ── Changed: .pt inference uses device="cpu" explicitly on laptop
        #    to avoid CUDA errors if GPU drivers mismatch.
        #    Remove device="cpu" if you have a working CUDA setup.
        results = model(frame, conf=CONF_THRESHOLD, verbose=False, device="cpu")[0]
        display = frame.copy()

        detected_quads = []
        for b in results.boxes.xyxy.cpu().numpy():
            warped_patch, coords = extract_rectified_patch(enhanced_gray, b)
            if warped_patch is None:
                continue
            sharpness = calculate_sharpness(warped_patch)
            detected_quads.append((warped_patch, coords, sharpness))

        # -----------------------------------------------------------------
        # PHASE 1 — AUTO REGISTRATION
        # -----------------------------------------------------------------
        if target_des is None:
            if detected_quads:
                best_patch, (x1, y1, x2, y2), sharpness = max(
                    detected_quads, key=lambda item: item[2]
                )

                if sharpness >= MIN_SHARPNESS:
                    stable_counter += 1
                    pct = int((stable_counter / AUTO_LOCK_FRAMES) * 100)
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(
                        display, f"AUTO-LOCKING: {pct}%",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                    )

                    if stable_counter >= AUTO_LOCK_FRAMES:
                        kp, des = detector.detectAndCompute(best_patch, None)
                        if des is not None and len(kp) >= 30:
                            target_kp      = kp
                            target_des     = des
                            target_preview = cv2.resize(best_patch, (110, 110))
                            cv2.imwrite("auto_target_ref.png", best_patch)
                            print(
                                f"\n[AUTO-LOCKED] Target registered! "
                                f"Keypoints: {len(kp)}  Sharpness: {int(sharpness)}"
                            )
                        else:
                            # Not enough keypoints — restart count
                            stable_counter = 0
                            print("[WARN] Not enough keypoints after lock — retrying.")
                else:
                    stable_counter = max(0, stable_counter - 1)
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 140, 255), 2)
                    cv2.putText(
                        display, "MOTION BLUR - HOLD STEADY",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2
                    )
            else:
                stable_counter = 0

        # -----------------------------------------------------------------
        # PHASE 2 — MATCHING
        # -----------------------------------------------------------------
        else:
            for warped_patch, (x1, y1, x2, y2), _ in detected_quads:
                kp, des   = detector.detectAndCompute(warped_patch, None)
                is_target = False
                inliers   = 0

                if des is not None and len(des) >= 15:
                    try:
                        raw_matches = matcher.knnMatch(target_des, des, k=2)
                    except cv2.error:
                        raw_matches = []

                    good = [
                        m for m, n in raw_matches
                        if m.distance < RATIO_THRESH * n.distance
                    ]

                    if len(good) >= 8:
                        src_pts = np.float32(
                            [target_kp[m.queryIdx].pt for m in good]
                        ).reshape(-1, 1, 2)
                        dst_pts = np.float32(
                            [kp[m.trainIdx].pt for m in good]
                        ).reshape(-1, 1, 2)

                        _, mask = cv2.findHomography(
                            src_pts, dst_pts, cv2.RANSAC, 5.0
                        )
                        if mask is not None:
                            inliers   = int(np.sum(mask))
                            is_target = inliers >= MIN_RANSAC_INLIERS

                color = (0, 255, 0) if is_target else (0, 0, 255)
                label = (
                    f"CORRECT TARGET ({inliers})"
                    if is_target
                    else f"WRONG QR ({inliers})"
                )
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 3 if is_target else 2)
                cv2.putText(
                    display, label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

        # HUD — target thumbnail at bottom-right (avoids covering live detections)
        if target_preview is not None:
            h_d, w_d = display.shape[:2]
            display[h_d-120:h_d-10, w_d-120:w_d-10] = (
                cv2.cvtColor(target_preview, cv2.COLOR_GRAY2BGR)
            )
            cv2.rectangle(display, (w_d-120, h_d-120), (w_d-10, h_d-10), (0, 255, 0), 2)
            cv2.putText(
                display, "TARGET REF",
                (w_d-115, h_d-105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
            )

        cv2.imshow("Autonomous QR Target Matcher", display)
        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break
        elif k in (ord("r"), ord("R")):
            target_des     = None
            target_kp      = None
            target_preview = None
            stable_counter = 0
            print("\n[RESET] Target cleared. Present new target QR.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
