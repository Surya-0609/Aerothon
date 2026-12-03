"""
Aerothon Live Camera Feed - QR Code Detection & Module Grid Matching
Uses the YOLO NCNN detector (`best_ncnn_model`) and the Aerothon module-grid matching pipeline.

Usage:
    # 1. Live webcam with on-the-fly reference capture (press 'c' to capture reference):
    python run_camera.py

    # 2. Live webcam with a pre-saved reference image:
    python run_camera.py --ref "test image/Untitled 1.png"

    # 3. Specific camera index or RTSP stream:
    python run_camera.py --source 0
    python run_camera.py --source "rtsp://192.168.144.25:8554/main.264"

Controls:
    [C] / [R] : Capture currently detected QR as the new reference template
    [S]       : Save current frame snapshot to screenshots/ folder
    [SPACE]   : Pause / unpause video feed
    [Q] / ESC : Exit
"""

import os
import sys
import time
import argparse
from datetime import datetime
import cv2
import numpy as np

import qr_match as Q
from ultralytics import YOLO


def open_video_source(source_str):
    """Open camera by index (e.g. 0) or RTSP / video file stream."""
    try:
        idx = int(source_str)
        # Try DirectShow on Windows for faster initialization, fallback to default
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        return cap
    except ValueError:
        return cv2.VideoCapture(source_str)


def draw_hud(frame, verifier, last_scores, fps, is_paused=False):
    """Draw status bar, crosshairs, and controls guide."""
    h, w = frame.shape[:2]
    cx_screen, cy_screen = w // 2, h // 2

    # Screen center crosshair
    cv2.line(frame, (cx_screen - 15, cy_screen), (cx_screen + 15, cy_screen), (100, 100, 100), 1)
    cv2.line(frame, (cx_screen, cy_screen - 15), (cx_screen, cy_screen + 15), (100, 100, 100), 1)

    # Top overlay bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, h - 35), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Top info: Reference status & FPS
    has_ref = verifier is not None and verifier.ref is not None
    if not has_ref:
        ref_text = "REF: NONE (Point at QR and press [C] to lock)"
        ref_color = (0, 180, 255)
    else:
        ref_text = f"REF: ACTIVE ({Q.N}x{Q.N} Grid)"
        ref_color = (0, 255, 0)

    cv2.putText(frame, ref_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ref_color, 2)
    fps_text = f"FPS: {fps:.1f}" + (" [PAUSED]" if is_paused else "")
    cv2.putText(frame, fps_text, (w - 180, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Bottom controls guide
    guide_text = "[C]: Lock Reference  |  [S]: Screenshot  |  [SPACE]: Pause  |  [Q]: Quit"
    cv2.putText(frame, guide_text, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

    return frame


def run_camera(source=0, model_path="best_ncnn_model", ref_path=None, output_dir="screenshots"):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("AEROTHON LIVE QR CAMERA TRACKER")
    print("=" * 70)
    print(f"Loading YOLO NCNN detector from: {model_path} ...")
    model = YOLO(model_path)
    print("YOLO NCNN detector loaded successfully.")

    # Reference setup
    ref_bits = None
    if ref_path and os.path.exists(ref_path):
        print(f"Loading reference template from: {ref_path}")
        ref_img = cv2.imread(ref_path)
        ref_res = model(ref_img, verbose=False)[0]
        if len(ref_res.boxes) > 0:
            box = ref_res.boxes.xyxy.cpu().numpy()[0]
            quad = Q.get_quad(ref_img, box)
            if quad is not None:
                ref_bits = Q.reference_bits(ref_img, quad)
                print(f"Reference template locked! Finder check: {Q.finder_score(ref_bits):.3f}")
        if ref_bits is None:
            print(f"[!] Warning: Could not extract reference QR from {ref_path}. You can lock it live with [C].")
    else:
        print("No pre-set reference provided. Point camera at target QR code and press [C] to lock reference.")

    verifier = Q.Verifier(ref_bits) if ref_bits is not None else None

    # Open video capture
    print(f"\nOpening camera / stream source: {source} ...")
    cap = open_video_source(source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        print("Check if the camera is in use by another app or try another index (e.g. --source 1).")
        return

    # Set preferred resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "Aerothon QR Detection & Matching (NCNN)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 640)

    print("\nLive feed running! Hotkeys:")
    print("  [C] / [R] : Capture currently detected QR as Reference Target")
    print("  [S]       : Save snapshot")
    print("  [SPACE]   : Pause / Resume")
    print("  [Q]       : Exit\n")

    t_prev = time.time()
    fps = 0.0
    paused = False
    last_frame = None

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[!] Failed to grab frame from video source. Retrying...")
                time.sleep(0.1)
                continue
            last_frame = frame.copy()
        else:
            frame = last_frame.copy()

        t_now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, t_now - t_prev)) if not paused else 0.0
        t_prev = t_now

        annotated = frame.copy()

        # 1. Run YOLO NCNN detection
        res = model(frame, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        quads = []
        valid_boxes = []
        valid_confs = []

        # 2. Extract precise quadrilaterals
        for box, conf in zip(boxes, confs):
            quad = Q.get_quad(frame, box)
            if quad is not None:
                quads.append(quad)
                valid_boxes.append(box)
                valid_confs.append(conf)

        confirmed = False
        scores = []

        # 3. Run Matching if reference is set
        if verifier is not None and verifier.ref is not None and len(quads) > 0:
            confirmed, scores = verifier.update(frame, quads)

        # 4. Draw detections & annotations
        if scores:
            for score, idx in scores:
                box = valid_boxes[idx]
                conf = valid_confs[idx]
                quad = quads[idx]
                is_match = score >= Q.ACCEPT

                # Visual overlay
                annotated = Q.draw_detection(
                    annotated, box, quad=quad, score=score,
                    label=f"Conf: {conf:.2f}", is_match=is_match
                )

                # If winning match, show tracking crosshair and offset
                if is_match and idx == scores[0][1]:
                    q_center = quad.mean(axis=0).astype(int)
                    h_f, w_f = frame.shape[:2]
                    dx = q_center[0] - (w_f // 2)
                    dy = q_center[1] - (h_f // 2)

                    # Target crosshair
                    cv2.circle(annotated, tuple(q_center), 8, (0, 255, 0), 2)
                    cv2.line(annotated, (q_center[0] - 12, q_center[1]), (q_center[0] + 12, q_center[1]), (0, 255, 0), 2)
                    cv2.line(annotated, (q_center[0], q_center[1] - 12), (q_center[0], q_center[1] + 12), (0, 255, 0), 2)

                    # Steering offset indicator
                    offset_text = f"Target: ({dx:+d}px, {dy:+d}px)" + (" [CONFIRMED]" if confirmed else "")
                    cv2.putText(annotated, offset_text, (q_center[0] + 15, q_center[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if confirmed else (0, 220, 220), 2)
        else:
            # If no reference yet, just show detected QR boxes
            for box, conf, quad in zip(valid_boxes, valid_confs, quads):
                annotated = Q.draw_detection(
                    annotated, box, quad=quad, score=None,
                    label=f"QR {conf:.2f}", is_match=False
                )

        # Draw HUD overlays
        annotated = draw_hud(annotated, verifier, scores, fps, is_paused=paused)

        cv2.imshow(window_name, annotated)
        key = cv2.waitKey(1) & 0xFF

        # Handle user hotkeys
        if key == ord('q') or key == 27:  # 'q' or ESC
            print("\nExiting live camera tracker.")
            break
        elif key in (ord('c'), ord('r')):  # Capture reference
            if len(quads) > 0:
                best_quad = quads[0]
                try:
                    ref_bits = Q.reference_bits(frame, best_quad)
                    verifier = Q.Verifier(ref_bits)
                    print(f"\n[+] NEW REFERENCE LOCKED! Finder sanity check score: {Q.finder_score(ref_bits):.3f}")
                except Exception as e:
                    print(f"\n[!] Failed to lock reference: {e}")
            else:
                print("\n[!] No QR code detected to lock as reference. Hold QR in view and try again.")
        elif key == ord('s'):  # Screenshot
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(output_dir, f"snap_{ts}.png")
            cv2.imwrite(snap_path, annotated)
            print(f"\n[+] Saved screenshot to: {snap_path}")
        elif key == ord(' '):  # Pause / resume
            paused = not paused
            print(f"\n{'[PAUSED]' if paused else '[RESUMED]'}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aerothon Live QR Detection & Matching Camera Feed")
    parser.add_argument("--source", default="1", help="Camera index (0, 1) or RTSP URL / video file path")
    parser.add_argument("--model", default="best_ncnn_model", help="Path to NCNN model directory")
    parser.add_argument("--ref", default=None, help="Path to reference QR image (optional, or press 'c' live)")
    parser.add_argument("--output", default="screenshots", help="Folder to save screenshots")
    args = parser.parse_args()

    run_camera(source=args.source, model_path=args.model, ref_path=args.ref, output_dir=args.output)
