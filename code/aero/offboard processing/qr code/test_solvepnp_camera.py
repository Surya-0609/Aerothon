#!/usr/bin/env python3
"""
test_solvepnp_camera.py  --  SAE AeroTHON 2026, Team VaanYukthi
Bench test of the QR position measurement with the REAL camera. NO DRONE: there is no MAVLink
connection and nothing is ever sent. The vision code is exactly the one qr_detect_align.py flies with:
YOLO box -> corners -> solvePnP (A8 mini calibration, qr_size_m) -> rotated by the gimbal pitch.

    python test_solvepnp_camera.py                          # SIYI A8 mini over RTSP, gimbal pointed down
    python test_solvepnp_camera.py --gimbal-pitch-deg 0     # camera looking forward, QR on a wall
    python test_solvepnp_camera.py --qr-size-m 0.34         # if your printed black pattern is not 40 cm
    python test_solvepnp_camera.py --camera test.mp4        # a recording instead of the live stream

On screen:
    camera  x / y / z     QR centre in the camera frame (x right, y down, z along the lens), metres
    drone   fwd / right / height   the same point in the drone frame (what the mission steers on)
    corners               detector = finder squares (accurate) | blob / box / opencv = fallbacks
    reproj                corner fit error in px (the mission rejects > 5 px)
    tilt                  angle between the QR and the image plane (0 = camera exactly facing the QR)
    jitter                standard deviation over the last 30 frames (how steady the reading is)

Keys:  SPACE = measure (average of the next --samples frames, printed and saved to the CSV)
       s = save snapshot      q / Esc = quit

Only the A8 mini calibration is available: with another camera (laptop webcam) the metres are WRONG.
"""
import argparse
import csv
import logging
import math
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

import qr_detect_align as qd   # also puts the green banner folder on sys.path (see qr_pnp_align.py)
from banner_detector import AMBER, GREEN, GREY, RED, WHITE, put
from camera_stream import CameraStream
from green_banner_align import set_gimbal_pitch
from qr_pnp_align import HM, fit_display

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_COLUMNS = ["t", "kind", "n", "corners", "yolo_conf", "qr_px", "x_m", "y_m", "z_m", "distance_m",
               "fwd_m", "right_m", "height_m", "tilt_deg", "reproj_px",
               "std_fwd_cm", "std_right_cm", "std_height_cm"]


def parse_args():
    d = qd.DetectConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=d.camera, help="RTSP URL, camera index or video file")
    ap.add_argument("--frame-width", type=int, default=d.frame_width, help="webcam only")
    ap.add_argument("--frame-height", type=int, default=d.frame_height, help="webcam only")
    ap.add_argument("--loop-video", action="store_true")
    ap.add_argument("--qr-size-m", type=float, default=d.qr_size_m,
                    help="outer edge of the black finder squares, NOT the white margin (default %(default)s)")
    ap.add_argument("--gimbal-pitch-deg", type=float, default=d.gimbal_pitch_deg,
                    help="-90 = straight down (default), 0 = forward")
    ap.add_argument("--set-gimbal", action=argparse.BooleanOptionalAction, default=True,
                    help="point the SIYI gimbal to --gimbal-pitch-deg at start (RTSP only)")
    ap.add_argument("--image-rotated-180", action="store_true")
    ap.add_argument("--model", default=d.model)
    ap.add_argument("--conf", type=float, default=d.conf)
    ap.add_argument("--calib", default=d.calib)
    ap.add_argument("--no-opencv-fallback", action="store_true")
    ap.add_argument("--samples", type=int, default=30, help="frames averaged per SPACE measurement")
    ap.add_argument("--display", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = never)")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    return ap.parse_args()


def make_config(a):
    cfg = qd.DetectConfig()
    for k in ("camera", "frame_width", "frame_height", "loop_video", "qr_size_m", "gimbal_pitch_deg",
              "set_gimbal", "image_rotated_180", "model", "conf", "calib"):
        setattr(cfg, k, getattr(a, k))
    cfg.opencv_fallback = not a.no_opencv_fallback
    cfg.confirm_results = 1                         # judge every frame on its own
    cfg.display = a.display
    if not os.path.exists(cfg.calib):
        sys.exit(f"[!] calibration file not found: {cfg.calib}")
    if not 0.05 <= cfg.qr_size_m <= 5.0:
        sys.exit(f"[!] qr_size_m {cfg.qr_size_m} outside 0.05..5 m")
    return cfg


def tilt_deg(rvec):
    """Angle between the QR normal and the optical axis (0 = the camera looks straight at the QR)."""
    R, _ = cv2.Rodrigues(rvec)
    return math.degrees(math.acos(min(1.0, abs(R[2, 2]))))


def reading(out):
    """Vision result -> dict of numbers for the screen and the CSV, or None."""
    p = out.pose
    if p is None:
        return None
    x, y, z = (float(v) for v in p["t"])
    best = out.res["cands"][0]
    return {"corners": best["src"], "yolo_conf": best["conf"], "qr_px": HM.quad_side(p["quad"]),
            "x_m": x, "y_m": y, "z_m": z, "distance_m": math.sqrt(x * x + y * y + z * z),
            "fwd_m": p["fwd"], "right_m": p["right"], "height_m": p["height"],
            "tilt_deg": tilt_deg(p["rvec"]), "reproj_px": p["reproj"]}


def draw(frame, out, r, K, dist, cfg, jitter, status, ms, cam_fps):
    img = frame.copy()
    cv2.drawMarker(img, (int(K[0, 2]), int(K[1, 2])), WHITE, cv2.MARKER_CROSS, 40, 2)
    for b in out.boxes:
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
    for cand in out.res.get("cands", []):
        cv2.polylines(img, [cand["quad"].astype(np.int32)], True, AMBER, 2)
    p = out.pose
    if p is not None:
        cv2.polylines(img, [p["quad"].astype(np.int32)], True, GREEN, 3)
        cv2.drawFrameAxes(img, K, dist, p["rvec"], p["tvec"], cfg.qr_size_m / 2, 3)
    if r is None:
        lines = [(f"no QR pose{(' - ' + out.note) if out.note else ''}", RED)]
    else:
        lines = [
            (f"camera  x {r['x_m']:+.3f}  y {r['y_m']:+.3f}  z {r['z_m']:.3f} m   distance {r['distance_m']:.3f} m", GREEN),
            (f"drone   fwd {r['fwd_m']:+.3f}  right {r['right_m']:+.3f}  height {r['height_m']:.3f} m"
             f"   (gimbal {cfg.gimbal_pitch_deg:g} deg)", GREEN),
            (f"corners {r['corners']}  YOLO {r['yolo_conf']:.2f}  QR {r['qr_px']:.0f} px  "
             f"reproj {r['reproj_px']:.2f} px  tilt {r['tilt_deg']:.0f} deg",
             GREEN if r["corners"] in ("detector", "opencv") else AMBER),
        ]
    hh, ww = frame.shape[:2]
    if any(b[0] < 3 or b[1] < 3 or b[2] > ww - 3 or b[3] > hh - 3 for b in out.boxes):
        lines.append(("QR touches the image edge - move it inward (cut-off QR = wrong or rejected pose)", RED))
    if jitter is not None:
        lines.append((f"jitter (last {len(jitter[3])}): fwd {jitter[0]:.1f}  right {jitter[1]:.1f}  "
                      f"height {jitter[2]:.1f} cm", WHITE))
    lines.append((f"vision {ms:.0f} ms   cam {cam_fps:.0f} fps   QR size {cfg.qr_size_m} m   "
                  f"SPACE measure  s snapshot  q quit", WHITE))
    if status:
        lines.append((status, AMBER))
    for i, (text, col) in enumerate(lines):
        put(img, text, (15, 32 + 30 * i), col, 0.65)
    return img


def summary(samples):
    keys = ("x_m", "y_m", "z_m", "distance_m", "fwd_m", "right_m", "height_m", "tilt_deg", "reproj_px")
    mean = {k: float(np.mean([s[k] for s in samples])) for k in keys}
    std = {k: float(np.std([s[k] for s in samples])) for k in keys}
    return mean, std


def main():
    a = parse_args()
    cfg = make_config(a)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("solvepnp_test")
    print("[i] NO DRONE: no MAVLink connection, nothing is sent.")

    set_gimbal_pitch(cfg, log)
    cam = CameraStream(cfg.camera, cfg.frame_width, cfg.frame_height, loop=cfg.loop_video)
    if not cam.wait_first_frame(30.0):
        sys.exit(f"[!] camera {cfg.camera!r}: no frame in 30 s ({cam.error})")
    vis = qd.DetectVision(cfg, cam, log)
    frame = cam.read()[0]
    h, w = frame.shape[:2]
    try:
        K = vis.pnp.K(w, h)
    except ValueError as exc:
        sys.exit(f"[!] {exc}")
    log.info(f"frame {w}x{h}, camera matrix fx {K[0, 0]:.0f} fy {K[1, 1]:.0f} cx {K[0, 2]:.0f} cy {K[1, 2]:.0f}")
    for d in (1.0, 2.0, 3.0, 5.0):
        log.info(f"  a {cfg.qr_size_m} m QR at {d:.0f} m should look {cfg.qr_size_m * K[0, 0] / d:.0f} px wide")
    if "rtsp" not in str(cfg.camera) and not os.path.isfile(str(cfg.camera)):
        log.warning("not the SIYI stream: the calibration is the A8 mini's, so the metres will be WRONG")

    os.makedirs(a.log_dir, exist_ok=True)
    csv_path = os.path.join(a.log_dir, time.strftime("solvepnp_test_%Y%m%d_%H%M%S.csv"))
    csv_f = open(csv_path, "w", newline="")
    wr = csv.writer(csv_f)
    wr.writerow(CSV_COLUMNS)

    recent = deque(maxlen=30)
    measuring, n_meas = None, 0
    last_ts, t_start, last_print = 0.0, time.time(), 0.0
    status, img = "", None
    try:
        while not a.duration or time.time() - t_start < a.duration:
            frame, ts = cam.read()
            if frame is None or ts == last_ts:
                if cam.eof:
                    break
                time.sleep(0.005)
                continue
            last_ts = ts
            t0 = time.perf_counter()
            out = vis._process(frame, ts)
            ms = 1000.0 * (time.perf_counter() - t0)
            r = reading(out)
            now = time.time() - t_start

            if r is not None:
                recent.append((r["fwd_m"], r["right_m"], r["height_m"]))
                wr.writerow([f"{now:.3f}", "frame", 1, r["corners"], f"{r['yolo_conf']:.2f}", f"{r['qr_px']:.1f}"]
                            + [f"{r[k]:.4f}" for k in CSV_COLUMNS[6:15]] + ["", "", ""])
            jitter = None
            if len(recent) >= 5:
                arr = np.array(recent)
                jitter = (*(100 * arr.std(axis=0)), recent)

            if measuring is not None:
                if r is not None:
                    measuring.append(r)
                status = f"MEASURING {len(measuring)}/{a.samples} - keep everything still"
                if len(measuring) >= a.samples:
                    n_meas += 1
                    mean, std = summary(measuring)
                    srcs = sorted(set(s["corners"] for s in measuring))
                    print(f"\n=== MEASUREMENT {n_meas} ({len(measuring)} frames, corners {'/'.join(srcs)}) ===")
                    print(f"  camera  x {mean['x_m']:+.3f}  y {mean['y_m']:+.3f}  z {mean['z_m']:.3f} m"
                          f"   distance {mean['distance_m']:.3f} m")
                    print(f"  drone   fwd {mean['fwd_m']:+.3f} (+-{100 * std['fwd_m']:.1f} cm)   "
                          f"right {mean['right_m']:+.3f} (+-{100 * std['right_m']:.1f} cm)   "
                          f"height {mean['height_m']:.3f} (+-{100 * std['height_m']:.1f} cm)")
                    print(f"  tilt {mean['tilt_deg']:.1f} deg   reproj {mean['reproj_px']:.2f} px")
                    wr.writerow([f"{now:.3f}", f"measure_{n_meas}", len(measuring), "/".join(srcs), "",
                                 f"{np.mean([s['qr_px'] for s in measuring]):.1f}"]
                                + [f"{mean[k]:.4f}" for k in CSV_COLUMNS[6:15]]
                                + [f"{100 * std[k]:.2f}" for k in ("fwd_m", "right_m", "height_m")])
                    csv_f.flush()
                    status = (f"measurement {n_meas}: fwd {mean['fwd_m']:+.3f}  right {mean['right_m']:+.3f}  "
                              f"height {mean['height_m']:.3f} m")
                    measuring = None

            if not a.display and time.time() - last_print >= 1.0:
                last_print = time.time()
                print(f"{now:6.1f} s  " + ("no QR pose " + out.note if r is None else
                      f"fwd {r['fwd_m']:+.3f}  right {r['right_m']:+.3f}  height {r['height_m']:.3f} m  "
                      f"{r['corners']}  QR {r['qr_px']:.0f} px  reproj {r['reproj_px']:.2f} px  "
                      f"vision {ms:.0f} ms"))

            if a.display:
                img = draw(frame, out, r, K, vis.pnp.dist, cfg, jitter, status, ms, cam.fps)
                cv2.imshow("solvePnP test", fit_display(img))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" ") and measuring is None:
                    measuring = []
                if key == ord("s"):
                    path = os.path.join(a.log_dir, time.strftime("solvepnp_snap_%Y%m%d_%H%M%S.jpg"))
                    cv2.imwrite(path, img)
                    print(f"[i] snapshot {path}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        csv_f.close()
        cv2.destroyAllWindows()
        print(f"[i] per-frame log: {csv_path}")


if __name__ == "__main__":
    main()
