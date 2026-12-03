#!/usr/bin/env python3
"""
test_match_drop.py  --  SAE AeroTHON 2026, Team VaanYukthi
Bench test of "same QR -> centred -> release the payload". THE DRONE DOES NOT MOVE: nothing is armed,
no mode is changed, only the spool servo is commanded (MAV_CMD_DO_SET_SERVO), exactly as
final_qr_mission.py does it. Matching, solvePnP and spool code are the mission's own; you move the QR.

    REGISTER  show the reference QR to the camera until 8 sharp views are collected (saved in logs/)
    CLEAR     take the reference out of view: matching starts after 1 s with no QR in view
    MATCH     show any QR: the module grid is compared with the reference
                 same QR      -> ALIGN
                 different QR -> nothing happens (score shown on screen)
    ALIGN     move the QR onto the black cross: within align_radius_m (15 cm) for align_results (10)
              frames in a row, as the mission
    HOVER     hold it there hover_s (3 s); moving it > realign_radius_m (40 cm) away -> ALIGN again
    DROP      spool: lower -> settle -> retract  (payload released)
    DONE      r = register a new QR   m = match again   q = quit
    QR lost (5 frames) during ALIGN / HOVER -> MATCH: it must be confirmed as the same QR again.

    python test_match_drop.py --gimbal-pitch-deg 0     # camera forward, QR held by hand, real spool
    python test_match_drop.py --gimbal-pitch-deg 0 --dry-run          # spool commands only printed
    python test_match_drop.py --gimbal-pitch-deg 0 --lower-time-s 3 --raise-time-s 3 --settle-s 1

Camera forward: the maths is the mission's looking-down maths, so UP in the image = ahead of the drone,
RIGHT = right, and the distance to the QR plays the altitude. --qr-size-m must be the real black-square
size, or the centimetres are wrong. Without --gimbal-pitch-deg the gimbal is left where it is.
Refuses to start if the drone is armed. q / Esc / Ctrl-C: spool to neutral at once.
"""
import argparse
import logging
import math
import os
import sys
import time
from dataclasses import replace

import cv2
import numpy as np

import final_qr_mission as fm               # imports qr_pnp_align first: puts this folder on sys.path
from banner_detector import AMBER, GREEN, GREY, RED, WHITE, put
from camera_stream import CAMERA_SOURCE, CameraStream
from green_banner_align import set_gimbal_pitch
from qr_pnp_align import HM, RawRecorder, fit_display
from spool_servo import LOWER_TIME_S, PWM_NEUTRAL, RAISE_TIME_S, SERVO_NUM, SETTLE_S, SpoolError, SpoolServo

REGISTER, CLEAR, MATCH, DROP, DONE = "REGISTER", "CLEAR", "MATCH", "DROP", "DONE"
ALIGN, HOVER = "ALIGN", "HOVER"
WINDOW = "test_match_drop"
BLACK = (0, 0, 0)
CROSS_PX, CROSS_TH = 90, 5  # centre cross: the point the QR is aligned to (before fit_display shrinks it)
CLEAR_S = 1.0              # after registering: no QR in view this long before matching starts
                            # (else the reference itself, still in front of the camera, releases the payload)


class BenchTest:
    def __init__(self, cfg, cam, spool, log, display=True, vision=None):
        self.cfg, self.cam, self.spool, self.log, self.display = cfg, cam, spool, log, display
        self.vision = vision or fm.FinalVision(cfg, cam, log)
        self.vision.cam = cam
        self.state = "START"
        self.out = None
        self.drops = 0
        self.clear_t = None                         # since when no QR is in view (CLEAR)
        self.state_t0 = time.time()
        self.est = None                             # smoothed (fwd, right) of the QR, m - as the mission
        self.misses = 0
        self.aligned_count = 0
        self.rec_path, self.writer, self._rec_t = None, None, 0.0    # overlay video (set rec_path to record)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.log.info(f"overlay video saved: {self.rec_path}")

    def set_state(self, new, reason):
        self.log.info(f"{self.state} -> {new}: {reason}")
        self.state, self.state_t0 = new, time.time()
        if new in (REGISTER, MATCH):
            self.vision.set_mode(new.lower())
            self.est, self.misses = None, 0
        elif new in (CLEAR, DONE):
            self.vision.set_mode("idle")
            self.clear_t = None
        elif new == ALIGN:
            self.aligned_count = 0

    def track(self, out):
        """Smoothed QR position from the newest pose (the mission's update_track, without the height check:
        the distance to a hand-held QR is not the drone's altitude)."""
        p = out.pose
        if p is None:
            self.misses += 1
            return
        a = self.cfg.ema_alpha
        if self.est is None or self.misses >= self.cfg.lost_results:
            self.est = [p["fwd"], p["right"]]
        else:
            self.est = [a * p["fwd"] + (1 - a) * self.est[0], a * p["right"] + (1 - a) * self.est[1]]
        self.misses = 0

    def err(self):
        return math.hypot(*self.est)

    def save(self, kind, frame):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.cfg.log_dir, f"{kind}_{stamp}.jpg")
        cv2.imwrite(path, frame)
        return path

    # ------------------------------------------------------------ main loop
    def run(self, duration=0.0):
        self.vision.start()
        self.set_state(REGISTER, "show the REFERENCE QR to the camera")
        t0, last_seq = time.time(), 0
        while not duration or time.time() - t0 < duration:
            self.spool.pump()                       # keep the MAVLink link drained, GCS heartbeat
            if self.vision.error:
                raise RuntimeError(f"vision stopped: {self.vision.error}")
            out = self.vision.latest()
            if out is not None and out.seq != last_seq:
                last_seq, self.out = out.seq, out
                self.step(out)
            if self.display and self.out is not None:
                self.show()
                if self.keys():
                    return
            else:
                time.sleep(0.01)

    def step(self, out):
        v = self.vision
        if self.state == REGISTER and v.ref is not None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.cfg.log_dir, f"reference_{stamp}.npz")
            v.ref.save(path)
            cv2.imwrite(os.path.join(self.cfg.log_dir, f"reference_{stamp}.jpg"), v.ref_frame)
            self.set_state(CLEAR, f"reference registered ({v.ref.n}x{v.ref.n} modules, saved {path}) - "
                                  f"take it out of view")
        elif self.state == CLEAR:
            if len(out.boxes):
                self.clear_t = None
            elif self.clear_t is None:
                self.clear_t = time.time()
            elif time.time() - self.clear_t >= CLEAR_S:
                self.set_state(MATCH, "now show a QR: the same one releases the payload")
        elif self.state == MATCH and out.res.get("confirmed"):
            grid = out.res["cands"][0]["grid"]
            path = self.save("match", out.frame)
            self.track(out)
            self.set_state(ALIGN, f"SAME QR (grid {grid:.2f}, snapshot {path}) - move it onto the black cross")
        elif self.state in (ALIGN, HOVER):
            c = self.cfg
            self.track(out)
            if self.misses >= c.lost_results:
                self.set_state(MATCH, f"QR lost during {self.state} - show it again (it is re-checked)")
                return
            if self.misses:
                return
            e = self.err()
            if self.state == ALIGN:
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
                if self.aligned_count >= c.align_results:
                    self.set_state(HOVER, f"within {c.align_radius_m} m for {self.aligned_count} frames "
                                          f"(error {e:.2f} m) - hold it there {c.hover_s} s")
            elif e > c.realign_radius_m:
                self.set_state(ALIGN, f"error {e:.2f} m > {c.realign_radius_m} m - re-align")
            elif time.time() - self.state_t0 >= c.hover_s:
                path = self.save("aligned", out.frame)
                self.set_state(DROP, f"held {c.hover_s} s over the QR (error {e:.2f} m) - releasing the payload "
                                     f"(snapshot {path})")
                self.spool.deliver(tick=self.tick)
                self.drops += 1
                self.set_state(DONE, "payload released, rope retracted - r = register new, m = match again, "
                                     "q = quit")

    def tick(self):
        """While the spool runs: keep the picture live (and q / Esc / Ctrl-C stop the spool)."""
        out = self.vision.latest()
        if out is not None:
            self.out = out
        if self.display and self.out is not None:
            self.show()
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                raise KeyboardInterrupt("q pressed")

    def keys(self):
        """True = quit."""
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            return True
        if k == ord("r"):
            self.set_state(REGISTER, "register a new reference: show the QR")
        elif k == ord("m") and self.vision.ref is not None and self.state == DONE:
            self.set_state(CLEAR, "match again against the same reference: take the QR out of view")
        return False

    # ------------------------------------------------------------ display
    def show(self):
        o, v, c = self.out, self.vision, self.cfg
        img = o.frame.copy()
        cross = None
        if o.K is not None:                         # principal point = where the QR has to be centred
            cross = (int(o.K[0, 2]), int(o.K[1, 2]))
            cv2.drawMarker(img, cross, BLACK, cv2.MARKER_CROSS, CROSS_PX, CROSS_TH)
        p = o.pose
        if self.state in (ALIGN, HOVER) and p is not None and cross is not None:
            qc = tuple(int(x) for x in p["quad"].mean(axis=0))
            cv2.arrowedLine(img, qc, cross, GREEN if self.state == HOVER else AMBER, 3, tipLength=0.08)
        for b in o.boxes:
            x1, y1, x2, y2 = [int(x) for x in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), GREY, 1)
        cands = o.res.get("cands", [])
        for i, cand in enumerate(cands):
            same = i == 0 and o.res.get("confirmed")
            col = GREEN if same else (AMBER if cand["grid"] >= HM.ACCEPT else RED)
            q = cand["quad"].astype(np.int32)
            cv2.polylines(img, [q], True, col, 3)
            veto = "  SIFT veto" if cand.get("vetoed") else ""
            put(img, f"grid {cand['grid']:.2f}{veto}", tuple(q[0]), col, 0.8)
        lines = [(f"STATE {self.state}   payload releases: {self.drops}", WHITE)]
        if self.state == REGISTER:
            lines.append((o.note or "show the REFERENCE QR to the camera", AMBER))
        elif self.state == CLEAR:
            lines.append(("registered - take the reference QR OUT of view (matching starts after 1 s)", AMBER))
        elif self.state == MATCH:
            votes = sum(v.ver.hist) if v.ver is not None else 0
            if cands:
                best = cands[0]["grid"]
                verdict = "SAME QR" if o.res.get("confirmed") else ("same?" if best >= HM.ACCEPT else "DIFFERENT QR")
                lines.append((f"{verdict}   best grid {best:.2f} (need {HM.ACCEPT:.2f})   votes {votes}/{HM.VOTE_NEED}",
                              GREEN if best >= HM.ACCEPT else RED))
            else:
                lines.append(("no QR in view - show a QR", AMBER))
        elif self.state in (ALIGN, HOVER):
            if self.est is not None:
                e = self.err()
                col = GREEN if e < c.align_radius_m else AMBER
                lines.append((f"QR fwd {self.est[0]:+.2f} m   right {self.est[1]:+.2f} m   error {e:.2f} m "
                              f"(need < {c.align_radius_m:.2f})", col))
            if p is not None:
                lines.append((f"distance {p['height']:.2f} m   reproj {p['reproj']:.1f} px", WHITE))
            if self.state == ALIGN:
                lines.append((f"ALIGN: move the QR onto the black cross   aligned {self.aligned_count}/"
                              f"{c.align_results}", AMBER))
            else:
                lines.append((f"HOVER: hold it still {time.time() - self.state_t0:.1f} / {c.hover_s} s - "
                              f"then the payload drops", GREEN))
        elif self.state == DROP:
            sp = self.spool
            lines.append((f"RELEASING PAYLOAD: {sp.phase} {time.time() - sp.phase_t0:.1f} s   (q = stop spool)", GREEN))
        else:
            lines.append(("done - r = register new QR   m = match again   q = quit", WHITE))
        lines.append(("r = register new   q = quit", GREY))
        for i, (text, col) in enumerate(lines):
            put(img, text, (15, 35 + 32 * i), col, 0.8)
        if v.ref is not None:                       # reference module grid, top right
            ref = cv2.cvtColor(v.ref.image(140), cv2.COLOR_GRAY2BGR)
            img[10:150, img.shape[1] - 150:img.shape[1] - 10] = ref
        now = time.time()
        if self.rec_path and now - self._rec_t >= 1.0 / c.loop_hz:      # fixed rate, like the mission
            self._rec_t = now
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.rec_path, cv2.VideoWriter_fourcc(*"mp4v"), c.loop_hz,
                                              (img.shape[1], img.shape[0]))
            self.writer.write(img)
        cv2.imshow(WINDOW, fit_display(img))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=None, help="RTSP URL, webcam index or video file (default: drone_config.json)")
    ap.add_argument("--gimbal-pitch-deg", type=float, default=None,
                    help="point the SIYI gimbal to this pitch at start (default: leave it)")
    ap.add_argument("--dry-run", action="store_true", help="spool commands only printed, no MAVLink link")
    ap.add_argument("--connect", default=None, help="MAVLink connection (default: drone_config.json conn)")
    ap.add_argument("--servo", type=int, default=SERVO_NUM)
    ap.add_argument("--lower-time-s", type=float, default=LOWER_TIME_S)
    ap.add_argument("--settle-s", type=float, default=SETTLE_S)
    ap.add_argument("--raise-time-s", type=float, default=RAISE_TIME_S)
    ap.add_argument("--qr-size-m", type=float, default=None, help="black finder squares edge to edge "
                    "(default: drone_config.json)")
    ap.add_argument("--align-radius-m", type=float, default=None, help="(default: drone_config.json)")
    ap.add_argument("--hover-s", type=float, default=None,
                    help="hold the QR centred this long before the drop (default: drone_config.json)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--no-record-video", action="store_true",
                    help="do not save logs/test_match_drop_<time>_raw.mp4 and _overlay.mp4 (default: both are saved)")
    a = ap.parse_args()

    # gimbal_pitch_deg stays -90: the pose maths is the mission's looking-down maths (up in the image =
    # ahead). --gimbal-pitch-deg only POINTS the gimbal, e.g. 0 = forward for a hand-held QR.
    cfg = fm.FinalConfig.from_file()                # the mission's settings (section "final_qr_mission")
    cfg.camera = a.camera or cfg.camera
    cfg.set_gimbal, cfg.gimbal_pitch_deg = a.gimbal_pitch_deg is not None, -90.0
    for k in ("qr_size_m", "align_radius_m", "hover_s"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    os.makedirs(cfg.log_dir, exist_ok=True)
    log = logging.getLogger("test_match_drop")
    log.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(h)

    if a.dry_run:
        from drone_control import DryRunDrone
        master = DryRunDrone()
    else:
        master = None
    spool = SpoolServo(master, conn_str=a.connect, servo_num=a.servo, lower_time_s=a.lower_time_s,
                       settle_s=a.settle_s, raise_time_s=a.raise_time_s)
    if not a.dry_run:
        spool.pump()
        if spool.m.motors_armed():
            sys.exit("[!] The drone is ARMED. This is a bench test: disarm first.")
    try:
        spool.set_pwm(PWM_NEUTRAL)
    except SpoolError as exc:
        sys.exit(f"[!] spool servo check failed: {exc}")
    spool.request_output()
    log.info(f"spool servo {a.servo} OK (neutral). Lower {a.lower_time_s} s / settle {a.settle_s} s / "
             f"raise {a.raise_time_s} s on a match{'  [DRY-RUN]' if a.dry_run else ''}")

    if a.gimbal_pitch_deg is not None:
        set_gimbal_pitch(replace(cfg, gimbal_pitch_deg=a.gimbal_pitch_deg), log)
    # YOLO loaded + warmed up BEFORE the stream is opened (as in the mission): loading it starves the RTSP
    # reader, after which the SIYI stream could freeze for seconds
    vision = fm.FinalVision(cfg, None, log)
    for _ in range(3):
        vision.detect(np.zeros((1080, 1920, 3), np.uint8))
    log.info(f"opening camera {cfg.camera!r}")
    cam = CameraStream(cfg.camera, cfg.frame_width, cfg.frame_height)
    test = raw = None
    try:
        if not cam.wait_first_frame(cfg.preflight_camera_timeout):
            sys.exit(f"[!] camera: no frame in {cfg.preflight_camera_timeout} s ({cam.error})")
        frame = cam.read()[0]
        log.info(f"camera OK: frame {frame.shape[1]}x{frame.shape[0]}")
        test = BenchTest(cfg, cam, spool, log, display=not a.no_display, vision=vision)
        if not a.no_record_video:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            base = os.path.join(cfg.log_dir, f"test_match_drop_{stamp}")
            raw = RawRecorder(cam, base + "_raw.mp4", max(5.0, round(cam.fps)) if cam.fps >= 5 else 25.0, log)
            test.rec_path = base + "_overlay.mp4"
            if a.no_display:
                log.info("overlay video needs the display: only the raw video is recorded with --no-display")
        test.run()
    except KeyboardInterrupt:
        log.info("stopped (Ctrl-C / q)")
    finally:
        spool.stop()                                # neutral, whatever happened
        if raw is not None:
            raw.close()
        if test is not None:
            test.close()
            test.vision.close()
        cam.release()
        cv2.destroyAllWindows()
        log.info(f"spool at neutral. Snapshots and references in {cfg.log_dir}")


if __name__ == "__main__":
    main()
