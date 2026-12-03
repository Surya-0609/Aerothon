#!/usr/bin/env python3
"""
green_banner_side.py  --  SAE AeroTHON 2026, Team VaanYukthi
Take off to 5 m with the camera looking 45 deg forward-LEFT and down, fly 2 m forward looking for the green GROUND
board, then turn the camera straight ahead, slide sideways until the board is straight ahead of the nose, descend
straight down to 2 m, fly 3 m forward and land.

Start it early: it loads everything ONCE (camera, gimbal, MAVLink link, GPS), then waits:

    >>> READY. Type GO to ARM AND FLY (--fly), Q to quit:

GO -> quick re-check (RC THROTTLE DOWN, not armed yet, telemetry, GPS, camera, detector, gimbal), then it arms and
takes off at once. After take-off move the throttle stick to CENTRE: a switch to POSHOLD then holds altitude.

    PREFLIGHT -> [GO] -> TAKEOFF 5 m -> START_HOVER            gimbal yaw 45 deg LEFT, pitch -45 deg
      -> SEARCH    fly search_dist_m (2 m) forward; stops while a candidate is being confirmed
                   board not confirmed by the end of the 2 m -> LAND in place
      -> STOPPING  hover, measure the board's ground position (metres) from several views
      -> TURN      gimbal to yaw 0 (straight ahead), pitch -45 deg; hover until it is there
      -> ALIGN     slide sideways (distance ahead kept) until the board centre is straight ahead of the nose
      -> DESCEND   straight down to pass_alt (2 m), holding position (no centring)
      -> FORWARD   forward_dist_m (3 m) along the nose at 2 m
      -> LAND

  Board position: every candidate's 4 corners are projected onto flat ground with the camera calibration, the gimbal
  yaw / pitch and the altitude. Its size in METRES must match the board (green part 3.45 x 0.25 m, +-40 %). So the
  board is found whatever its angle in the picture, and the upright ARCH board (same green) is rejected. Colour =
  #00B140 (OpenCV H 60-82, S >= 120). A white ring (the 1-inch white border) must surround it once that border is
  big enough to see. Candidates cut off by the picture edge are only checked for not being too big, and their
  position is never used.

  ABNORMAL -> POSHOLD (the pilot takes over): camera / telemetry lost, gimbal not at its angle for 5 s, any timeout,
  farther than max_dist_from_home_m, any program error, Ctrl-C or q in the window. POSHOLD refused -> LAND.
  The pilot switching mode on the RC, or a radio failsafe, stops the script at once: nothing more is sent.

Settings: green_banner_side_config.json (section "green_banner_side"); link: drone_config.json.

    python green_banner_side.py --camera-test          # gimbal to the search view, live picture + board check
    python green_banner_side.py                        # DRY-RUN (default): simulated drone, real camera
    python green_banner_side.py --camera test.mp4 --loop-video
    python green_banner_side.py --fly                  # REAL FLIGHT
"""
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

import qr_pnp_align as base
from banner_detector import AMBER, GREEN, RED, WHITE, put
from camera_stream import CameraStream
from drone_control import DroneConfig, PilotTookOver, load_section
from final_qr_mission import FinalMission
from green_banner_align import Abort, clamp, slew
from qr_lane_mission import LaneMission
from qr_pnp_align import AlignConfig, Display, QRPose, VisionOut, fit_display, recent_messages, setup_logging
from pymavlink import mavutil  # noqa: F401  (RC_CHANNELS request in the borrowed request_rc)

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE_CONFIG = os.path.join(HERE, "green_banner_side_config.json")

START_HOVER, SEARCH, STOPPING, TURN, ALIGN, DESCEND, FORWARD, LAND = (
    "START_HOVER", "SEARCH", "STOPPING", "TURN", "ALIGN", "DESCEND", "FORWARD", "LAND")
BORDER_FRAC = 1.0 / 136.0       # white border (1 in) / long side of the green part (136 in)
EDGE_PX = 3                     # "touching the picture edge" margin, processed pixels
PIXEL_SLACK = 3.0               # size check: allow this many processed pixels of ground size (blur / closing)
CONFIRM_S = 8.0                 # preflight: command the gimbal and read it back this long


# =====================================================================
# CONFIG
# =====================================================================
@dataclass
class SideConfig(AlignConfig):
    # --- flight ---
    alt: float = 5.0
    start_hover_s: float = 3.0
    # --- gimbal ---
    gimbal_pitch_deg: float = -45.0         # down, for the search AND after the turn
    search_look_left_deg: float = 45.0      # SEARCH: camera this far LEFT of the nose; after the turn: 0
    siyi_yaw_positive_left: bool = False    # SIYI SDK yaw sign: False = positive turns RIGHT (as gimbal_control.py)
    gimbal_check_s: float = 1.0             # re-send the angles and read them back this often
    gimbal_tol_deg: float = 5.0
    gimbal_switch_timeout_s: float = 10.0   # TURN: not at the new angles in this time -> POSHOLD
    gimbal_lost_abort_s: float = 5.0        # reported off its angles this long -> POSHOLD
    # --- board detector ---
    h_lo: int = 60
    h_hi: int = 82
    s_lo: int = 120
    s_hi: int = 255
    v_lo: int = 40
    v_hi: int = 255
    proc_width: int = 960
    blur: int = 5
    open_k: int = 3
    close_k: int = 11
    min_area_px: int = 40                   # processed pixels
    min_rectangularity: float = 0.65
    min_solidity: float = 0.80
    board_length_m: float = 3.45            # green part of the 11.5 x 1 ft board (136 x 10 in)
    board_width_m: float = 0.254
    size_tol_frac: float = 0.40
    border_check: bool = True
    border_check_min_px: float = 1.5
    min_border_white: float = 0.30
    white_s_max: int = 70
    white_v_min: int = 140
    max_range_m: float = 12.0               # board centre farther than this from the drone -> ignored
    confirm_results: int = 3                # full views in a row (same spot) -> confirmed
    same_board_m: float = 1.5               # a view within this of the stored position is the same board
    pos_ema_alpha: float = 0.3
    # --- mission ---
    search_dist_m: float = 2.0
    search_speed: float = 0.3
    search_end_wait_s: float = 2.0          # at the end of the 2 m: wait this long for a confirmation, then LAND
    search_timeout_s: float = 40.0
    stop_s: float = 1.5                     # STOPPING: hover and measure at least this long ...
    min_measurements: int = 5               # ... and at least this many full views
    stop_timeout_s: float = 10.0
    kp_vy: float = 0.5
    max_vy: float = 0.3
    kp_hold: float = 0.6                    # holding position (along-track in ALIGN, both axes in DESCEND)
    align_tol_m: float = 0.10
    align_frames: int = 10
    align_timeout_s: float = 30.0
    pass_alt: float = 2.0
    descend_speed: float = 0.3
    alt_tol_m: float = 0.10
    descend_timeout_s: float = 25.0
    forward_dist_m: float = 3.0
    forward_speed: float = 0.4
    arrive_tol_m: float = 0.20
    forward_timeout_s: float = 30.0
    # --- safety (same keys as qr_lane_config.json) ---
    max_dist_from_home_m: float = 20.0
    poshold_fail_action: str = "land"
    throttle_channel: int = 3
    require_throttle_low: bool = True
    throttle_low_max_pwm: int = 1150
    throttle_centre_min_pwm: int = 1400
    throttle_centre_max_pwm: int = 1600

    CHOICES = {**AlignConfig.CHOICES, "poshold_fail_action": ("land", "none")}
    UNUSED = ("model", "imgsz", "conf", "ref", "register_timeout_s", "qr_size_m", "max_reproj_px", "max_height_err",
              "cam_offset_fwd_m", "cam_offset_right_m", "ema_alpha", "kp", "deadband_m", "max_speed",
              "align_radius_m", "align_results", "realign_radius_m", "hold_time_s", "done_hold_s", "end_action",
              "abort_action")
    FROM_DRONE = ("conn", "hb_timeout", "pos_timeout")
    PATHS = ("calib", "log_dir")

    @classmethod
    def from_file(cls, path=SIDE_CONFIG):
        """Defaults <- section "green_banner_side" of green_banner_side_config.json; link from drone_config.json."""
        cfg = cls()
        drone = DroneConfig.load()
        cfg.conn, cfg.hb_timeout, cfg.pos_timeout = drone.conn, drone.hb_timeout, drone.pos_timeout
        names = [f.name for f in fields(cls) if f.name != "dry_run" and f.name not in cls.FROM_DRONE]
        p = load_section("green_banner_side", {k: getattr(cfg, k) for k in names}, path)
        for k in names:
            setattr(cfg, k, p[k])
        for k in cls.PATHS:
            v = getattr(cfg, k)
            if v and not os.path.isabs(v):
                setattr(cfg, k, os.path.normpath(os.path.join(HERE, v)))
        return cfg

    def check(self):
        errs = super().check()
        if not -90.0 <= self.gimbal_pitch_deg <= -20.0:
            errs.append(f"gimbal_pitch_deg {self.gimbal_pitch_deg} outside -90..-20 (the board lies on the ground)")
        if not 0.0 <= self.search_look_left_deg <= 90.0:
            errs.append(f"search_look_left_deg {self.search_look_left_deg} outside 0..90")
        if not 0 <= self.h_lo < self.h_hi <= 179 or not 0 <= self.s_lo < self.s_hi <= 255 or not 0 <= self.v_lo < self.v_hi <= 255:
            errs.append("HSV limits: need 0 <= lo < hi (H <= 179, S / V <= 255)")
        if not 0.1 <= self.size_tol_frac <= 1.0:
            errs.append(f"size_tol_frac {self.size_tol_frac} outside 0.1..1")
        if not 0 < self.board_width_m < self.board_length_m:
            errs.append("need 0 < board_width_m < board_length_m")
        if not 0.5 <= self.search_dist_m <= 10.0 or not 0.5 <= self.forward_dist_m <= 10.0:
            errs.append("search_dist_m and forward_dist_m must be 0.5..10 m")
        for k in ("search_speed", "forward_speed", "max_vy"):
            if not 0 < getattr(self, k) <= base.HARD_MAX_SPEED:
                errs.append(f"{k} {getattr(self, k)} outside 0..{base.HARD_MAX_SPEED} m/s")
        if not base.HARD_MIN_ALT + 0.5 <= self.pass_alt < self.alt:
            errs.append(f"pass_alt {self.pass_alt} outside {base.HARD_MIN_ALT + 0.5}..alt ({self.alt}) m")
        if not 0 < self.descend_speed <= base.HARD_MAX_DESCENT:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{base.HARD_MAX_DESCENT} m/s")
        for k in ("confirm_results", "min_measurements", "align_frames"):
            if getattr(self, k) < 1:
                errs.append(f"{k} must be >= 1")
        for k in ("search_end_wait_s", "search_timeout_s", "stop_s", "stop_timeout_s", "align_timeout_s",
                  "descend_timeout_s", "forward_timeout_s", "gimbal_switch_timeout_s", "align_tol_m", "alt_tol_m",
                  "arrive_tol_m", "same_board_m", "max_range_m"):
            if getattr(self, k) <= 0:
                errs.append(f"{k} must be > 0")
        if not 10.0 <= self.max_dist_from_home_m <= 100.0:
            errs.append(f"max_dist_from_home_m {self.max_dist_from_home_m} outside 10..100 m")
        if self.poshold_fail_action not in self.CHOICES["poshold_fail_action"]:
            errs.append("poshold_fail_action must be 'land' or 'none'")
        if not 900 <= self.throttle_low_max_pwm < self.throttle_centre_min_pwm < self.throttle_centre_max_pwm <= 2100:
            errs.append("need 900 <= throttle_low_max_pwm < throttle_centre_min_pwm < throttle_centre_max_pwm <= 2100")
        return errs

    def sdk_yaw(self, look_left_deg):
        """SIYI SDK yaw angle for 'look this far left of the nose'."""
        return look_left_deg if self.siyi_yaw_positive_left else -look_left_deg


# =====================================================================
# GROUND PROJECTION
# =====================================================================
def project(u, v, K, D, alt, look_left_deg, pitch_deg, size=None, rotated_180=False):
    """Pixel (u, v) -> point on flat ground (forward, right) metres from the drone, or None (at / above the horizon).
    Camera pitched down by -pitch_deg, then turned look_left_deg to the left of the nose (stabilised in roll)."""
    if rotated_180 and size is not None:
        u, v = size[0] - 1 - u, size[1] - 1 - v
    xn, yn = cv2.undistortPoints(np.array([[[u, v]]], np.float64), K, D)[0, 0]
    p = math.radians(-pitch_deg)                    # down angle
    f = math.cos(p) - yn * math.sin(p)              # ray in the body frame before the yaw: forward, right, down
    r = xn
    down = math.sin(p) + yn * math.cos(p)
    if down <= 0.02:
        return None
    a = math.radians(look_left_deg)                 # turn left: forward stays forward-ish, right goes negative
    f, r = f * math.cos(a) + r * math.sin(a), -f * math.sin(a) + r * math.cos(a)
    t = alt / down
    return t * f, t * r


# =====================================================================
# BOARD DETECTOR
# =====================================================================
class BoardDetector:
    """Green ground board: colour -> contours -> rectangularity / solidity -> size in METRES on the ground ->
    white border. Returns every candidate that passed (best first) and the rejected ones with a reason."""

    def __init__(self, cfg):
        self.cfg = cfg

    def mask(self, hsv):
        c = self.cfg
        m = cv2.inRange(hsv, (c.h_lo, c.s_lo, c.v_lo), (c.h_hi, c.s_hi, c.v_hi))
        if c.open_k >= 2:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (c.open_k, c.open_k)))
        if c.close_k >= 2:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (c.close_k, c.close_k)))
        return m

    def border_white(self, cnt, hsv, border_px, bbox):
        """White fraction of a ring about 1.5 border widths wide just outside the contour (final/ detector)."""
        c = self.cfg
        r = max(2, int(round(1.5 * border_px)))
        x, y, bw, bh = bbox
        H, W = hsv.shape[:2]
        x0, y0, x1, y1 = max(0, x - r - 1), max(0, y - r - 1), min(W, x + bw + r + 1), min(H, y + bh + r + 1)
        fill = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(fill, [cnt - np.array([x0, y0], np.int32)], -1, 255, -1)
        ring = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))) > 0
        ring &= fill == 0
        n = int(ring.sum())
        if n == 0:
            return 0.0
        sub = hsv[y0:y1, x0:x1]
        white = (sub[..., 1] <= c.white_s_max) & (sub[..., 2] >= c.white_v_min)
        return float((white & ring).sum()) / n

    def detect(self, frame, view, K, D):
        """view = (alt, look_left_deg, pitch_deg) or None (no pose: nothing can be measured).
        -> (accepted [dict], rejected [(quad_px, reason)]), accepted best first."""
        c = self.cfg
        H0, W0 = frame.shape[:2]
        scale = c.proc_width / W0 if c.proc_width and W0 > c.proc_width else 1.0
        img = cv2.resize(frame, (int(round(W0 * scale)), int(round(H0 * scale))), interpolation=cv2.INTER_AREA) \
            if scale != 1.0 else frame
        h, w = img.shape[:2]
        raw_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if c.border_check else None      # unblurred: thin border
        if c.blur >= 3:
            img = cv2.GaussianBlur(img, (c.blur | 1, c.blur | 1), 0)
        contours, _ = cv2.findContours(self.mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        acc, rej = [], []
        lo, hi = 1.0 - c.size_tol_frac, 1.0 + c.size_tol_frac
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < c.min_area_px:
                continue
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            quad = box / scale
            (rw, rh) = rect[1]
            rectangularity = area / max(rw * rh, 1.0)
            if rectangularity < c.min_rectangularity:
                rej.append((quad, f"rect {rectangularity:.2f}"))
                continue
            solidity = area / max(cv2.contourArea(cv2.convexHull(cnt)), 1.0)
            if solidity < c.min_solidity:
                rej.append((quad, f"solid {solidity:.2f}"))
                continue
            if view is None or view[0] < 0.5:
                rej.append((quad, "no pose"))
                continue
            alt, left, pitch = view
            pts = [project(u, v, K, D, alt, left, pitch, (W0, H0), c.image_rotated_180) for u, v in quad]
            if any(p is None for p in pts):
                rej.append((quad, "horizon"))
                continue
            side = [math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
            a, b = (side[0] + side[2]) / 2.0, (side[1] + side[3]) / 2.0
            length, width = max(a, b), min(a, b)
            x, y, bw, bh = cv2.boundingRect(cnt)
            cut = x <= EDGE_PX or y <= EDGE_PX or x + bw >= w - EDGE_PX or y + bh >= h - EDGE_PX
            # far away a processed pixel covers several cm of ground, and blur / closing widen a thin board by a pixel
            # or two: allow PIXEL_SLACK processed pixels of ground size at the candidate's centre
            cu, cv_ = quad.mean(axis=0)
            g0 = project(cu, cv_, K, D, alt, left, pitch, (W0, H0), c.image_rotated_180)
            gu = project(cu + PIXEL_SLACK / scale, cv_, K, D, alt, left, pitch, (W0, H0), c.image_rotated_180)
            gv = project(cu, cv_ + PIXEL_SLACK / scale, K, D, alt, left, pitch, (W0, H0), c.image_rotated_180)
            slack = max(math.dist(g0, gu), math.dist(g0, gv)) if g0 and gu and gv else 0.0
            if length > hi * c.board_length_m + slack or width > hi * c.board_width_m + slack:
                rej.append((quad, f"big {length:.2f}x{width:.2f}m"))
                continue
            if not cut and (length < lo * c.board_length_m - slack or width < lo * c.board_width_m - slack):
                rej.append((quad, f"small {length:.2f}x{width:.2f}m"))
                continue
            border = None
            long_px = max(rw, rh)
            if c.border_check and long_px * BORDER_FRAC >= c.border_check_min_px:
                border = self.border_white(cnt, raw_hsv, long_px * BORDER_FRAC, (x, y, bw, bh))
                if border < c.min_border_white:
                    rej.append((quad, f"border {border:.2f}"))
                    continue
            centre = (sum(p[0] for p in pts) / 4.0, sum(p[1] for p in pts) / 4.0)
            if math.hypot(*centre) > c.max_range_m:
                rej.append((quad, f"far {math.hypot(*centre):.1f}m"))
                continue
            s_rect = (rectangularity - c.min_rectangularity) / (1.0 - c.min_rectangularity)
            s_sol = (solidity - c.min_solidity) / (1.0 - c.min_solidity)
            s_size = 1.0 if cut else max(0.0, 1.0 - abs(length / c.board_length_m - 1.0) / c.size_tol_frac)
            score = 0.35 * s_rect + 0.25 * s_sol + 0.4 * s_size
            acc.append(dict(quad=quad, centre=centre, length=length, width=width, full=not cut, border=border,
                            score=score, label=f"board {length:.2f}x{width:.2f}m{' CUT' if cut else ''}"
                                               f"{'' if border is None else f' w{border:.2f}'}"))
        acc.sort(key=lambda d: (d["full"], d["score"]), reverse=True)
        return acc, rej


# =====================================================================
# VISION THREAD
# =====================================================================
class BoardVision:
    """Newest camera frame -> BoardDetector with the current view -> newest VisionOut (out.board = best candidate),
    in its own thread, like qr_pnp_align.Vision (same interface for the mission base)."""

    MAX_ERRORS = 10

    def __init__(self, cfg, cam, log, view_fn):
        self.cfg, self.cam, self.log, self.view_fn = cfg, cam, log, view_fn
        self.det = BoardDetector(cfg)
        self.pnp = QRPose(cfg.calib, 1.0)           # only for K(w, h) (calibration scaled to the stream) and .dist
        self.lock = threading.Lock()
        self.out, self.seq, self.error = None, 0, None
        self._stop = threading.Event()
        self.thread = None

    def detect(self, frame):
        """Warm-up / one-off: candidates with the current view."""
        h, w = frame.shape[:2]
        return self.det.detect(frame, self.view_fn(), self.pnp.K(w, h), self.pnp.dist)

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

    def _run(self):
        last_ts, errors = 0.0, 0
        while not self._stop.is_set():
            frame, ts = self.cam.read()
            if frame is None or ts == last_ts:
                time.sleep(0.003)
                continue
            last_ts = ts
            t0 = time.perf_counter()
            view = self.view_fn()
            h, w = frame.shape[:2]
            K = self.pnp.K(w, h)
            out = VisionOut(0, ts, frame, np.zeros((0, 4)), {"cands": []}, K=K)
            try:
                acc, rej = self.det.detect(frame, view, K, self.pnp.dist)
                errors = 0
            except Exception as exc:                 # one bad frame must not kill the mission...
                errors += 1
                self.log.warning(f"vision error ({errors}/{self.MAX_ERRORS}): {exc!r}")
                if errors >= self.MAX_ERRORS:        # ...but a permanent problem must stop it
                    self.error = repr(exc)
                    return
                acc, rej, out.note = [], [], f"error {exc!r}"
            out.board = acc[0] if acc else None
            out.view = view
            out.rejects = rej
            out.res = {"cands": [dict(quad=a["quad"], label=a["label"], grid=a["score"]) for a in acc[:3]]}
            out.ms = 1000.0 * (time.perf_counter() - t0)
            with self.lock:
                self.seq += 1
                out.seq = self.seq
                self.out = out


# =====================================================================
# GIMBAL: yaw + pitch, re-sent and read back for the whole flight
# =====================================================================
class GimbalKeeper:
    def __init__(self, yaw, pitch, check_s, tol, log):
        from gimbal_control import SiyiGimbal
        self.g = SiyiGimbal(timeout=0.3)
        self.check_s, self.tol, self.log = check_s, tol, log
        self.lock = threading.Lock()
        self.target = (yaw, pitch)
        self.att = None                             # last reported (yaw, pitch)
        self.on = False                             # reported at the target
        self.off_since = None
        self.changed = time.time()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_target(self, yaw, pitch):
        with self.lock:
            self.target, self.on, self.off_since, self.changed = (yaw, pitch), False, None, time.time()
        self.log.info(f"gimbal -> SDK yaw {yaw:+.0f} deg, pitch {pitch:+.0f} deg")

    def _run(self):
        while True:
            with self.lock:
                yaw, pitch = self.target
            try:
                self.g.set_angle(yaw, pitch)        # re-sent every time: a single UDP packet can be lost
                att = self.g.get_attitude()
            except OSError as exc:
                self.log.warning(f"gimbal: {exc}")
                att = None
            if att is not None:
                with self.lock:
                    if (yaw, pitch) == self.target:
                        self.att = (att[0], att[1])
                        on = abs(att[0] - yaw) <= self.tol and abs(att[1] - pitch) <= self.tol
                        if on:
                            self.off_since = None
                        elif self.on or self.off_since is None:
                            self.off_since = time.time()
                        self.on = on
            if self._stop.wait(self.check_s):
                return

    def off_for(self):
        """Seconds reported off the target since it was reached (0 = on target or not reached yet)."""
        t = self.off_since
        return 0.0 if self.on or t is None else time.time() - t

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2.0)
        self.g.close()


def confirm_gimbal(keeper, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if keeper.on:
            return True
        time.sleep(0.1)
    return False


# =====================================================================
# MISSION
# =====================================================================
class SideMission(base.Mission):
    NAME = "green_banner_side"

    # borrowed unchanged from qr_lane_mission.LaneMission / final_qr_mission.FinalMission (none of them uses super())
    goto = LaneMission.goto
    throttle = LaneMission.throttle
    throttle_warning = LaneMission.throttle_warning
    request_rc = LaneMission.request_rc
    _on_msg = LaneMission._on_msg
    to_poshold = LaneMission.to_poshold
    emergency = LaneMission.emergency
    abnormal = LaneMission.abnormal
    to_ned = FinalMission.to_ned

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.spool = None                           # (no payload here; LaneMission.emergency checks it)
        self.gimbal = None
        self.view = None                            # (look_left_deg, pitch_deg) the camera is at, None = moving
        self.pos_ll, self.rc, self._thr_warn_t = None, None, 0.0
        self.home = None
        self.board = None                           # (n, e) of the board centre, smoothed
        self.bhits = self.bmiss = self.measured = 0
        self.goal = None                            # SEARCH end / FORWARD end (n, e)
        self.hold = None                            # (n, e) held in ALIGN (along-track) / DESCEND
        self.wait_t = None                          # SEARCH: when the end of the 2 m was reached
        self.aligned = 0
        self._tick_t = 0.0

    # ------------------------------------------------------------ vision / gimbal
    def make_vision(self):
        return BoardVision(self.cfg, self.cam, self.log, self.current_view)

    def start_vision(self):
        self.vision.start()

    def setup_vision(self, frame):
        super().setup_vision(frame)
        self.start_recording()                      # raw + overlay video from camera open (pre-flight too)
        self.log.info("recording from now on (pre-flight, wait for GO, flight)")

    def current_view(self):
        """(alt, look_left_deg, pitch_deg) for the ground projection, or None while the gimbal is moving / off."""
        d = self.drone
        if d is None or self.view is None:
            return None
        if self.gimbal is not None and not self.gimbal.on:
            return None
        return d.rel_alt, self.view[0], self.view[1]

    def point_gimbal(self, look_left):
        c = self.cfg
        self.view = None
        if self.gimbal is not None:
            self.gimbal.set_target(c.sdk_yaw(look_left), c.gimbal_pitch_deg)
        self.target_view = (look_left, c.gimbal_pitch_deg)

    def gimbal_ready(self):
        """True once the gimbal reports the target angles (no gimbal: at once); sets the view for the detector."""
        if self.gimbal is None or self.gimbal.on:
            self.view = self.target_view
            return True
        return False

    def preflight(self):
        c = self.cfg
        want = c.set_gimbal
        c.set_gimbal = False                        # the base would point it with yaw 0: done here instead
        try:
            super().preflight()                     # camera, detector thread, drone link, GPS
        finally:
            c.set_gimbal = want
        d = self.drone
        if hasattr(d, "listeners"):
            d.listeners.append(self._on_msg)
            self.request_rc()
        if want and str(c.camera).startswith("rtsp"):
            self.gimbal = GimbalKeeper(c.sdk_yaw(c.search_look_left_deg), c.gimbal_pitch_deg, c.gimbal_check_s,
                                       c.gimbal_tol_deg, self.log)
            if confirm_gimbal(self.gimbal, CONFIRM_S):
                self.log.info(f"gimbal confirmed: {c.search_look_left_deg} deg LEFT, pitch {c.gimbal_pitch_deg} deg "
                              f"(reported {self.gimbal.att})")
            elif not c.dry_run:
                raise Abort(f"gimbal not confirmed at {c.search_look_left_deg} deg left / {c.gimbal_pitch_deg} deg "
                            f"(reported {self.gimbal.att}) - not flying")
            else:
                self.log.warning(f"gimbal not confirmed (reported {self.gimbal.att}) - dry run goes on")
        self.target_view = (c.search_look_left_deg, c.gimbal_pitch_deg)
        self.view = self.target_view
        if self.gimbal is None:
            self.log.warning("gimbal not commanded (set_gimbal off or not the SIYI stream): the maths assumes "
                             f"{c.search_look_left_deg} deg left, pitch {c.gimbal_pitch_deg} deg")

    def gimbal_problem(self):
        g = self.gimbal
        if g is None or g.on:
            return ""
        return f"gimbal not at its angles (reported {g.att})"

    def recheck(self):
        bad = super().recheck()
        c = self.cfg
        if not c.dry_run:
            self.request_rc()
        pwm = self.throttle()
        if c.require_throttle_low:
            if pwm is None:
                bad.append(f"RC throttle unknown (no RC_CHANNELS ch{c.throttle_channel}) - is the transmitter on?")
            elif pwm > c.throttle_low_max_pwm:
                bad.append(f"RC throttle at {pwm} us: put the throttle stick DOWN (<= {c.throttle_low_max_pwm})")
        if self.drone.heading is None:
            bad.append("heading unknown (no GLOBAL_POSITION_INT hdg)")
        return bad

    def takeoff(self):
        self.home = (self.drone.lx, self.drone.ly)
        super().takeoff()

    def on_airborne(self):
        self.set_state(START_HOVER, f"airborne at {self.drone.rel_alt:.1f} m, hovering {self.cfg.start_hover_s} s")

    # ------------------------------------------------------------ helpers
    def ahead(self, dist):
        d = self.drone
        h = math.radians(d.heading)
        return d.lx + dist * math.cos(h), d.ly + dist * math.sin(h)

    def body(self, p):
        """(forward, right) of NED point p from the drone."""
        d = self.drone
        h = math.radians(d.heading)
        dn, de = p[0] - d.lx, p[1] - d.ly
        return dn * math.cos(h) + de * math.sin(h), -dn * math.sin(h) + de * math.cos(h)

    def track(self, new):
        """Update the board position from the newest result: full views of the same board only."""
        if not new or self.out is None:
            return
        c, b = self.cfg, getattr(self.out, "board", None)
        if b is None or not b["full"] or getattr(self.out, "view", None) is None:
            self.bhits, self.bmiss = 0, self.bmiss + 1
            return
        p = self.to_ned(*b["centre"])
        if self.board is not None and math.dist(p, self.board) > c.same_board_m:
            self.bhits, self.bmiss = 0, self.bmiss + 1         # another green board: not the one being tracked
            return
        a = c.pos_ema_alpha
        self.board = p if self.board is None else (a * p[0] + (1 - a) * self.board[0], a * p[1] + (1 - a) * self.board[1])
        self.bhits, self.bmiss = self.bhits + 1, 0
        self.measured += 1

    def land(self, reason):
        self.zero()
        self.set_state(LAND, reason)
        self.drone.land()
        return True

    def hold_vel(self, p, dt, along_only=False):
        """(vx, vy) back towards point p (both axes, or only forward / back)."""
        c = self.cfg
        f, r = self.body(p)
        vx = slew(self.vx, clamp(c.kp_hold * f, -c.max_vy, c.max_vy), c.accel * dt)
        vy = 0.0 if along_only else slew(self.vy, clamp(c.kp_hold * r, -c.max_vy, c.max_vy), c.accel * dt)
        return vx, vy

    # ------------------------------------------------------------ state machine
    def step(self, dt, new):
        c, d = self.cfg, self.drone
        if self.home is not None and math.hypot(d.lx - self.home[0], d.ly - self.home[1]) > c.max_dist_from_home_m:
            self.abnormal(f"{math.hypot(d.lx - self.home[0], d.ly - self.home[1]):.1f} m from the take-off point")
        self.throttle_warning()
        if d.heading is None:
            self.zero("heading unknown - holding")
            return False
        if self.state not in (TURN, DESCEND, FORWARD) and self.gimbal is not None:
            off = self.gimbal.off_for()
            if off > c.gimbal_lost_abort_s:
                self.abnormal(f"gimbal off its angles for {off:.1f} s (reported {self.gimbal.att})")
        self.track(new)

        if self.state == START_HOVER:
            self.zero(f"hover {self.elapsed():.1f} / {c.start_hover_s} s")
            if self.elapsed() >= c.start_hover_s:
                self.goal, self.board, self.bhits, self.wait_t = self.ahead(c.search_dist_m), None, 0, None
                self.set_state(SEARCH, f"flying {c.search_dist_m} m forward, camera {c.search_look_left_deg} deg "
                                       f"left - looking for the ground board")
            return False

        if self.state == SEARCH:
            if self.bhits >= c.confirm_results and self.board is not None:
                self.measured = self.bhits
                self.set_state(STOPPING, f"board confirmed at {self.body(self.board)[0]:+.2f} m fwd, "
                                         f"{self.body(self.board)[1]:+.2f} m right - stopping to measure it")
                self.hold = (d.lx, d.ly)
                return False
            if self.bmiss >= c.lost_results:
                self.board = None                   # forget single-frame false hits
            if self.elapsed() > c.search_timeout_s:
                return self.land(f"search timeout {c.search_timeout_s} s - board not seen, landing in place")
            dist = math.dist((d.lx, d.ly), self.goal)
            if dist < c.arrive_tol_m or self.wait_t is not None:
                self.wait_t = self.wait_t or time.time()
                self.send(*self.hold_vel(self.goal, dt))
                if time.time() - self.wait_t > c.search_end_wait_s:
                    return self.land(f"board not seen within {c.search_dist_m} m - landing in place")
                self.note = f"end of the search: waiting {time.time() - self.wait_t:.1f} / {c.search_end_wait_s} s"
                return False
            cand = getattr(self.out, "board", None)
            seen = cand is not None and cand["full"]                # a CUT candidate never holds the drone
            self.goto(self.goal, 0.0 if seen else c.search_speed, dt)   # candidate in view: stop while confirming
            self.note = f"search {c.search_dist_m - dist:.2f} / {c.search_dist_m} m" + ("  (candidate)" if seen else "")
            return False

        if self.state == STOPPING:
            self.send(*self.hold_vel(self.hold, dt))
            if self.bmiss >= c.lost_results:
                self.set_state(SEARCH, "board lost while measuring - searching on")
                return False
            if self.elapsed() > c.stop_timeout_s:
                self.abnormal(f"board not measured in {c.stop_timeout_s} s")
            f, r = self.body(self.board)
            self.note = f"measuring: board {f:+.2f} fwd {r:+.2f} right ({self.measured} views)"
            if self.elapsed() >= c.stop_s and self.measured >= c.min_measurements:
                self.log.info(f"board at N {self.board[0]:.2f} E {self.board[1]:.2f}: {f:+.2f} m forward, "
                              f"{r:+.2f} m right of the drone")
                self.point_gimbal(0.0)
                self.set_state(TURN, "camera to straight ahead (yaw 0), pitch "
                                     f"{c.gimbal_pitch_deg} deg")
            return False

        if self.state == TURN:
            self.send(*self.hold_vel(self.hold, dt))
            if self.elapsed() > c.gimbal_switch_timeout_s:
                self.abnormal(f"gimbal not straight ahead in {c.gimbal_switch_timeout_s} s (reported "
                              f"{self.gimbal.att if self.gimbal else None})")
            if self.elapsed() >= 0.5 and self.gimbal_ready():
                self.bhits, self.bmiss, self.aligned = 0, 0, 0
                self.set_state(ALIGN, f"camera straight ahead - sliding sideways until the board is ahead of the "
                                      f"nose ({self.body(self.board)[1]:+.2f} m right)")
            return False

        if self.state == ALIGN:
            if self.elapsed() > c.align_timeout_s:
                self.abnormal(f"align timeout {c.align_timeout_s} s")
            f, r = self.body(self.board)
            vx, _ = self.hold_vel(self.hold, dt, along_only=True)       # keep the distance: hold along-track
            e = 0.0 if abs(r) <= 0.03 else r - math.copysign(0.03, r)
            vy = slew(self.vy, clamp(c.kp_vy * e, -c.max_vy, c.max_vy), c.accel * dt)
            self.send(vx, vy)
            self.aligned = self.aligned + 1 if abs(r) < c.align_tol_m else 0
            self.note = f"align: board {f:+.2f} m ahead, {r:+.2f} m right ({self.aligned}/{c.align_frames})" + \
                ("  [seen]" if self.bhits else "")
            if self.aligned >= c.align_frames:
                self.hold = (d.lx, d.ly)
                self.set_state(DESCEND, f"board straight ahead ({r:+.2f} m), {f:.2f} m ahead - straight down to "
                                        f"{c.pass_alt} m")
            return False

        if self.state == DESCEND:
            if self.elapsed() > c.descend_timeout_s:
                self.abnormal(f"descend timeout {c.descend_timeout_s} s at {d.rel_alt:.2f} m")
            alt_err = d.rel_alt - c.pass_alt
            if alt_err <= c.alt_tol_m:
                self.zero()
                self.goal = self.ahead(c.forward_dist_m)
                self.set_state(FORWARD, f"at {d.rel_alt:.2f} m - {c.forward_dist_m} m forward")
                return False
            vx, vy = self.hold_vel(self.hold, dt)    # straight down: hold the position, no centring
            self.send(vx, vy, clamp(c.kp_hold * alt_err, 0.05, c.descend_speed))
            self.note = f"descend {d.rel_alt:.2f} -> {c.pass_alt} m"
            return False

        if self.state == FORWARD:
            if self.elapsed() > c.forward_timeout_s:
                self.abnormal(f"forward timeout {c.forward_timeout_s} s")
            dist = self.goto(self.goal, c.forward_speed, dt)
            self.note = f"forward: {dist:.2f} m to go"
            if dist < c.arrive_tol_m:
                return self.land(f"{c.forward_dist_m} m forward done - landing")
            return False
        return False

    def alt_hold_target(self):
        if self.state in (START_HOVER, SEARCH, STOPPING, TURN, ALIGN):
            return self.cfg.alt
        if self.state == FORWARD:
            return self.cfg.pass_alt
        return None

    def uses_vision(self):
        return self.state not in (DESCEND, FORWARD, LAND)

    # ------------------------------------------------------------ display / close
    def show(self):
        c, o, d = self.cfg, self.out, self.drone
        if self.display is not None and self.display.quit:
            raise KeyboardInterrupt("q pressed in the window")
        if self.state == "PREFLIGHT" and d is not None and o is not None:      # waiting for GO: CSV rows too
            now = time.time()
            if now - self._tick_t >= 1.0 / c.loop_hz:
                self._tick_t = now
                self.log_row(now, now - o.ts, False)
        if (not c.display and not c.record) or o is None:
            return
        b, view = getattr(o, "board", None), getattr(o, "view", None)
        lines = [(f"STATE {self.state}   mode {d.flightmode if d else '-'}   alt {d.rel_alt if d else 0:.1f} m"
                  f"{'   DRY-RUN' if c.dry_run else ''}", WHITE),
                 (f"camera: {'MOVING' if view is None else f'{view[1]:.0f} deg left, pitch {view[2]:.0f}'}"
                  f"   gimbal reported {self.gimbal.att if self.gimbal else '-'}", WHITE if view else AMBER)]
        if b is not None:
            lines.append((f"BOARD {b['length']:.2f} x {b['width']:.2f} m  at {b['centre'][0]:+.2f} fwd "
                          f"{b['centre'][1]:+.2f} right (camera frame)  {'FULL' if b['full'] else 'CUT'}",
                          GREEN if b["full"] else AMBER))
        else:
            lines.append(("no board", RED))
        if self.board is not None and d is not None and d.heading is not None:
            f, r = self.body(self.board)
            lines.append((f"stored board: {f:+.2f} m ahead, {r:+.2f} m right of the nose   hits {self.bhits}", WHITE))
        lines.append((f"cmd vx {self.vx:+.2f} vy {self.vy:+.2f} vz {self.vz:+.2f}   det {o.ms:.0f} ms   "
                      f"loop {self.loop_fps:.1f} Hz   cam {self.cam_fps:.0f} fps", WHITE))
        if self.note:
            lines.append((self.note, AMBER))
        if self.display is None:
            cv2.destroyAllWindows()
            self.display = Display(c, self.NAME, self.log)
        self.display.submit(o, lines, self.vision.pnp.dist, self.recording, recent_messages(self.log))

    def close(self):
        if self.gimbal is not None:
            self.gimbal.close()
        super().close()


# =====================================================================
# --camera-test
# =====================================================================
def camera_test(cfg, log):
    """Gimbal to the search view (f = straight ahead / search view), live picture with every candidate, its size in
    metres and the reason it was rejected. The drone height is taken as --alt (default 5 m). No drone link."""
    keeper = None
    look = cfg.search_look_left_deg
    if cfg.set_gimbal and str(cfg.camera).startswith("rtsp"):
        keeper = GimbalKeeper(cfg.sdk_yaw(look), cfg.gimbal_pitch_deg, cfg.gimbal_check_s, cfg.gimbal_tol_deg, log)
        log.info("gimbal: " + ("confirmed" if confirm_gimbal(keeper, CONFIRM_S) else "NOT confirmed") +
                 f" at {look} deg left, pitch {cfg.gimbal_pitch_deg} (reported {keeper.att}). CHECK THE PICTURE: it "
                 f"must look LEFT. If it looks right, set siyi_yaw_positive_left to {not cfg.siyi_yaw_positive_left}")
    det, pnp = BoardDetector(cfg), QRPose(cfg.calib, 1.0)
    cam = CameraStream(cfg.camera, cfg.frame_width, cfg.frame_height, loop=cfg.loop_video)
    if not cam.wait_first_frame(cfg.preflight_camera_timeout):
        log.error(f"camera: no frame in {cfg.preflight_camera_timeout} s ({cam.error})")
        return 1
    log.info("camera test: f = toggle search view / straight ahead, q = quit")
    last = 0.0
    try:
        while True:
            frame, ts = cam.read()
            if frame is None or ts == last:
                k = cv2.waitKey(1) & 0xFF
            else:
                last = ts
                h, w = frame.shape[:2]
                K = pnp.K(w, h)
                t0 = time.perf_counter()
                acc, rej = det.detect(frame, (cfg.alt, look, cfg.gimbal_pitch_deg), K, pnp.dist)
                ms = 1000 * (time.perf_counter() - t0)
                img = frame.copy()
                for q, why in rej[:15]:
                    cv2.polylines(img, [q.astype(np.int32)], True, RED, 1)
                    put(img, why, tuple(int(x) for x in q[1]), RED, 0.5)
                for i, a in enumerate(acc):
                    col = GREEN if i == 0 and a["full"] else AMBER
                    cv2.polylines(img, [a["quad"].astype(np.int32)], True, col, 3)
                    put(img, f"{a['label']}  {a['centre'][0]:+.2f} fwd {a['centre'][1]:+.2f} right",
                        tuple(int(x) for x in a["quad"][1]), col, 0.6)
                put(img, f"CAMERA TEST  {look:.0f} deg left, pitch {cfg.gimbal_pitch_deg:.0f}, height {cfg.alt} m "
                         f"(--alt)   gimbal {keeper.att if keeper else '-'}   {ms:.0f} ms   f = toggle, q = quit",
                    (15, 32), WHITE, 0.7)
                cv2.imshow("green_banner_side camera test", fit_display(img))
                k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("f"):
                look = 0.0 if look else cfg.search_look_left_deg
                if keeper is not None:
                    keeper.set_target(cfg.sdk_yaw(look), cfg.gimbal_pitch_deg)
    finally:
        cam.release()
        if keeper is not None:
            keeper.close()
        cv2.destroyAllWindows()
    return 0


# =====================================================================
# MAIN
# =====================================================================
def main():
    test = "--camera-test" in sys.argv
    if test:
        sys.argv.remove("--camera-test")
    cfg = base.parse_config(SideConfig, __doc__)
    log = setup_logging(cfg.log_dir, SideMission.NAME)
    if test:
        sys.exit(camera_test(cfg, log))
    log.info("config: " + json.dumps(asdict(cfg)))
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    m = SideMission(cfg, log)
    try:
        if m.run() is False:
            log.info("quit before takeoff - nothing was flown")
        else:
            log.info("mission finished")
    except PilotTookOver as e:
        log.warning(f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
    except Abort as e:
        m.emergency(str(e))
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
    finally:
        m.close()


if __name__ == "__main__":
    main()
