#!/usr/bin/env python3
"""
ground_banner_pass.py  --  SAE AeroTHON 2026, Team VaanYukthi
Green banner 90 x 45 cm lying FLAT on the ground, long side ACROSS the path:
take off to 5 m, slide 1.5 m diagonally forward-left (45 deg, nose fixed), creep forward looking for it,
stop 5 m before it, centre on it by sliding sideways, descend to 2 m, move to 2 m before it, centre again,
fly over it, land 1 m past it.

    PREFLIGHT -> TAKEOFF -> OFFSET -> SEARCH -> APPROACH -> ALIGN -> DESCEND -> APPROACH -> ALIGN -> PASS -> DONE
                                        |   ^       |         |                                        (stop, LAND)
                     not seen in 5 m ---+   +--lost-+---------+

  OFFSET    once, right after takeoff: fly offset_dist_m in the direction offset_left_deg left of the nose
            (heading held), then SEARCH. offset_dist_m = 0 skips it.
  APPROACH  banner further than align_dist_m + approach_tol_m -> creep forward to align_dist_m;
            closer than too_close_m -> fly backwards until it is align_dist_m ahead again.
            At pass_alt the low_align_dist_m / low_too_close_m pair is used instead (the camera sees closer).
  DESCEND   after the first ALIGN, hold position over the ground and descend to pass_alt, then APPROACH and
            ALIGN again (the descent can drift sideways). ALIGN at pass_alt goes straight to PASS.

DRY-RUN IS THE DEFAULT: vision + state machine run, a simulated vehicle is used, and every MAVLink
command is only PRINTED. Nothing is sent until you pass --fly.

    python ground_banner_pass.py                                   # dry-run on the SIYI stream
    python ground_banner_pass.py --camera test.mp4 --loop-video    # dry-run on a recording
    python ground_banner_pass.py --fly                             # REAL FLIGHT (link from drone_config.json)

Parameters: drone_config.json, section "ground_banner" (this mission) and section "drone" (link, GPS, timeouts).
Colour / shape thresholds: ground_banner_detector.json. The banner lies on GRASS, so tune them on real
footage first (gimbal -45 deg, 3 m up):
    python hsv_tuner.py --config ground_banner_detector.json

Where is the banner?  The camera looks forward-down (gimbal pitch -45 deg). The banner's centre pixel is
undistorted with the A8 mini calibration (calib/a8mini_calib.json), turned into a ray, and intersected with
flat ground at the current altitude -> metres forward / right of the drone -> a fixed point in
LOCAL_POSITION_NED (smoothed over the detections).
  ALIGN  slides sideways (heading held) until that point is straight ahead (|cross-track| < align_tol_m).
  PASS   flies to that point + pass_beyond_m along the heading. The point is the one measured while hovering
         in ALIGN and is not changed in PASS (measured while moving it drifts ahead, and the banner is cut
         off by the image bottom about 1 m before the drone is over it).
  Detections touching the image bottom are never used for the position (only part of the banner is seen).
  SEARCH forgets a banner position as soon as the detection is lost (no single-frame false hits).

Gimbal: pointed to gimbal_pitch_deg and confirmed before takeoff (--fly refuses to fly otherwise), then
re-sent and read back every gimbal_check_s for the whole flight. Reported off the pitch -> hold; for more
than gimbal_lost_abort_s -> LAND.

Safety (same as green_banner_align.py, whose mission loop this reuses):
  * Pilot changes mode (POSHOLD/LOITER/...) or radio failsafe -> stop, send NOTHING more, exit.
  * Stale camera frame or stale telemetry -> zero velocity; lost for too long -> abort.
  * Ctrl-C / q in the window / any error -> zero velocity, then LAND (only while still GUIDED + armed).
  * Hard limits (alt 1..5 m, speed <= 1 m/s, vz <= 0.5 m/s) cannot be raised. vz != 0 only in DESCEND.
  * search_max_dist and max_total_dist are measured from the takeoff point (the OFFSET move counts).
    Heading is held.
  * Never flies further than max_total_dist from the takeoff point.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

import green_banner_align as gba
from green_banner_align import (ALIGN, DONE, HARD_MAX_SPEED, HARD_MAX_VZ, HARD_MIN_ALT, SEARCH, Abort,
                                MissionConfig, clamp, setup_logging, slew)
from drone_control import DEFAULT_DRONE_CONFIG, load_section

HERE = os.path.dirname(os.path.abspath(__file__))
OFFSET, APPROACH, DESCEND, PASS = "OFFSET", "APPROACH", "DESCEND", "PASS"


# =====================================================================
# CONFIG  (section "ground_banner" of drone_config.json)
# =====================================================================
@dataclass
class GroundBannerConfig(MissionConfig):
    # --- links / camera (other inherited link + freshness fields keep green_banner_align defaults) ---
    conn: str = ""                          # "" = "conn" of the "drone" section
    detector_config: str = os.path.join(HERE, "ground_banner_detector.json")
    calib: str = os.path.join(HERE, "..", "calib", "a8mini_calib.json")
    camera_hfov_deg: float = 81.0           # only used if the calibration file is missing
    gimbal_pitch_deg: float = -45.0         # forward-down; the ground geometry depends on it
    # --- banner ---
    banner_width_m: float = 0.90            # across the path
    banner_depth_m: float = 0.45            # along the path
    size_check: bool = True                 # reject green blobs whose size ON THE GROUND is not the banner's
    size_tol_frac: float = 0.4              # measured width/depth may differ from the real one by this fraction
    # --- flight ---
    alt: float = 5.0
    mission_timeout_s: float = 120.0
    # --- OFFSET: once after takeoff, slide diagonally (heading held) ---
    offset_dist_m: float = 1.5              # 0 = no offset move
    offset_left_deg: float = 45.0           # direction, degrees left of the nose (0 = straight, -45 = right)
    offset_speed: float = 0.3               # m/s
    offset_timeout_s: float = 20.0
    # --- SEARCH: creep forward ---
    search_speed: float = 0.3               # m/s
    search_max_dist: float = 5.0            # m from the takeoff point; not seen by then -> LAND
    vx_accel: float = 0.3                   # m/s^2 rate limit on vx
    max_ground_range_m: float = 10.0        # detections projected further than this are ignored
    pos_ema_alpha: float = 0.3              # smoothing of the banner's ground position
    # --- APPROACH: get the banner align_dist_m ahead ---
    align_dist_m: float = 5.0               # banner this far ahead when aligning (image centre at 5 m / -45 deg)
    approach_tol_m: float = 0.25            # further than align_dist_m + this -> creep forward
    too_close_m: float = 2.5                # closer than this -> back up to align_dist_m
    low_align_dist_m: float = 2.0           # the same two, used at pass_alt (image centre at 2 m / -45 deg)
    low_too_close_m: float = 1.0
    approach_speed: float = 0.3             # m/s forward
    backup_speed: float = 0.2               # m/s backward
    kp_approach: float = 0.5                # vx = kp_approach * distance error, slows down near the target
    approach_timeout_s: float = 30.0
    # --- ALIGN: slide sideways ---
    kp_vy: float = 0.6                      # m/s per metre of cross-track error
    max_vy: float = 0.3                     # m/s
    vy_accel: float = 0.5                   # m/s^2
    align_deadband_m: float = 0.03
    align_tol_m: float = 0.10               # |cross-track| below this counts as centred
    align_frames: int = 10                  # consecutive centred frames -> PASS
    align_timeout_s: float = 30.0
    # --- DESCEND: after the first ALIGN, down to pass_alt, then ALIGN again ---
    pass_alt: float = 2.0                   # m; PASS is flown at this altitude
    descend_speed: float = 0.3              # m/s
    kp_alt: float = 0.6                     # vz = kp_alt * altitude error, slows down near pass_alt
    alt_tol_m: float = 0.10
    descend_timeout_s: float = 20.0
    # --- PASS: over the banner, stop pass_beyond_m past its centre ---
    pass_speed: float = 0.4                 # m/s
    pass_beyond_m: float = 1.0
    kp_pass: float = 0.8                    # slow down near the end point: vx = kp_pass * remaining
    min_pass_speed: float = 0.1
    arrive_tol_m: float = 0.15
    pass_timeout_s: float = 30.0
    max_total_dist: float = 10.0            # m from the takeoff point, never further
    # --- DONE ---
    done_hold_s: float = 1.0                # stop and settle, then LAND
    end_action: str = "land"

    def validate(self):
        super().validate()
        errs = []
        for k in ("search_speed", "pass_speed", "min_pass_speed", "approach_speed", "backup_speed", "offset_speed"):
            if not 0 < getattr(self, k) <= HARD_MAX_SPEED:
                errs.append(f"{k} {getattr(self, k)} outside 0..{HARD_MAX_SPEED} m/s")
        if not 0 < self.search_max_dist <= 10.0:
            errs.append(f"search_max_dist {self.search_max_dist} outside 0..10 m")
        if not self.search_max_dist < self.max_total_dist <= 15.0:
            errs.append(f"max_total_dist {self.max_total_dist} must be > search_max_dist and <= 15 m")
        if not 0 <= self.pass_beyond_m <= 3.0:
            errs.append(f"pass_beyond_m {self.pass_beyond_m} outside 0..3 m")
        if not -90.0 <= self.gimbal_pitch_deg <= -20.0:
            errs.append(f"gimbal_pitch_deg {self.gimbal_pitch_deg} outside -90..-20 (must look down)")
        if not 0 < self.banner_depth_m <= self.banner_width_m:
            errs.append(f"need 0 < banner_depth_m ({self.banner_depth_m}) <= banner_width_m ({self.banner_width_m})")
        if not 0.1 <= self.size_tol_frac <= 1.0:
            errs.append(f"size_tol_frac {self.size_tol_frac} outside 0.1..1.0")
        if self.align_tol_m <= 0 or self.arrive_tol_m <= 0:
            errs.append("align_tol_m and arrive_tol_m must be > 0")
        for pre in ("", "low_"):
            close, dist = getattr(self, pre + "too_close_m"), getattr(self, pre + "align_dist_m")
            if not 0.5 <= close < dist <= self.max_ground_range_m:
                errs.append(f"need 0.5 <= {pre}too_close_m ({close}) < {pre}align_dist_m ({dist}) "
                            f"<= max_ground_range_m ({self.max_ground_range_m})")
            if not 0 < self.approach_tol_m < dist - close:
                errs.append(f"approach_tol_m {self.approach_tol_m} must be > 0 and < "
                            f"{pre}align_dist_m - {pre}too_close_m")
        if not 0 <= self.offset_dist_m <= 3.0:
            errs.append(f"offset_dist_m {self.offset_dist_m} outside 0..3 m")
        if not -90.0 <= self.offset_left_deg <= 90.0:
            errs.append(f"offset_left_deg {self.offset_left_deg} outside -90..90 (no backwards offset)")
        if not HARD_MIN_ALT + 0.5 <= self.pass_alt <= self.alt:
            errs.append(f"pass_alt {self.pass_alt} outside {HARD_MIN_ALT + 0.5}..alt ({self.alt}) m")
        if not 0 < self.descend_speed <= HARD_MAX_VZ:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{HARD_MAX_VZ} m/s")
        if self.alt_tol_m <= 0:
            errs.append("alt_tol_m must be > 0")
        if errs:
            sys.exit("[!] Refusing config:\n    " + "\n    ".join(errs))


def parse_config():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_DRONE_CONFIG, help="JSON with a \"ground_banner\" section")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fly", action="store_true", help="REALLY send MAVLink commands")
    g.add_argument("--dry-run", action="store_true", help="(default) simulate the vehicle, print commands")
    ap.add_argument("--camera", help="override the camera source (RTSP URL, index or video file)")
    ap.add_argument("--loop-video", action="store_true", default=None, help="loop a video-file camera source")
    ap.add_argument("--display", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--record", help="write the overlay video here")
    args = ap.parse_args()

    cfg = GroundBannerConfig()
    defaults = {k: v for k, v in asdict(cfg).items() if k != "dry_run"}   # only --fly turns dry-run off
    try:
        for k, v in load_section("ground_banner", defaults, args.config).items():
            setattr(cfg, k, v)
    except (ValueError, json.JSONDecodeError) as e:
        sys.exit(f"[!] {args.config}: {e}")
    base = os.path.dirname(os.path.abspath(args.config))     # relative paths in the file: next to the file
    for k in ("detector_config", "calib", "log_dir"):
        if getattr(cfg, k) and not os.path.isabs(getattr(cfg, k)):
            setattr(cfg, k, os.path.normpath(os.path.join(base, getattr(cfg, k))))
    for k in ("camera", "loop_video", "display", "record"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    cfg.dry_run = not args.fly
    cfg.validate()
    return cfg


# =====================================================================
# GROUND GEOMETRY
# =====================================================================
class GroundProjector:
    """Image pixel -> point on flat ground, metres (forward, right) of the drone.
    Assumes the gimbal holds the camera level in roll, pitched down by a known angle, yaw = nose."""

    def __init__(self, calib_path, hfov_deg, log):
        self.log, self.hfov = log, hfov_deg
        self.K0 = self.D = self.size0 = None
        if calib_path and os.path.exists(calib_path):
            with open(calib_path) as f:
                c = json.load(f)
            self.K0 = np.array(c["camera_matrix"], dtype=np.float64)
            self.D = np.array(c["dist_coeffs"], dtype=np.float64)
            self.size0 = (c["image_width"], c["image_height"])
            log.info(f"camera calibration {calib_path} ({self.size0[0]}x{self.size0[1]})")
        else:
            log.warning(f"no calibration {calib_path!r} - pinhole model with HFOV {hfov_deg} deg")
        self._size, self._K = None, None

    def K(self, w, h):
        if self._size != (w, h):
            if self.K0 is not None:
                sx, sy = w / self.size0[0], h / self.size0[1]
                if abs(sx - sy) > 0.01:
                    self.log.warning(f"stream {w}x{h} has another aspect than the calibration "
                                     f"{self.size0[0]}x{self.size0[1]} - ground distances will be off")
                K = self.K0.copy()
                K[0] *= sx
                K[1] *= sy
            else:
                f = (w / 2.0) / math.tan(math.radians(self.hfov) / 2.0)
                K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)
            self._size, self._K = (w, h), K
        return self._K

    def ground(self, u, v, w, h, alt, pitch_down_deg):
        """(forward, right) in metres, or None if the pixel is at / above the horizon."""
        K = self.K(w, h)
        if self.D is not None:
            xn, yn = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, self.D)[0, 0]
        else:
            xn, yn = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        p = math.radians(pitch_down_deg)
        fwd = math.cos(p) - yn * math.sin(p)          # camera ray (xn, yn, 1) in the level body frame
        down = math.sin(p) + yn * math.cos(p)
        if down <= 0.05:
            return None
        t = alt / down
        return t * fwd, t * xn


# =====================================================================
# MISSION
# =====================================================================
CSV_COLUMNS = ["t_wall", "t_mission", "frame_age", "new_frame", "state", "detected", "confirmed", "confidence",
               "aspect", "meas_fwd_m", "meas_right_m", "banner_n", "banner_e", "err_fwd_m", "err_right_m",
               "vx", "vy", "vz", "mode", "alt", "heading", "lx", "ly", "dist_home", "note"]


class GroundBannerMission(gba.Mission):
    """green_banner_align.Mission with the ground-banner states. The base class keeps the main loop,
    freshness gates, pilot check, preflight, takeoff, DONE (hold, LAND), emergency and display."""

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.csv_f.seek(0)                           # own CSV columns instead of the base ones
        self.csv_f.truncate()
        self.csv.writerow(CSV_COLUMNS)
        self.proj = GroundProjector(cfg.calib, cfg.camera_hfov_deg, log)
        self.home = None                             # (N, E) where SEARCH started
        self.banner = None                           # smoothed banner centre (N, E)
        self.meas = None                             # latest measurement (forward, right) m
        self.err = None                              # (forward, right) m to the current goal
        self.goal = None                             # PASS end point (N, E)
        self.backing = False                         # APPROACH: flying backwards (banner was too close)
        self.offset_done = False                     # OFFSET is flown once, right after takeoff
        self.offset_goal = None                      # OFFSET end point (N, E)

    # ------------------------------------------------------------ geometry helpers
    def dist_home(self):
        if self.home is None:
            return 0.0
        return math.hypot(self.drone.lx - self.home[0], self.drone.ly - self.home[1])

    def body_error(self, n, e):
        """(forward, right) metres from the drone to the NED point (n, e), using the current heading."""
        d = self.drone
        h = math.radians(d.heading)
        dn, de = n - d.lx, e - d.ly
        return dn * math.cos(h) + de * math.sin(h), -dn * math.sin(h) + de * math.cos(h)

    def accept_candidate(self, quad, touches, size):
        """Detector gate: project the candidate's 4 corners onto the ground and compare its size in METRES
        with banner_width_m x banner_depth_m. The image aspect alone cannot tell a small green object from the
        banner. A candidate cut off by the image edge is only checked for being too big."""
        c, d = self.cfg, self.drone
        if not c.size_check or d is None or d.rel_alt < 0.5:
            return True, ""
        frame_w, frame_h = size
        pts = [self.proj.ground(u, v, frame_w, frame_h, d.rel_alt, -c.gimbal_pitch_deg) for u, v in quad]
        if any(p is None for p in pts):
            return False, "size: above horizon"
        side = [math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        a, b = (side[0] + side[2]) / 2.0, (side[1] + side[3]) / 2.0
        long_m, short_m = max(a, b), min(a, b)
        lo, hi = 1.0 - c.size_tol_frac, 1.0 + c.size_tol_frac
        if long_m > hi * c.banner_width_m or short_m > hi * c.banner_depth_m:
            return False, f"big {long_m:.2f}x{short_m:.2f}m"
        cut = any(touches.values())
        if not cut and (long_m < lo * c.banner_width_m or short_m < lo * c.banner_depth_m):
            return False, f"small {long_m:.2f}x{short_m:.2f}m"
        return True, ""

    def measure(self):
        """Fresh detection -> ground point -> smoothed banner position in NED."""
        r, d, c = self.res, self.drone, self.cfg
        if r is None or not r.detected:
            return
        if r.touches.get("bottom"):
            # cut off by the bottom of the image: the centroid of the visible part lies too far ahead
            self.meas = None
            return
        frame_h, frame_w = r.frame_center[1] * 2, r.frame_center[0] * 2
        g = self.proj.ground(r.center[0], r.center[1], frame_w, frame_h, d.rel_alt, -c.gimbal_pitch_deg)
        if g is None or math.hypot(*g) > c.max_ground_range_m:
            self.meas = None
            return
        self.meas = g
        f, rt = g
        h = math.radians(d.heading)
        n = d.lx + f * math.cos(h) - rt * math.sin(h)
        e = d.ly + f * math.sin(h) + rt * math.cos(h)
        if self.banner is None:
            self.banner = (n, e)
        else:
            a = c.pos_ema_alpha
            self.banner = (a * n + (1 - a) * self.banner[0], a * e + (1 - a) * self.banner[1])

    def approach_dists(self):
        """(align_dist, too_close) for the current altitude: the low pair once down at pass_alt."""
        c = self.cfg
        if self.drone.rel_alt <= c.pass_alt + c.alt_tol_m:
            return c.low_align_dist_m, c.low_too_close_m
        return c.align_dist_m, c.too_close_m

    def banner_lost(self):
        """Lost in APPROACH / ALIGN: search again (at the current altitude) or land if the distance is used up."""
        self.zero()
        if self.dist_home() < self.cfg.search_max_dist:
            self.banner = None
            self.set_state(SEARCH, f"banner lost during {self.state}")
        else:
            self.set_state(DONE, f"banner lost during {self.state}, search distance used up")

    def lateral_vy(self, right_err, dt):
        c = self.cfg
        e = 0.0 if abs(right_err) <= c.align_deadband_m else right_err - math.copysign(c.align_deadband_m, right_err)
        return slew(self.vy, clamp(c.kp_vy * e, -c.max_vy, c.max_vy), c.vy_accel * dt)

    # ------------------------------------------------------------ states
    def preflight(self):
        super().preflight()
        if self.drone.heading is None:
            raise Abort("no heading in GLOBAL_POSITION_INT - cannot place the banner on the ground")
        c = self.cfg
        if c.set_gimbal and str(c.camera).startswith("rtsp"):
            self.gimbal = gba.GimbalKeeper(c.gimbal_pitch_deg, c.gimbal_check_s, self.log)
            self.log.info(f"gimbal: re-commanding pitch {c.gimbal_pitch_deg} deg every {c.gimbal_check_s} s "
                          f"for the whole flight")

    def on_enter(self, s):
        d = self.drone
        if s == SEARCH:
            self.zero()
            if self.home is None:
                self.home = (d.lx, d.ly)
            self.log.info(f"SEARCH: forward at {self.cfg.search_speed} m/s until "
                          f"{self.cfg.search_max_dist} m from the takeoff point")
        elif s == OFFSET:
            self.offset_done = True
            c, h = self.cfg, math.radians(d.heading)
            f = c.offset_dist_m * math.cos(math.radians(c.offset_left_deg))
            rt = -c.offset_dist_m * math.sin(math.radians(c.offset_left_deg))
            self.offset_goal = (d.lx + f * math.cos(h) - rt * math.sin(h), d.ly + f * math.sin(h) + rt * math.cos(h))
            self.log.info(f"OFFSET: {c.offset_dist_m} m at {c.offset_left_deg} deg left of the nose "
                          f"({f:.2f} m forward, {-rt:.2f} m left), heading held")
        elif s == APPROACH:
            self.backing = False
        elif s == ALIGN:
            self.aligned_count = 0
        elif s == DESCEND:
            self.log.info(f"DESCEND: {self.drone.rel_alt:.2f} m -> {self.cfg.pass_alt} m, holding over the ground")
        elif s == PASS:
            b, h = self.banner, math.radians(d.heading)
            self.goal = (b[0] + self.cfg.pass_beyond_m * math.cos(h), b[1] + self.cfg.pass_beyond_m * math.sin(h))
            self.log.info(f"PASS: banner at N {b[0]:.2f} E {b[1]:.2f}, landing point N {self.goal[0]:.2f} "
                          f"E {self.goal[1]:.2f} ({self.cfg.pass_beyond_m} m past)")
        elif s == DONE:
            self.zero()

    def step(self, dt):
        """One state-machine tick on a fresh frame. Returns True when the mission is finished."""
        c, trk, d = self.cfg, self.trk, self.drone
        self.err = None

        off = self.gimbal.off_for() if self.gimbal is not None else 0.0
        if off > 0 and self.state != DONE:
            # every ground position assumes this gimbal pitch: hold, measure nothing until it is back
            if off > c.gimbal_lost_abort_s:
                self.set_state(DONE, f"camera not at {c.gimbal_pitch_deg} deg for {off:.1f} s "
                                     f"(pitch {self.gimbal.pitch:.1f} deg) - landing in place")
                return False
            self.zero(f"camera not at {c.gimbal_pitch_deg} deg (pitch {self.gimbal.pitch:.1f} deg): "
                      f"holding, re-commanding")
            return False

        if trk.fresh and self.state != PASS:        # PASS flies to the point measured while hovering
            self.measure()

        if self.state == SEARCH and not self.offset_done and c.offset_dist_m > 0:
            self.set_state(OFFSET, f"airborne at {d.rel_alt:.1f} m")

        if self.state == OFFSET:
            if self.elapsed() > c.offset_timeout_s:
                self.set_state(DONE, f"offset timeout {c.offset_timeout_s} s")
                return False
            self.err = self.body_error(*self.offset_goal)
            fwd, right = self.err
            dist = math.hypot(fwd, right)
            if dist <= c.arrive_tol_m:
                self.zero()
                self.set_state(SEARCH, f"offset done ({dist:.2f} m from the offset point)")
                return False
            v = clamp(c.kp_pass * dist, c.min_pass_speed, c.offset_speed)
            self.send(slew(self.vx, v * fwd / dist, c.vx_accel * dt),
                      slew(self.vy, v * right / dist, c.vy_accel * dt), 0.0)
            self.note = f"offset: {dist:.2f} m to go"
            return False

        if self.state == SEARCH:
            if trk.lost:
                self.banner = None                  # forget single-frame false hits seen while searching
            if trk.confirmed and self.banner is not None:
                self.set_state(APPROACH, f"banner confirmed, {self.meas[0] if self.meas else 0:.1f} m ahead")
                self.zero()
                return False
            r = self.res
            if trk.confirmed and r is not None and r.detected and r.touches.get("bottom"):
                # seen but cut off by the image bottom: too close to measure -> back up until fully in view
                self.send(slew(self.vx, -c.backup_speed, c.vx_accel * dt), 0.0, 0.0)
                self.note = "search: banner at the image bottom (too close) - backing up"
                return False
            if self.dist_home() >= c.search_max_dist:
                self.set_state(DONE, f"banner not seen within {c.search_max_dist} m - landing")
                return False
            target = 0.0 if trk.fresh else c.search_speed      # candidate seen: stop while it is confirmed
            self.send(slew(self.vx, target, c.vx_accel * dt), 0.0, 0.0)
            self.note = f"search {self.dist_home():.1f}/{c.search_max_dist} m"
            return False

        if self.state == APPROACH:
            if trk.lost and not self.backing:       # backing up: the banner may be below the image, keep going
                self.banner_lost()
                return False
            if self.elapsed() > c.approach_timeout_s:
                self.set_state(DONE, f"approach timeout {c.approach_timeout_s} s")
                return False
            self.err = self.body_error(*self.banner)
            fwd, right = self.err
            align_dist, too_close = self.approach_dists()
            if fwd < too_close and not self.backing:
                self.backing = True
                self.log.info(f"APPROACH: banner {fwd:.2f} m ahead < {too_close} m - backing up "
                              f"to {align_dist} m")
            if self.backing and fwd < align_dist - c.approach_tol_m:
                vx_t = -clamp(c.kp_approach * (align_dist - fwd), c.min_pass_speed, c.backup_speed)
                self.send(slew(self.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt), 0.0)
                self.note = f"approach: backing up, banner {fwd:.2f} m ahead"
                return False
            self.backing = False
            if fwd > align_dist + c.approach_tol_m:
                vx_t = clamp(c.kp_approach * (fwd - align_dist), c.min_pass_speed, c.approach_speed)
                self.send(slew(self.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt), 0.0)
                self.note = f"approach: banner {fwd:.2f} m ahead"
                return False
            if trk.lost:                             # backed up, but it never came back into view
                self.banner_lost()
                return False
            self.zero()
            self.set_state(ALIGN, f"banner {fwd:.2f} m ahead")
            return False

        if self.state == ALIGN:
            if trk.lost:
                self.banner_lost()
                return False
            if self.elapsed() > c.align_timeout_s:
                self.set_state(DONE, f"align timeout {c.align_timeout_s} s")
                return False
            if not trk.fresh:
                self.zero("align: missed frame, holding")
                return False
            self.err = self.body_error(*self.banner)
            right = self.err[1]
            self.send(slew(self.vx, 0.0, c.vx_accel * dt), self.lateral_vy(right, dt), 0.0)
            self.aligned_count = self.aligned_count + 1 if abs(right) < c.align_tol_m else 0
            self.note = f"align: banner {self.err[0]:.2f} m ahead, {right:+.2f} m right"
            if self.aligned_count >= c.align_frames:
                if d.rel_alt > c.pass_alt + c.alt_tol_m:
                    self.set_state(DESCEND, f"centred at {d.rel_alt:.2f} m, cross-track {right:+.2f} m")
                    return False
                b = self.banner
                goal_from_home = math.hypot(b[0] - self.home[0], b[1] - self.home[1]) + c.pass_beyond_m
                if goal_from_home > c.max_total_dist:
                    self.set_state(DONE, f"landing point {goal_from_home:.1f} m from takeoff > "
                                         f"max_total_dist {c.max_total_dist} m - landing here")
                    return False
                self.set_state(PASS, f"centred for {self.aligned_count} frames, cross-track {right:+.2f} m")
            return False

        if self.state == DESCEND:
            if self.elapsed() > c.descend_timeout_s:
                self.set_state(DONE, f"descend timeout {c.descend_timeout_s} s at {d.rel_alt:.2f} m")
                return False
            alt_err = d.rel_alt - c.pass_alt
            if alt_err <= c.alt_tol_m:
                self.zero()
                self.set_state(APPROACH, f"at {d.rel_alt:.2f} m - approach to {c.low_align_dist_m} m, align again")
                return False
            # hold the stored banner position straight ahead while going down
            self.err = self.body_error(*self.banner)
            vz = clamp(c.kp_alt * alt_err, 0.05, c.descend_speed)
            self.send(slew(self.vx, 0.0, c.vx_accel * dt), self.lateral_vy(self.err[1], dt), 0.0, vz)
            self.note = f"descend: {d.rel_alt:.2f} m -> {c.pass_alt} m"
            return False

        if self.state == PASS:
            if self.elapsed() > c.pass_timeout_s:
                self.set_state(DONE, f"pass timeout {c.pass_timeout_s} s")
                return False
            if self.dist_home() > c.max_total_dist:
                self.set_state(DONE, f"max_total_dist {c.max_total_dist} m reached")
                return False
            # the end point is NOT refined here: measured while moving, the banner drifts ahead (frame delay)
            # and is cut off by the image bottom near the end; the ALIGN hover estimate is the accurate one
            self.err = self.body_error(*self.goal)
            fwd, right = self.err
            if fwd <= c.arrive_tol_m:
                self.set_state(DONE, f"{c.pass_beyond_m} m past the banner (cross-track {right:+.2f} m)")
                return False
            vx_t = clamp(c.kp_pass * fwd, c.min_pass_speed, c.pass_speed)
            self.send(slew(self.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt), 0.0)
            self.note = f"pass: {fwd:.2f} m to go, {right:+.2f} m right" + ("" if trk.fresh else " (banner out of view)")
            return False

        return super().step(dt)                        # DONE: hold done_hold_s, then LAND

    # ------------------------------------------------------------ logging
    def log_row(self, now, age, new_frame):
        r, t, d = self.res, self.trk, self.drone
        det = r is not None and r.detected
        f2 = lambda v: "" if v is None else f"{v:.2f}"
        self.csv.writerow([
            f"{now:.3f}", f"{now - self.t_start:.3f}", f"{age:.3f}", int(new_frame), self.state, int(det),
            int(t.confirmed), f"{r.confidence:.3f}" if det else "", f"{r.aspect:.2f}" if det else "",
            f2(self.meas[0] if self.meas else None), f2(self.meas[1] if self.meas else None),
            f2(self.banner[0] if self.banner else None), f2(self.banner[1] if self.banner else None),
            f2(self.err[0] if self.err else None), f2(self.err[1] if self.err else None),
            f"{self.vx:.3f}", f"{self.vy:.3f}", f"{self.vz:.3f}", d.flightmode, f"{d.rel_alt:.2f}",
            "" if d.heading is None else f"{d.heading:.1f}", f"{d.lx:.2f}", f"{d.ly:.2f}",
            f"{self.dist_home():.2f}", self.note])


def main():
    cfg = parse_config()
    log = setup_logging(cfg.log_dir)
    log.info("config: " + json.dumps(asdict(cfg)))
    if not cfg.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    from drone_control import PilotTookOver
    m = GroundBannerMission(cfg, log)
    try:
        m.run()
        log.info("mission finished")
    except PilotTookOver as e:
        log.warning(f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent.")
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
    finally:
        m.close()


if __name__ == "__main__":
    main()
