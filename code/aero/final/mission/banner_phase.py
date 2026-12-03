"""
banner_phase.py  --  SAE AeroTHON 2026, Team VaanYukthi
Banner lying FLAT on the ground (green: steps 3-4, blue: step 11). The ground_banner_pass.py state machine as a
phase of the final mission; only the colour (detector_config) and the offset differ between the two banners.

    OFFSET -> SEARCH -> APPROACH -> ALIGN -> DESCEND -> APPROACH -> ALIGN -> PASS -> outcome "passed"
                 |   ^       |         |
  not seen ------+   +--lost-+---------+          (failures -> outcome "failed: why", the mission decides)

  OFFSET    once, at the start: fly offset_dist_m in the direction offset_left_deg left of the nose (heading
            held). Green: 1.5 m at 45 deg forward-left. Blue: 0 = skipped.
  SEARCH    creep forward; stop while a candidate is being confirmed; cut off by the image bottom -> back up.
            Not seen within search_max_dist of the phase start -> failed.
  APPROACH  banner further than align_dist_m + approach_tol_m -> forward; closer than too_close_m -> back up.
            At pass_alt the low_align_dist_m / low_too_close_m pair is used (the camera sees closer).
  ALIGN     slide sideways (heading held) until the banner is straight ahead (|cross-track| < align_tol_m
            for align_frames frames).
  DESCEND   after the first ALIGN: down to pass_alt holding the banner straight ahead, then APPROACH + ALIGN again.
  PASS      fly over the banner to pass_beyond_m past its centre (measured while hovering in ALIGN, not refined).
            The mission then continues (corridor / RTL) instead of landing.

Where is the banner? The camera looks forward-down (gimbal -45 deg). The banner's centre pixel is undistorted with
the A8 mini calibration, turned into a ray and intersected with flat ground at the current altitude -> metres
forward / right of the drone -> a fixed point in LOCAL_POSITION_NED (smoothed). Detections touching the image
bottom are never used for the position.
"""
import json
import math
import os
import time

import cv2
import numpy as np

from banner_detector import BannerDetector, BannerTracker, DetectorConfig, draw_overlay
from phases import Phase
from util import clamp, slew

OFFSET, SEARCH, APPROACH, ALIGN, DESCEND, PASS = "OFFSET", "SEARCH", "APPROACH", "ALIGN", "DESCEND", "PASS"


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


class BannerPhase(Phase):
    def __init__(self, m, cfg, name):
        super().__init__(m)
        self.NAME = name
        self.c = cfg
        self.det = BannerDetector(DetectorConfig.load(cfg.detector_config))
        self.trk = BannerTracker(cfg.confirm_frames, cfg.lost_frames, cfg.ema_alpha)
        self.proj = GroundProjector(cfg.calib, cfg.camera_hfov_deg, m.log)
        self.res = None
        self.home = None                             # (N, E) where the phase started
        self.banner = None                           # smoothed banner centre (N, E)
        self.meas = None                             # latest measurement (forward, right) m
        self.err = None                              # (forward, right) m to the current goal
        self.goal = None                             # PASS end point (N, E)
        self.backing = False
        self.offset_goal = None
        self.aligned_count = 0

    # ------------------------------------------------------------ phase interface
    def start(self):
        m, c, d = self.m, self.c, self.m.drone
        m.vision.set_mode("off")                     # the CPU is left to the banner detector
        m.gimbal_target(c.gimbal_pitch_deg)
        self.home = (d.lx, d.ly)
        self.t_phase0 = time.time()
        self.log.info(f"{self.NAME}: detector {c.detector_config}, gimbal {c.gimbal_pitch_deg} deg, "
                      f"at {d.rel_alt:.1f} m, heading {d.heading:.0f} deg")
        if c.offset_dist_m > 0:
            self.set_state(OFFSET, f"airborne at {d.rel_alt:.1f} m")
        else:
            self.set_state(SEARCH, f"no offset - searching at {d.rel_alt:.1f} m")

    def uses_camera(self):
        return self.state != PASS                    # PASS flies to the point measured while hovering

    def holds_for_gimbal(self):
        return self.state != PASS

    def set_state(self, new, reason):
        super().set_state(new, reason)
        d, c = self.m.drone, self.c
        if new == SEARCH:
            self.m.zero()
            self.log.info(f"{self.NAME} SEARCH: forward at {c.search_speed} m/s until {c.search_max_dist} m "
                          f"from the phase start")
        elif new == OFFSET:
            h = math.radians(d.heading)
            f = c.offset_dist_m * math.cos(math.radians(c.offset_left_deg))
            rt = -c.offset_dist_m * math.sin(math.radians(c.offset_left_deg))
            self.offset_goal = (d.lx + f * math.cos(h) - rt * math.sin(h), d.ly + f * math.sin(h) + rt * math.cos(h))
            self.log.info(f"{self.NAME} OFFSET: {c.offset_dist_m} m at {c.offset_left_deg} deg left of the nose "
                          f"({f:.2f} m forward, {-rt:.2f} m left), heading held")
        elif new == APPROACH:
            self.backing = False
        elif new == ALIGN:
            self.aligned_count = 0
        elif new == DESCEND:
            self.log.info(f"{self.NAME} DESCEND: {d.rel_alt:.2f} m -> {c.pass_alt} m, holding over the ground")
        elif new == PASS:
            b, h = self.banner, math.radians(d.heading)
            self.goal = (b[0] + c.pass_beyond_m * math.cos(h), b[1] + c.pass_beyond_m * math.sin(h))
            self.log.info(f"{self.NAME} PASS: banner at N {b[0]:.2f} E {b[1]:.2f}, end point N {self.goal[0]:.2f} "
                          f"E {self.goal[1]:.2f} ({c.pass_beyond_m} m past)")

    # ------------------------------------------------------------ geometry helpers
    def dist_home(self):
        return math.hypot(self.m.drone.lx - self.home[0], self.m.drone.ly - self.home[1])

    def measure(self):
        """Fresh detection -> ground point -> smoothed banner position in NED."""
        r, d, c = self.res, self.m.drone, self.c
        if r is None or not r.detected:
            return
        if r.touches.get("bottom"):
            self.meas = None                         # cut off by the image bottom: centroid too far ahead
            return
        frame_h, frame_w = r.frame_center[1] * 2, r.frame_center[0] * 2
        g = self.proj.ground(r.center[0], r.center[1], frame_w, frame_h, d.rel_alt, -c.gimbal_pitch_deg)
        if g is None or math.hypot(*g) > c.max_ground_range_m:
            self.meas = None
            return
        self.meas = g
        n, e = self.m.to_ned(*g)
        if self.banner is None:
            self.banner = (n, e)
        else:
            a = c.pos_ema_alpha
            self.banner = (a * n + (1 - a) * self.banner[0], a * e + (1 - a) * self.banner[1])

    def approach_dists(self):
        c = self.c
        if self.m.drone.rel_alt <= c.pass_alt + c.alt_tol_m:
            return c.low_align_dist_m, c.low_too_close_m
        return c.align_dist_m, c.too_close_m

    def banner_lost(self):
        self.m.zero()
        if self.dist_home() < self.c.search_max_dist:
            self.banner = None
            self.set_state(SEARCH, f"banner lost during {self.state}")
            return None
        return f"failed: banner lost during {self.state}, search distance used up"

    def lateral_vy(self, right_err, dt):
        c, m = self.c, self.m
        e = 0.0 if abs(right_err) <= c.align_deadband_m else right_err - math.copysign(c.align_deadband_m, right_err)
        return slew(m.vy, clamp(c.kp_vy * e, -c.max_vy, c.max_vy), c.vy_accel * dt)

    def send(self, vx, vy, vz=0.0):
        """Banner phases: every axis within the banner speed limits (ground_banner_pass.py)."""
        c = self.c
        self.m.send(clamp(vx, -1.0, 1.0), clamp(vy, -1.0, 1.0), clamp(vz, 0.0, c.descend_speed))

    # ------------------------------------------------------------ state machine
    def step(self, dt):
        m, c, trk, d = self.m, self.c, self.trk, self.m.drone
        if time.time() - self.t_phase0 > c.phase_timeout_s:
            m.zero()
            return f"failed: phase timeout {c.phase_timeout_s} s"
        if self.state != PASS:
            if not m.new_frame:
                m.resend()                           # keep the setpoint stream alive until a new frame
                return None
            self.res = self.det.detect(m.frame)
            trk.update(self.res)
        self.err = None
        if trk.fresh and self.state != PASS:
            self.measure()

        if self.state == OFFSET:
            if self.elapsed() > c.offset_timeout_s:
                return f"failed: offset timeout {c.offset_timeout_s} s"
            self.err = m.body_error(*self.offset_goal)
            fwd, right = self.err
            dist = math.hypot(fwd, right)
            if dist <= c.arrive_tol_m:
                m.zero()
                self.set_state(SEARCH, f"offset done ({dist:.2f} m from the offset point)")
                return None
            v = clamp(c.kp_pass * dist, c.min_pass_speed, c.offset_speed)
            self.send(slew(m.vx, v * fwd / dist, c.vx_accel * dt), slew(m.vy, v * right / dist, c.vy_accel * dt))
            self.note = f"offset: {dist:.2f} m to go"
            return None

        if self.state == SEARCH:
            if trk.lost:
                self.banner = None                   # forget single-frame false hits seen while searching
            if trk.confirmed and self.banner is not None:
                self.set_state(APPROACH, f"banner confirmed, {self.meas[0] if self.meas else 0:.1f} m ahead")
                m.zero()
                return None
            r = self.res
            if trk.confirmed and r is not None and r.detected and r.touches.get("bottom"):
                self.send(slew(m.vx, -c.backup_speed, c.vx_accel * dt), 0.0)
                self.note = "search: banner at the image bottom (too close) - backing up"
                return None
            if self.dist_home() >= c.search_max_dist:
                m.zero()
                return f"failed: banner not seen within {c.search_max_dist} m"
            target = 0.0 if trk.fresh else c.search_speed       # candidate seen: stop while it is confirmed
            self.send(slew(m.vx, target, c.vx_accel * dt), 0.0)
            self.note = f"search {self.dist_home():.1f}/{c.search_max_dist} m"
            return None

        if self.state == APPROACH:
            if trk.lost and not self.backing:       # backing up: the banner may be below the image, keep going
                return self.banner_lost()
            if self.elapsed() > c.approach_timeout_s:
                return f"failed: approach timeout {c.approach_timeout_s} s"
            self.err = m.body_error(*self.banner)
            fwd, right = self.err
            align_dist, too_close = self.approach_dists()
            if fwd < too_close and not self.backing:
                self.backing = True
                self.log.info(f"{self.NAME} APPROACH: banner {fwd:.2f} m ahead < {too_close} m - backing up "
                              f"to {align_dist} m")
            if self.backing and fwd < align_dist - c.approach_tol_m:
                vx_t = -clamp(c.kp_approach * (align_dist - fwd), c.min_pass_speed, c.backup_speed)
                self.send(slew(m.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt))
                self.note = f"approach: backing up, banner {fwd:.2f} m ahead"
                return None
            self.backing = False
            if fwd > align_dist + c.approach_tol_m:
                vx_t = clamp(c.kp_approach * (fwd - align_dist), c.min_pass_speed, c.approach_speed)
                self.send(slew(m.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt))
                self.note = f"approach: banner {fwd:.2f} m ahead"
                return None
            if trk.lost:                             # backed up, but it never came back into view
                return self.banner_lost()
            m.zero()
            self.set_state(ALIGN, f"banner {fwd:.2f} m ahead")
            return None

        if self.state == ALIGN:
            if trk.lost:
                return self.banner_lost()
            if self.elapsed() > c.align_timeout_s:
                return f"failed: align timeout {c.align_timeout_s} s"
            if not trk.fresh:
                m.zero("align: missed frame, holding")
                return None
            self.err = m.body_error(*self.banner)
            right = self.err[1]
            self.send(slew(m.vx, 0.0, c.vx_accel * dt), self.lateral_vy(right, dt))
            self.aligned_count = self.aligned_count + 1 if abs(right) < c.align_tol_m else 0
            self.note = f"align: banner {self.err[0]:.2f} m ahead, {right:+.2f} m right"
            if self.aligned_count >= c.align_frames:
                if d.rel_alt > c.pass_alt + c.alt_tol_m:
                    self.set_state(DESCEND, f"centred at {d.rel_alt:.2f} m, cross-track {right:+.2f} m")
                    return None
                b = self.banner
                goal_from_home = math.hypot(b[0] - self.home[0], b[1] - self.home[1]) + c.pass_beyond_m
                if goal_from_home > c.max_total_dist:
                    m.zero()
                    return (f"failed: end point {goal_from_home:.1f} m from the phase start > "
                            f"max_total_dist {c.max_total_dist} m")
                self.set_state(PASS, f"centred for {self.aligned_count} frames, cross-track {right:+.2f} m")
            return None

        if self.state == DESCEND:
            if self.elapsed() > c.descend_timeout_s:
                return f"failed: descend timeout {c.descend_timeout_s} s at {d.rel_alt:.2f} m"
            alt_err = d.rel_alt - c.pass_alt
            if alt_err <= c.alt_tol_m:
                m.zero()
                self.set_state(APPROACH, f"at {d.rel_alt:.2f} m - approach to {c.low_align_dist_m} m, align again")
                return None
            self.err = m.body_error(*self.banner)    # hold the stored banner position straight ahead going down
            vz = clamp(c.kp_alt * alt_err, 0.05, c.descend_speed)
            self.send(slew(m.vx, 0.0, c.vx_accel * dt), self.lateral_vy(self.err[1], dt), vz)
            self.note = f"descend: {d.rel_alt:.2f} m -> {c.pass_alt} m"
            return None

        if self.state == PASS:
            if self.elapsed() > c.pass_timeout_s:
                return f"failed: pass timeout {c.pass_timeout_s} s"
            if self.dist_home() > c.max_total_dist:
                m.zero()
                return f"failed: max_total_dist {c.max_total_dist} m reached in PASS"
            # the end point is NOT refined here: measured while moving, the banner drifts ahead (frame delay)
            # and is cut off by the image bottom near the end; the ALIGN hover estimate is the accurate one
            self.err = m.body_error(*self.goal)
            fwd, right = self.err
            if fwd <= c.arrive_tol_m:
                m.zero()
                self.log.info(f"{self.NAME}: {c.pass_beyond_m} m past the banner (cross-track {right:+.2f} m)")
                return "passed"
            vx_t = clamp(c.kp_pass * fwd, c.min_pass_speed, c.pass_speed)
            self.send(slew(m.vx, vx_t, c.vx_accel * dt), self.lateral_vy(right, dt))
            self.note = f"pass: {fwd:.2f} m to go, {right:+.2f} m right"
            return None
        return None

    def draw(self, frame):
        if self.res is None:
            return frame.copy()
        return draw_overlay(frame, self.res, self.trk, None, [])
