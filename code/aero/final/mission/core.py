"""
core.py  --  SAE AeroTHON 2026, Team VaanYukthi
The final mission: ONE MAVLink link, ONE camera stream, ONE loop at loop_hz, phases run one after another.

    PREFLIGHT -> TAKEOFF 5 m -> START_HOVER
      -> REGISTER       straight up to 2 m; QR seen -> hover, 8 sharp views = reference QR
      -> GREEN_BANNER   45 deg offset, search, approach, align, descend to 2 m, align, pass 1 m beyond
      -> CORRIDOR       straight 10 m at 2 m, banner detection off
      -> SKYSCAN        climb to SEARCH_ALT_M, zigzag with live red-zone avoidance; a QR on the way:
                          approach + check it; wrong -> back to the point, continue; right -> QR_DROP
      -> QR_DROP        align over it, straight down to 2 m, drop the payload, climb back
      -> CORNER4        fly to fence corner 4 (around red zones), descend to 5 m
      -> BLUE_BANNER    same as the green banner (no offset)
      -> RTL

Every tick (safety layer, same rules as the green banner / final QR / SkyScan scripts):
  * pilot changed mode or radio failsafe   -> stop, send NOTHING more (PilotTookOver)
  * disarmed / vision thread dead          -> abort
  * GPS 3D fix lost                        -> stop commanding, change nothing (ArduPilot failsafes act)
  * battery: NOT checked here -- the FC's battery failsafe (Mission Planner) changes the mode, which is the
    first rule (pre-flight refuses to fly if BATT_FS_LOW_ACT is 0)
  * stale telemetry                       -> zero velocity; too long -> abort
  * stale camera / vision (phases that use them) -> zero velocity; too long -> abort
  * gimbal not at the pitch the phase needs -> hold; too long -> abort
  * mission timeout                        -> abort
Abort = zero velocity, then LAND (or hold: abort_action). SkyScan's own red-zone / fence / timeout aborts
switch to HOLD_MODE (skyscan/config.py, POSHOLD: the pilot takes over with the sticks), as in skyscan_mission.
Mode / arm / take-off commands are re-sent until the FC answers; a mode chosen by the pilot or an FC failsafe
is never overridden. The display (overlay, recording, window) runs in its own thread.
"""
import csv
import json
import math
import os
import queue
import threading
import time

import cv2
import numpy as np

import config as sky                         # skyscan/config.py
import geo_utils as G
from banner_detector import AMBER, RED, WHITE, put
from camera import Pose, PoseBuffer
from resources import Resources
from settings import HARD_MAX_ALT, HARD_MAX_CLIMB, HARD_MAX_DESCENT, HARD_MAX_SPEED, HARD_MIN_ALT
from util import Abort, LoiterAbort, StopCommanding, clamp

CSV_COLUMNS = ["t_wall", "t_mission", "phase", "state", "mode", "alt", "heading", "lx", "ly", "lat", "lon", "gs",
               "vx", "vy", "vz", "frame_age", "gimbal_pitch", "zones", "batt_v", "note"]


class Display:
    """Background thread: writes the overlay mp4, resizes and shows the window (imshow / waitKey). That work never
    holds up the control loop, and the window stays alive while the main thread waits (arming, take-off).
    submit() never blocks: if the thread falls behind, the picture is dropped. 'q' in the window sets .quit."""

    def __init__(self, name, show, record, fps, log):
        self.name, self.show, self.record, self.fps, self.log = name, show, record, fps, log
        self.q = queue.Queue(maxsize=30)
        self.quit = False
        self.writer = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, img, record=True):
        try:
            self.q.put_nowait((img, record))
        except queue.Full:
            pass

    def _run(self):
        shown = False
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.05)
                except queue.Empty:
                    if shown and cv2.waitKey(1) & 0xFF == ord("q"):     # keep the window alive while idle
                        self.quit = True
                    continue
                if item is None:
                    return
                img, record = item
                if self.record and record:
                    if self.writer is None:
                        self.writer = cv2.VideoWriter(self.record, cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                                      (img.shape[1], img.shape[0]))
                    self.writer.write(img)
                if self.show and self.q.empty():    # behind? show only the newest, but still write every one
                    if img.shape[1] > 1280:
                        img = cv2.resize(img, None, fx=1280 / img.shape[1], fy=1280 / img.shape[1])
                    cv2.imshow(self.name, img)
                    shown = True
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.quit = True
        except Exception as exc:                    # a display problem must never stop the flight
            self.log.error(f"display stopped: {exc!r}")
        finally:
            if self.writer is not None:
                self.writer.release()
            if shown:
                cv2.destroyAllWindows()

    def close(self):
        try:
            self.q.put(None, timeout=1.0)
        except queue.Full:
            pass
        self.thread.join(timeout=5.0)               # lets the overlay mp4 be finalised


class FinalMission:
    NAME = "final_mission"

    def __init__(self, st, log, dry_run, res=None):
        """res: Resources loaded once by run_mission.py (kept after the run), or None: this run loads its own
        in preflight() and closes them at the end."""
        self.st, self.log, self.dry_run = st, log, dry_run
        self.own_res = res is None
        self.res = res or Resources(st, log)
        self.go_given = False                       # True once GO was typed (the flight part started)
        self.drone = self.cam = self.vision = self.gimbal = self.spool = None
        self.fld = None                             # SkyScan Field (fence, lanes, LOCAL frame)
        self.red = None                             # RedZoneDetector
        self.ctl = None                             # SkyScan MissionController (zone map), from SKYSCAN on
        self.poses = PoseBuffer(1.0)
        self.ctl_t0, self.ctl_paused, self.pause_t = None, 0.0, None
        self.phase = None
        self.vx = self.vy = self.vz = 0.0           # last command, BODY frame (vz + = down)
        self.note = ""
        self.frame, self.frame_ts, self.new_frame = None, 0.0, False
        self.out, self.new_out, self._last_seq = None, False, 0
        self.ref_ned = None                         # (N, E) of the registered QR (LOCAL_POSITION_NED)
        self.rejected = []                          # (N, E) of QRs checked and found wrong
        self.ignored = []                           # (N, E) of QRs outside the field / inside a keep-out
        self.display = None                         # Display thread (created on first use)
        self._preview_ts = 0.0
        self.loop_fps = 0.0
        os.makedirs(st.mission.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(st.mission.log_dir, f"{self.NAME}_{stamp}.csv")
        self.csv_f = open(self.csv_path, "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(CSV_COLUMNS)
        self.t_start = time.time()
        self.t_airborne = None

    # =================================================================
    # geometry helpers
    # =================================================================
    def to_ned(self, fwd, right):
        """Body offset (forward, right) from the drone -> (north, east) in LOCAL_POSITION_NED."""
        d = self.drone
        h = math.radians(d.heading)
        return (d.lx + fwd * math.cos(h) - right * math.sin(h),
                d.ly + fwd * math.sin(h) + right * math.cos(h))

    def body_error(self, n, e):
        """(forward, right) metres from the drone to the NED point (n, e), using the current heading."""
        d = self.drone
        h = math.radians(d.heading)
        dn, de = n - d.lx, e - d.ly
        return dn * math.cos(h) + de * math.sin(h), -dn * math.sin(h) + de * math.cos(h)

    def dist_ned(self, p):
        return math.hypot(self.drone.lx - p[0], self.drone.ly - p[1])

    def pose(self):
        """SkyScan Pose in the field's LOCAL frame (from GLOBAL_POSITION_INT). The gimbal is 3-axis
        stabilised (GIMBAL_STABILIZED), so only the yaw is used by the ground projection."""
        d = self.drone
        p = self.fld.frame.latlon_to_local([d.lat, d.lon])
        v = self.fld.frame.ned_vec_to_local([d.vn, d.ve])
        return Pose(time.monotonic(), float(p[0]), float(p[1]), d.rel_alt, 0.0, 0.0, math.radians(d.heading),
                    float(v[0]), float(v[1]))

    def ned_to_local(self, n, e):
        """LOCAL_POSITION_NED point -> SkyScan LOCAL point (through the drone's own position)."""
        d = self.drone
        here = self.fld.frame.latlon_to_local([d.lat, d.lon])
        return here + self.fld.frame.ned_vec_to_local([n - d.lx, e - d.ly])

    def groundspeed(self):
        return math.hypot(self.drone.vn, self.drone.ve)

    def qr_excluded(self, fwd, right):
        """Vision thread: True for the registered QR, QRs found wrong, and QRs ignored (outside the field)."""
        if self.drone is None or self.drone.heading is None:
            return False
        n, e = self.to_ned(fwd, right)
        if self.ref_ned is not None and math.hypot(n - self.ref_ned[0], e - self.ref_ned[1]) \
                < self.st.qr.reference_exclude_radius_m:
            return True
        r = self.st.qr_check.reject_radius_m
        return any(math.hypot(n - p[0], e - p[1]) < r for p in self.rejected + self.ignored)

    # =================================================================
    # commands  (the ONLY places a setpoint is produced)
    # =================================================================
    def _limits(self, vh_a, vh_b, vz_down):
        sp = math.hypot(vh_a, vh_b)
        if sp > HARD_MAX_SPEED:
            vh_a, vh_b = vh_a * HARD_MAX_SPEED / sp, vh_b * HARD_MAX_SPEED / sp
        vz_down = clamp(vz_down, -HARD_MAX_CLIMB, HARD_MAX_DESCENT)
        alt = self.drone.rel_alt
        if (vz_down > 0 and alt <= HARD_MIN_ALT) or (vz_down < 0 and alt >= HARD_MAX_ALT):
            vz_down = 0.0
        ok, why = self.drone.telemetry_ok()
        if not ok:
            vh_a = vh_b = vz_down = 0.0
            self.note = why
        return vh_a, vh_b, vz_down

    def send(self, vx, vy, vz=0.0):
        """Body frame: vx forward, vy right, vz DOWN (m/s). Heading held (yaw rate 0)."""
        vx, vy, vz = self._limits(vx, vy, vz)
        self.vx, self.vy, self.vz = vx, vy, vz
        self.drone.send_body_velocity(vx, vy, vz, 0.0)

    def send_local(self, v_local_x, v_local_y, vz_up, yaw_deg):
        """SkyScan LOCAL-frame velocity + absolute heading (what the SkyScan controller outputs)."""
        vn, ve = self.fld.frame.local_vec_to_ned([v_local_x, v_local_y])
        vn, ve, vz = self._limits(float(vn), float(ve), -vz_up)
        h = math.radians(self.drone.heading)
        self.vx, self.vy, self.vz = vn * math.cos(h) + ve * math.sin(h), -vn * math.sin(h) + ve * math.cos(h), vz
        self.drone.send_ned_velocity(vn, ve, vz, yaw_deg)

    def zero(self, note=None):
        if note:
            self.note = note
        self.send(0.0, 0.0, 0.0)

    def resend(self):
        """No new information this tick: keep the setpoint stream alive with the last command."""
        self.send(self.vx, self.vy, self.vz)

    # =================================================================
    # gimbal / camera / red zones
    # =================================================================
    def gimbal_target(self, deg):
        if self.gimbal is not None:
            self.gimbal.set_target(deg)

    def gimbal_ok(self):
        return self.gimbal is None or self.gimbal.status()[0]

    def ctl_time(self):
        """SkyScan controller clock: frozen while the zigzag is paused for a QR check (its leg timeouts)."""
        now = self.pause_t if self.pause_t is not None else time.monotonic()
        return now - self.ctl_t0 - self.ctl_paused

    def pause_ctl(self):
        if self.pause_t is None:
            self.pause_t = time.monotonic()

    def resume_ctl(self):
        if self.pause_t is not None:
            self.ctl_paused += time.monotonic() - self.pause_t
            self.pause_t = None

    def update_redzones(self):
        """New frame + camera at -90 deg -> red-zone detector -> SkyScan zone map (every SkyScan / QR / corner
        phase tick). Frames taken while the gimbal is off target are ignored (SkyScan camera-lost rule)."""
        if self.ctl is None or not self.new_frame or not self.gimbal_ok() or self.red_pitch_bad():
            return
        lag = time.time() - self.frame_ts + sky.VIDEO_LATENCY_S
        t_cap = time.monotonic() - lag
        pc = self.poses.at(t_cap) or self.pose()
        dets, _, _, fp = self.red.detect(self.frame, pc)
        self.ctl.on_frame(self.ctl_time(), pc, dets, fp)
        self.red_dets = dets

    def red_pitch_bad(self):
        return self.gimbal is not None and self.gimbal.target != sky.GIMBAL_PITCH_DEG

    def redzone_guard(self):
        """Outside the SkyScan controller (QR check / drop, corner 4): too close to a red zone -> HOLD_MODE."""
        if self.ctl is None:
            return
        outers = self.ctl.zmap.outers()
        if outers:
            p = self.pose().xy
            dmin = min(float(G.signed_distance_convex(o, p)) for o in outers)
            if dmin < sky.REDZONE_ABORT_DISTANCE_M:
                raise LoiterAbort(f"{dmin:.2f} m from the red zone (< REDZONE_ABORT_DISTANCE_M)")

    # =================================================================
    # preflight / takeoff
    # =================================================================
    def preflight(self):
        """Per-run checks on the loaded resources (fast; loads them first if they are not loaded yet).
        Nothing is armed here."""
        st, log, ms = self.st, self.log, self.st.mission
        log.info(f"PREFLIGHT: {'DRY-RUN (nothing is sent)' if self.dry_run else '*** LIVE: --fly ***'}")
        res = self.res
        if not res.loaded:
            res.load(connect_drone=not self.dry_run)
        self.fld, self.cam, self.vision, self.gimbal, self.red = res.fld, res.cam, res.vision, res.gimbal, res.red
        res.alt_fn = lambda: self.drone.rel_alt if self.drone is not None else 0.0
        # a fresh mission: no reference QR, nothing excluded, camera looking straight down
        v = self.vision
        v.set_mode("off")
        v.ref = v.ref_pose = v.ref_frame = None
        v.exclude = self.qr_excluded
        if v.error:
            raise Abort(f"vision thread stopped: {v.error}")
        self.red_dets = []
        if self.gimbal is not None:
            self.gimbal.set_target(st.qr.gimbal_pitch_deg)
            t0 = time.time()
            while not self.gimbal.status()[0] and time.time() - t0 < ms.gimbal_switch_timeout_s:
                res.keep_alive()
                time.sleep(0.05)
            if not self.gimbal.status()[0]:
                msg = f"gimbal not at {st.qr.gimbal_pitch_deg} deg (reported {self.gimbal.pitch})"
                if not self.dry_run:
                    raise Abort(msg + " - not flying. Check the gimbal and the HM30 link")
                log.warning(msg)
        t0 = time.time()
        while self.cam.age() > ms.max_frame_age and time.time() - t0 < 3.0:
            res.keep_alive()
            time.sleep(0.05)
        if self.cam.age() > ms.max_frame_age:
            raise Abort(f"camera: newest frame {self.cam.age():.2f} s old ({self.cam.error})")
        log.info(f"camera OK: {self.cam.fps:.1f} fps")

        if self.dry_run:
            from drone_control import DryRunDrone
            from spool_servo import SpoolServo
            hd = ms.dry_run_heading_deg if ms.dry_run_heading_deg >= 0 else self.fld.yaw_deg
            self.drone = DryRunDrone(start_latlon=(sky.HOME_LAT, sky.HOME_LON), heading=hd)
            self.drone.request_streams()
            self.spool = SpoolServo(self.drone)
        else:
            if res.drone is None:
                res.connect_drone()
            self.drone, self.spool = res.drone, res.spool
        d = self.drone
        d.expected_mode = None                      # the last run may have ended in LAND / RTL
        d.wait(0.2)
        if not d.have_local:
            raise Abort("No LOCAL_POSITION_NED received. Not flying.")
        d.wait_gps()
        ok, why = d.telemetry_ok()
        if not ok:
            raise Abort(f"telemetry not fresh: {why}")
        if d.armed():
            raise Abort(f"drone is already armed (mode {d.flightmode}) - not taking over. Start on the ground.")
        if d.heading is None or d.lat is None:
            raise Abort("no heading / position in GLOBAL_POSITION_INT - cannot place anything on the ground")
        dist = float(np.linalg.norm(self.pose().xy - self.fld.home))
        log.info(f"{dist:.1f} m from HOME of field {sky.FIELD!r} (max {sky.HOME_MAX_DISTANCE_M} m)")
        if dist > sky.HOME_MAX_DISTANCE_M:
            raise Abort(f"{dist:.1f} m from HOME of field {sky.FIELD!r} - wrong FIELD in skyscan/config.py?")
        # battery: NO check of our own -- the FC's battery failsafe (Mission Planner) is in charge, so it must be on
        bv = getattr(d, "batt_v", None)
        log.info(f"battery {'unknown (no SYS_STATUS yet)' if bv is None else f'{bv:.2f} V'} (FC failsafe in charge)")
        if not self.dry_run:
            fs = d.read_param("BATT_FS_LOW_ACT")
            if not fs:
                raise Abort(f"BATT_FS_LOW_ACT = {fs} - the FC battery failsafe is OFF (or unreadable) and this "
                            f"script has no battery check of its own. Set it in Mission Planner (2 = RTL).")
            log.info(f"BATT_FS_LOW_ACT = {fs:.0f} (battery failsafe on)   RTL_ALT = {d.read_param('RTL_ALT')} cm "
                     f"(your setting)")
            if sky.HOLD_MODE not in d.modes:
                raise Abort(f"the flight controller has no {sky.HOLD_MODE} mode (HOLD_MODE in skyscan/config.py)")
        from spool_servo import PWM_NEUTRAL, SpoolError
        try:
            self.spool.set_pwm(PWM_NEUTRAL)
        except SpoolError as exc:
            raise Abort(f"spool servo check failed: {exc}")
        log.info(f"PREFLIGHT OK in {time.time() - self.t_start:.1f} s (spool neutral, GPS fix {d.fix_type}, "
                 f"{d.sats} sats)")

    def recheck(self):
        """Right after GO: the quick checks again (the drone may have waited a while)."""
        d, ms = self.drone, self.st.mission
        d.check_pilot()
        if d.armed():
            raise Abort(f"drone is already armed (mode {d.flightmode}) - not taking over")
        ok, why = d.telemetry_ok()
        if not ok:
            raise Abort(f"telemetry not fresh: {why}")
        if d.fix_type < d.cfg.gps_min_fix or d.sats < d.cfg.gps_min_sats:
            raise Abort(f"GPS not good enough (fix {d.fix_type}, {d.sats} sats)")
        if self.vision.error:
            raise Abort(f"vision thread stopped: {self.vision.error}")
        if self.cam.age() > ms.max_frame_age:
            raise Abort(f"camera: newest frame {self.cam.age():.2f} s old")
        if not self.dry_run and self.gimbal is not None and not self.gimbal.status()[0]:
            raise Abort(f"gimbal not at {self.gimbal.target} deg (reported {self.gimbal.pitch})")

    def takeoff(self):
        self.log.info(f"TAKEOFF to {self.st.mission.takeoff_alt_m} m")
        d = self.drone
        d.set_mode("GUIDED")
        d.arm()
        d.takeoff(self.st.mission.takeoff_alt_m)    # must follow arm quickly (auto-disarm if idle)
        self.t_airborne = time.time()

    # =================================================================
    # main loop: one phase until it returns its outcome
    # =================================================================
    def run_phase(self, phase):
        ms, qs = self.st.mission, self.st.qr
        self.phase = phase
        self.log.info(f"===== PHASE {phase.NAME} =====")
        phase.start()
        period = 1.0 / ms.loop_hz
        next_t = last_tick = time.time()
        link_bad = stale = vis_bad = None
        while True:
            now = time.time()
            dt, last_tick = max(now - last_tick, 1e-3), now
            self.loop_fps = 0.9 * self.loop_fps + 0.1 / dt
            self.note = ""
            d = self.drone

            # 1) pilot / failsafe (incl. the FC's battery failsafe: a mode change) / arming / GPS / timeout
            if self.dry_run:
                self.res.keep_alive()                               # the real link (if any) stays fresh
            d.check_pilot()                                         # raises PilotTookOver
            if not d.armed():
                raise Abort("vehicle disarmed")
            if self.vision.error:
                raise Abort(f"vision stopped: {self.vision.error}")
            if d.fix_type < 3:
                raise StopCommanding(f"GPS 3D fix lost (fix {d.fix_type})")
            if now - self.t_airborne > ms.mission_timeout_s:
                raise Abort(f"mission timeout {ms.mission_timeout_s} s")

            # 2) newest camera frame, vision result, pose buffer
            self.frame, ts = self.cam.read()
            self.new_frame, self.frame_ts = ts != self.frame_ts, ts
            out = self.vision.latest()
            self.new_out = out is not None and out.seq != self._last_seq
            if self.new_out:
                self._last_seq, self.out = out.seq, out
            if d.lat is not None and d.heading is not None:
                self.poses.add(self.pose())

            # 3) freshness gates
            tel_ok, why = d.telemetry_ok()
            frame_age = now - ts if ts else float("inf")
            res_age = now - self.out.ts if self.out is not None else float("inf")
            g_ok, g_off, g_lim = self.gimbal.status() if self.gimbal is not None else (True, 0.0, 1.0)
            if not tel_ok:
                link_bad = link_bad or now
                self.zero(why)
                if now - link_bad > ms.link_lost_abort_s:
                    raise Abort(f"telemetry lost for {now - link_bad:.1f} s")
            elif phase.uses_camera() and frame_age > ms.max_frame_age:
                link_bad = None
                stale = stale or now
                self.zero(f"stale frame {frame_age:.2f} s")
                if now - stale > ms.camera_lost_abort_s:
                    raise Abort(f"camera stale for {now - stale:.1f} s")
            elif phase.uses_qr_vision() and res_age > qs.max_result_age:
                link_bad = stale = None
                vis_bad = vis_bad or now
                self.zero(f"vision result {res_age:.2f} s old")
                if now - vis_bad > qs.vision_lost_abort_s:
                    raise Abort(f"no fresh vision result for {now - vis_bad:.1f} s (vision too slow?)")
            elif phase.holds_for_gimbal() and not g_ok:
                link_bad = stale = vis_bad = None
                if g_off > g_lim:
                    raise Abort(f"camera not at pitch {self.gimbal.target} deg for {g_off:.1f} s "
                                f"(reported {self.gimbal.pitch})")
                self.zero(f"gimbal not at {self.gimbal.target} deg (reported {self.gimbal.pitch}): holding")
            else:
                link_bad = stale = vis_bad = None
                outcome = phase.step(dt)
                if outcome is not None:
                    self.log.info(f"PHASE {phase.NAME} -> {outcome}")
                    self.log_row(now, frame_age)
                    return outcome

            self.log_row(now, frame_age)
            self.show()
            next_t += period
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.time()

    # =================================================================
    # logging / display
    # =================================================================
    def log_row(self, now, frame_age):
        d, p = self.drone, self.phase
        f2 = lambda v: "" if v is None else f"{v:.2f}"
        self.csv.writerow([
            f"{now:.3f}", f"{now - self.t_start:.3f}", p.NAME if p else "", p.state if p else "", d.flightmode,
            f"{d.rel_alt:.2f}", f2(d.heading), f"{d.lx:.2f}", f"{d.ly:.2f}",
            "" if d.lat is None else f"{d.lat:.8f}", "" if d.lon is None else f"{d.lon:.8f}",
            f"{self.groundspeed():.2f}", f"{self.vx:.3f}", f"{self.vy:.3f}", f"{self.vz:.3f}", f"{frame_age:.3f}",
            "" if self.gimbal is None else f2(self.gimbal.pitch),
            len(self.ctl.zmap.zones) if self.ctl is not None else 0, f2(getattr(d, "batt_v", None)),
            (p.note if p and p.note else "") + (" | " + self.note if self.note else "")])

    def show(self):
        ms = self.st.mission
        if (not ms.display and not ms.record) or self.frame is None:
            return
        img = self.phase.draw(self.frame) if self.phase is not None else self.frame.copy()
        d = self.drone
        g = "" if self.gimbal is None else f"   gimbal {self.gimbal.pitch} -> {self.gimbal.target} deg"
        lines = [(f"{self.phase.NAME if self.phase else ''} / {self.phase.state if self.phase else ''}   "
                  f"mode {d.flightmode}   alt {d.rel_alt:.1f} m{'   DRY-RUN' if self.dry_run else ''}", WHITE),
                 (f"cmd vx {self.vx:+.2f}  vy {self.vy:+.2f}  vz {self.vz:+.2f} (+ = down)   "
                  f"gs {self.groundspeed():.2f} m/s   loop {self.loop_fps:.0f} Hz{g}", WHITE)]
        if self.ctl is not None:
            lines.append((f"red zones mapped: {len(self.ctl.zmap.zones)}   QRs rejected: {len(self.rejected)}",
                          RED if self.ctl.zmap.zones else WHITE))
        if self.phase is not None and self.phase.note:
            lines.append((self.phase.note, AMBER))
        if self.note:
            lines.append((self.note, AMBER))
        scale = max(1.0, img.shape[1] / 1280.0)
        for i, (text, col) in enumerate(lines):
            put(img, text, (15, int((32 + 30 * i) * scale)), col, 0.7 * scale)
        self.display_thread().submit(img, record=True)

    def display_thread(self):
        """The run's Display (created on first use): mp4 writing, resize and imshow / waitKey in its own thread."""
        if self.display is None:
            ms = self.st.mission
            self.display = Display(self.NAME, ms.display, ms.record, ms.loop_hz, self.log)
        if self.display.quit:
            self.display.quit = False
            raise KeyboardInterrupt("q pressed in the window")
        return self.display

    def preview(self):
        """While waiting for GO: the live picture in the window (no detection, not recorded)."""
        ms = self.st.mission
        if not ms.display or self.cam is None:
            return
        f, ts = self.cam.read()
        disp = self.display_thread()                # also raises KeyboardInterrupt on 'q'
        if f is None or ts == self._preview_ts:
            return
        self._preview_ts = ts
        img = f.copy()
        g = "" if self.gimbal is None else f"   gimbal {self.gimbal.pitch} -> {self.gimbal.target} deg"
        put(img, f"PREVIEW - waiting for GO   camera {self.cam.fps:.0f} fps{g}", (15, 40), AMBER,
            0.7 * max(1.0, img.shape[1] / 1280.0))
        disp.submit(img, record=False)

    # =================================================================
    # endings
    # =================================================================
    def land(self, reason):
        self.log.info(f"LAND in place: {reason}")
        self.zero()
        self.drone.land()

    def rtl(self, reason):
        self.log.info(f"RTL: {reason}")
        self.zero()
        self.drone.rtl()

    def owned(self):
        """True while WE own the vehicle (GUIDED + armed): only then may anything be commanded."""
        d = self.drone
        d.pump()
        if d.flightmode != "GUIDED" or not d.armed():
            self.log.info(f"mode {d.flightmode}, armed={d.armed()} - not commanding anything")
            return False
        return True

    def emergency(self, reason):
        """Ctrl-C / error: spool to neutral, zero velocity, then LAND (or hold)."""
        log = self.log
        log.error(f"ABORT: {reason}")
        if self.spool is not None:
            self.spool.stop()
        if self.drone is None:
            return
        try:
            if not self.owned():
                return
            for _ in range(3):
                self.drone.send_body_velocity(0.0, 0.0, 0.0, 0.0)
                time.sleep(0.05)
            if self.st.mission.abort_action == "land":
                log.info("commanding LAND")
                self.drone.command_mode("LAND")
            elif self.st.mission.abort_action == "poshold":
                self.switch_mode(None, "abort_action poshold")      # HOLD_MODE, confirmed, never overrides the pilot
            else:
                log.info("holding in GUIDED (vehicle stops when setpoints stop) - pilot must take over")
        except Exception as exc:
            log.error(f"emergency command failed: {exc}")

    def switch_mode(self, mode, reason):
        """SkyScan safety layer: switch to HOLD_MODE (mode None) / RTL, re-sent until the heartbeat shows it,
        then stop. Only from GUIDED: a mode the pilot or an FC failsafe chose meanwhile is never overridden.
        Returns the mode asked for."""
        mode = mode or sky.HOLD_MODE
        self.log.error(f"{reason} -> {mode}")
        if self.spool is not None:
            self.spool.stop()
        if self.drone is None:
            return mode
        try:
            if not self.owned():
                return mode
            d = self.drone
            for _ in range(10):
                d.command_mode(mode)
                t0 = time.time()
                while time.time() - t0 < 0.3:
                    d.pump()
                    if d.flightmode == mode:
                        self.log.info(f"mode is now {mode}")
                        return mode
                    if d.flightmode not in ("GUIDED", mode):
                        self.log.warning(f"mode changed to {d.flightmode} (pilot / FC failsafe) - not overriding it")
                        return mode
                    time.sleep(0.02)
            self.log.error(f"{mode} not confirmed - take over with the transmitter")
        except Exception as exc:
            self.log.error(f"mode change failed: {exc}")
        return mode

    def close(self):
        """End of this run. Shared resources stay loaded for the next run, only their per-run state is reset."""
        try:
            if self.vision is not None:
                self.vision.set_mode("off")
                self.vision.exclude = None
            if self.own_res:
                self.res.close()
        finally:
            if self.display is not None:
                self.display.close()                # finishes the overlay mp4, closes the window
                self.display = None
            self.csv_f.close()
            self.log.info(f"per-tick log: {self.csv_path}")

    def ref_saved(self, prefix):
        """Save the registered reference QR (module grid .npz + .png, photo .jpg) in the log folder."""
        v, ms = self.vision, self.st.mission
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(ms.log_dir, f"{prefix}_{stamp}.npz")
        v.ref.save(path)
        cv2.imwrite(os.path.join(ms.log_dir, f"{prefix}_{stamp}.jpg"), v.ref_frame)
        self.log.info(f"reference QR ({v.ref.n}x{v.ref.n} modules) saved to {path} (+ .png, .jpg)")
        if v.ref_pose is not None:
            self.ref_ned = self.to_ned(*v.ref_pose)
            self.log.info(f"registered QR at fwd {v.ref_pose[0]:+.2f} m, right {v.ref_pose[1]:+.2f} m -> "
                          f"N {self.ref_ned[0]:.2f}, E {self.ref_ned[1]:.2f}: ignored from now on")
        else:
            self.log.warning("registered QR position unknown: it is not excluded later")

    def config_dump(self):
        return json.dumps(self.st.as_dict())
