"""
resources.py  --  SAE AeroTHON 2026, Team VaanYukthi
Everything that is SLOW to get ready and can be reused from one mission run to the next:

    SkyScan field + zigzag plan check           (plan printed, skyscan/output/plan.png)
    gimbal pointed straight down + keeper thread
    torch / CUDA / ultralytics, YOLO loaded and warmed up
    camera stream (RTSP), QR vision thread, red-zone detector
    MAVLink link to the drone (streams requested) + spool servo check

run_mission.py loads this ONCE at start, then asks for GO before every run (it stays loaded between runs).
"""
import time

import numpy as np

import config as sky                         # skyscan/config.py
from camera import Camera
from camera_stream import CameraStream
from path_planner import Field, PlanError, check_plan, initial_plan, out_path, plot_plan, print_plan
from redzone import RedZoneDetector
from util import Abort


class Resources:
    def __init__(self, st, log):
        self.st, self.log = st, log
        self.fld = self.gimbal = self.vision = self.cam = self.red = None
        self.drone = None                           # real drone_control.Drone (None = not connected)
        self.spool = None                           # SpoolServo on self.drone
        self.loaded = False

    # ------------------------------------------------------------ loading
    def plan_check(self, write_files=True):
        """SkyScan field + zigzag plan from HOME: refuse to fly on a bad plan (as skyscan fly_mission.py)."""
        try:
            self.fld = Field(sky)
            res = initial_plan(self.fld, sky)
            problems, pct = check_plan(self.fld, res, sky)
        except PlanError as e:
            raise Abort(f"SkyScan PLAN ERROR: {e}")
        print_plan(self.fld, res, sky, pct, problems)
        if write_files:
            try:
                plot_plan(self.fld, res, sky, out_path(sky, "plan.png"))
                self.log.info(f"zigzag plan drawn in {out_path(sky, 'plan.png')}")
            except Exception as exc:                # matplotlib missing: the flight does not need the picture
                self.log.warning(f"plan.png not written: {exc}")
        if problems:
            raise Abort("SkyScan plan check failed: " + "; ".join(problems))

    def load(self, connect_drone):
        st, log = self.st, self.log
        ms = st.mission
        t_all = time.perf_counter()
        self.plan_check()
        # gimbal first: everything at take-off (QR registration) looks straight down
        if ms.set_gimbal and str(ms.camera).startswith("rtsp"):
            from gimbal_keeper import GimbalKeeper
            self.gimbal = GimbalKeeper(st.qr.gimbal_pitch_deg, ms.gimbal_check_s, ms.gimbal_lost_abort_s,
                                       ms.gimbal_switch_timeout_s, log)
            if not self.gimbal.confirm():
                log.warning(f"gimbal not confirmed at {st.qr.gimbal_pitch_deg} deg yet - checked again before --fly")
            self.gimbal.start()
        else:
            log.warning("gimbal not commanded (set_gimbal off or not the SIYI stream): point it yourself")
        # YOLO is loaded and warmed up BEFORE the stream is opened (final QR mission: that work starves the RTSP
        # reader for seconds, after which the SIYI stream could freeze)
        from qr_vision import QRVision
        t0 = time.perf_counter()
        self.vision = QRVision(st.qr, log, lambda: self.alt())
        blank = np.zeros((1080, 1920, 3), np.uint8)
        for _ in range(3):
            self.vision.yolo(blank)
        log.info(f"YOLO loaded and warmed up in {time.perf_counter() - t0:.1f} s")
        log.info(f"opening camera {ms.camera!r}")
        self.cam = CameraStream(ms.camera, ms.frame_width, ms.frame_height, loop=ms.loop_video)
        if not self.cam.wait_first_frame(ms.preflight_camera_timeout):
            raise Abort(f"camera: no frame in {ms.preflight_camera_timeout} s ({self.cam.error})")
        n0, t0 = self.cam.frame_count, time.time()
        time.sleep(2.0)
        fps = (self.cam.frame_count - n0) / (time.time() - t0)
        if fps < 5 or self.cam.age() > ms.max_frame_age:
            raise Abort(f"camera not streaming well: {fps:.1f} fps, newest frame {self.cam.age():.2f} s old")
        frame = self.cam.read()[0]
        h, w = frame.shape[:2]
        log.info(f"camera OK: {fps:.1f} fps, frame {w}x{h}")
        try:
            K = self.vision.pnp.K(w, h)
        except ValueError as exc:
            raise Abort(str(exc))
        t0 = time.perf_counter()
        self.vision.yolo(frame)                     # real stream size (the warm-up was on a blank 1920x1080)
        log.info(f"YOLO on the stream: {1000 * (time.perf_counter() - t0):.0f} ms per frame. A {st.qr.qr_size_m} m "
                 f"QR is {st.qr.qr_size_m * K[0, 0] / ms.takeoff_alt_m:.0f} px wide at {ms.takeoff_alt_m} m and "
                 f"{st.qr.qr_size_m * K[0, 0] / sky.SEARCH_ALT_M:.0f} px at {sky.SEARCH_ALT_M} m")
        self.vision.cam = self.cam
        self.vision.start()                         # mode "off" until a phase needs it
        self.red = RedZoneDetector(sky, Camera.load(sky.CALIBRATION_DIR), self.fld.frame)
        self.red.set_fence(self.fld.fence)
        self.red.set_camera_for(frame)
        if connect_drone:
            self.connect_drone()
        self.loaded = True
        log.info(f"ALL LOADED in {time.perf_counter() - t_all:.1f} s")

    def connect_drone(self):
        """MAVLink link (the "drone" section), streams requested, spool servo checked. Not armed, no GPS wait."""
        from drone_control import Drone
        from spool_servo import PWM_NEUTRAL, SpoolError, SpoolServo
        d = self.drone = Drone()
        d.request_streams()
        d.wait(2)                                   # let messages arrive; aborts if radio failsafe active
        self.log.info(f"drone link OK: mode {d.flightmode}, armed={d.armed()}, GPS fix {d.fix_type}, "
                      f"{d.sats} sats")
        self.spool = SpoolServo(d)
        self.spool.request_output()
        try:
            self.spool.set_pwm(PWM_NEUTRAL)
            self.log.info(f"spool servo {self.spool.servo_num} OK: neutral accepted")
        except SpoolError as exc:
            self.log.warning(f"spool servo check failed ({exc}) - checked again before --fly")

    def alt(self):
        """Altitude for the QR ground projection: set to the flying drone by the mission."""
        return self.alt_fn() if getattr(self, "alt_fn", None) else 0.0

    # ------------------------------------------------------------ idle / shutdown
    def keep_alive(self):
        """Read the link and send our GCS heartbeat while no mission (or only a dry-run) uses the real drone."""
        if self.drone is not None:
            self.drone.pump()

    def close(self):
        if self.vision:
            self.vision.close()
        if self.gimbal:
            self.gimbal.close()
        if self.cam:
            self.cam.release()
