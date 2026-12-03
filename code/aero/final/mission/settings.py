"""
settings.py  --  SAE AeroTHON 2026, Team VaanYukthi
Every setting of the final mission, one dataclass per section of config/mission_config.json:

    "drone"         MAVLink link, telemetry, GPS gate, timeouts      (common/drone_control.py DroneConfig)
    "spool"         payload spool servo                              (common/spool_servo.py)
    "mission"       camera, loop, gimbal, freshness, take-off, abort  -> MissionSettings
    "qr"            YOLO model, QR size, solvePnP, tracking           -> QRSettings
    "register"      step 2: fly up to 2 m, register the reference QR  -> RegisterSettings
    "green_banner"  steps 3-4: 45 deg offset, find / align / descend / pass the green banner -> BannerSettings
    "corridor"      step 5: straight 10 m, banner detection off       -> CorridorSettings
    "qr_check"      steps 7-8: QR seen on the zigzag -> approach, check, return  -> QRCheckSettings
    "qr_drop"       step 9: align over the right QR, descend, drop, climb back   -> QRDropSettings
    "corner4"       step 10: fly to fence corner 4, descend for the blue banner  -> Corner4Settings
    "blue_banner"   step 11: same as the green banner, blue detector  -> BannerSettings
The field (HOME, fence corners), the zigzag and the red zone are in skyscan/config.py.

A key left out keeps the default below; a misspelt key or a value out of range stops the script.
"""
import os
from dataclasses import asdict, dataclass, fields

from drone_control import DEFAULT_DRONE_CONFIG, load_section

FINAL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CONFIG_DIR = os.path.join(FINAL, "config")

# ---- HARD LIMITS (not in the config file) ----
HARD_MAX_SPEED = 1.5        # m/s horizontal (SkyScan cruise is 1.0 .. 1.5; banner / QR phases stay <= 1.0)
HARD_MAX_DESCENT = 0.5      # m/s
HARD_MAX_CLIMB = 1.0        # m/s
HARD_MAX_ALT = 12.0         # m: no climb is commanded above this (SkyScan flies at SEARCH_ALT_M = 10)
HARD_MIN_ALT = 1.0          # m: no descent is commanded below this
BANNER_MAX_SPEED = 1.0      # m/s, every banner / QR / corridor speed


class SettingsError(ValueError):
    pass


def _path(v):
    """Relative paths in the config file are relative to the final/ folder."""
    return v if not v or os.path.isabs(v) else os.path.normpath(os.path.join(FINAL, v))


@dataclass
class Section:
    SECTION = ""
    PATHS = ()

    @classmethod
    def load(cls, path=DEFAULT_DRONE_CONFIG, section=None):
        s = cls()
        name = section or cls.SECTION
        for k, v in load_section(name, asdict(s), path).items():
            setattr(s, k, v)
        for k in cls.PATHS:
            setattr(s, k, _path(getattr(s, k)))
        errs = s.check()
        if errs:
            raise SettingsError(f"section \"{name}\" of {path}:\n    " + "\n    ".join(errs))
        return s

    def check(self):
        return []

    @staticmethod
    def speeds(obj, names, hi=BANNER_MAX_SPEED):
        return [f"{k} {getattr(obj, k)} outside 0..{hi} m/s" for k in names if not 0 < getattr(obj, k) <= hi]

    @staticmethod
    def positive(obj, names):
        return [f"{k} must be > 0" for k in names if getattr(obj, k) <= 0]


# =====================================================================
@dataclass
class MissionSettings(Section):
    SECTION = "mission"
    PATHS = ("log_dir",)
    camera: str = "rtsp://192.168.144.25:8554/main.264"
    frame_width: int = 1280                 # webcam only (RTSP keeps the camera's own size)
    frame_height: int = 720
    loop_video: bool = False
    display: bool = True
    record: str = ""                        # overlay video file ("" = off)
    log_dir: str = "logs"
    loop_hz: float = 10.0                   # control + setpoint rate
    takeoff_alt_m: float = 5.0              # step 1
    start_hover_s: float = 3.0              # hover after take-off
    mission_timeout_s: float = 1200.0       # whole flight after take-off -> abort_action
    abort_action: str = "land"              # Ctrl-C / error: "land" | "hold" (GUIDED hover) | "poshold" (HOLD_MODE:
                                            #   the pilot takes over with the sticks)
    # --- freshness ---
    max_frame_age: float = 0.3              # newest camera frame older than this -> hold (phases that use it)
    camera_lost_abort_s: float = 5.0
    link_lost_abort_s: float = 5.0
    preflight_camera_timeout: float = 30.0
    # --- gimbal (SIYI SDK, RTSP source only) ---
    set_gimbal: bool = True
    gimbal_check_s: float = 1.0             # re-send the pitch and read it back this often
    gimbal_lost_abort_s: float = 5.0        # reported off the pitch this long -> land
    gimbal_switch_timeout_s: float = 10.0   # after a pitch change (-90 <-> -45): must be there within this
    # --- dry-run only ---
    dry_run_heading_deg: float = -1.0       # simulated take-off heading; < 0 = the zigzag lane heading

    def check(self):
        errs = []
        if not 5.0 <= self.loop_hz <= 30.0:
            errs.append(f"loop_hz {self.loop_hz} outside 5..30 (setpoints must keep flowing)")
        if not 2.0 <= self.takeoff_alt_m <= 5.0:
            errs.append(f"takeoff_alt_m {self.takeoff_alt_m} outside 2..5 m")
        if self.abort_action not in ("land", "hold", "poshold"):
            errs.append("abort_action must be 'land', 'hold' or 'poshold'")
        if not 0.2 <= self.gimbal_check_s <= 5.0:
            errs.append(f"gimbal_check_s {self.gimbal_check_s} outside 0.2..5 s")
        if self.gimbal_lost_abort_s <= self.gimbal_check_s or self.gimbal_switch_timeout_s <= self.gimbal_check_s:
            errs.append("gimbal_lost_abort_s and gimbal_switch_timeout_s must be larger than gimbal_check_s")
        return errs + self.positive(self, ("start_hover_s", "mission_timeout_s", "max_frame_age",
                                           "camera_lost_abort_s", "link_lost_abort_s", "preflight_camera_timeout"))


@dataclass
class QRSettings(Section):
    SECTION = "qr"
    PATHS = ("model", "calib")
    model: str = "qr/best.pt"
    imgsz: int = 640
    conf: float = 0.30
    calib: str = "config/a8mini_calib.json"
    qr_size_m: float = 1.0                  # outer edge of the black finder squares, NOT the white border
    max_reproj_px: float = 5.0              # pose rejected if the corners reproject worse than this
    max_height_err: float = 0.4             # pose rejected if its height differs from rel_alt by > 40 %
    image_rotated_180: bool = False
    cam_offset_fwd_m: float = 0.0
    cam_offset_right_m: float = 0.0
    gimbal_pitch_deg: float = -90.0         # the QR parts always look straight down
    ema_alpha: float = 0.5                  # smoothing of the matched QR position
    lost_results: int = 5                   # consecutive results without the matched QR = lost
    max_result_age: float = 0.6             # vision result older than this -> hold (QR states)
    vision_lost_abort_s: float = 5.0
    reference_exclude_radius_m: float = 1.5     # a QR this close to the registered one is that QR again

    def check(self):
        errs = []
        if not 0.1 <= self.qr_size_m <= 3.0:
            errs.append(f"qr_size_m {self.qr_size_m} outside 0.1..3 m")
        if self.gimbal_pitch_deg != -90.0:
            errs.append("gimbal_pitch_deg must be -90 (the QR / red-zone maths assume the camera looks down)")
        if not 0.0 < self.ema_alpha <= 1.0:
            errs.append(f"ema_alpha {self.ema_alpha} outside 0..1")
        if self.vision_lost_abort_s <= self.max_result_age:
            errs.append("vision_lost_abort_s must be larger than max_result_age")
        for k in ("model", "calib"):
            if not os.path.exists(getattr(self, k)):
                errs.append(f"{k} file not found: {getattr(self, k)}")
        return errs


@dataclass
class RegisterSettings(Section):
    SECTION = "register"
    max_dist_m: float = 2.0                 # fly straight up to this far, looking for the QR
    speed: float = 0.3
    accel: float = 0.4
    seen_results: int = 2                   # consecutive YOLO results with a QR -> stop and hover
    hover_timeout_s: float = 20.0           # hovering, no reference (8 sharp views) after this -> on_fail
    move_timeout_s: float = 20.0
    on_fail: str = "land"                   # "land" | "continue" (no reference: no QR check on the zigzag)

    def check(self):
        errs = self.speeds(self, ("speed",)) + self.positive(self, ("accel", "hover_timeout_s", "move_timeout_s"))
        if not 0 < self.max_dist_m <= 5.0:
            errs.append(f"max_dist_m {self.max_dist_m} outside 0..5 m")
        if self.seen_results < 1:
            errs.append("seen_results must be >= 1")
        if self.on_fail not in ("land", "continue"):
            errs.append("on_fail must be 'land' or 'continue'")
        return errs


@dataclass
class BannerSettings(Section):
    """ground_banner_pass.py GroundBannerConfig (green banner) - the blue banner uses the same fields."""
    PATHS = ("detector_config", "calib")
    detector_config: str = "config/green_banner_detector.json"
    calib: str = "config/a8mini_calib.json"
    camera_hfov_deg: float = 81.0           # only used if the calibration file is missing
    gimbal_pitch_deg: float = -45.0         # forward-down; the ground geometry depends on it
    alt: float = 5.0                        # the phase starts at this altitude (m)
    phase_timeout_s: float = 120.0          # whole banner phase -> on_fail
    # --- temporal filter (BannerTracker) ---
    confirm_frames: int = 3
    lost_frames: int = 5
    ema_alpha: float = 0.4
    # --- OFFSET: once at the start, slide diagonally (heading held) ---
    offset_dist_m: float = 1.5              # 0 = no offset move
    offset_left_deg: float = 45.0           # direction, degrees left of the nose (0 = straight, -45 = right)
    offset_speed: float = 0.3
    offset_timeout_s: float = 20.0
    # --- SEARCH: creep forward ---
    search_speed: float = 0.8
    search_max_dist: float = 5.0            # m from the phase start; not seen by then -> on_fail
    vx_accel: float = 0.3
    max_ground_range_m: float = 10.0
    pos_ema_alpha: float = 0.3
    # --- APPROACH ---
    align_dist_m: float = 5.0
    approach_tol_m: float = 0.25
    too_close_m: float = 2.5
    low_align_dist_m: float = 2.0
    low_too_close_m: float = 1.0
    approach_speed: float = 0.3
    backup_speed: float = 0.2
    kp_approach: float = 0.5
    approach_timeout_s: float = 30.0
    # --- ALIGN ---
    kp_vy: float = 0.6
    max_vy: float = 0.3
    vy_accel: float = 0.5
    align_deadband_m: float = 0.03
    align_tol_m: float = 0.10
    align_frames: int = 10
    align_timeout_s: float = 18.0
    # --- DESCEND ---
    pass_alt: float = 2.0
    descend_speed: float = 0.3
    kp_alt: float = 0.6
    alt_tol_m: float = 0.10
    descend_timeout_s: float = 20.0
    # --- PASS ---
    pass_speed: float = 0.8
    pass_beyond_m: float = 1.0
    kp_pass: float = 0.8
    min_pass_speed: float = 0.1
    arrive_tol_m: float = 0.15
    pass_timeout_s: float = 30.0
    max_total_dist: float = 10.0            # m from the phase start, never further
    on_fail: str = "land"                   # banner not found / lost / timeout: "land" | "continue"

    def check(self):
        errs = self.speeds(self, ("search_speed", "pass_speed", "min_pass_speed", "approach_speed", "backup_speed",
                                  "offset_speed", "max_vy"))
        if not 0 < self.search_max_dist <= 10.0:
            errs.append(f"search_max_dist {self.search_max_dist} outside 0..10 m")
        if not self.search_max_dist < self.max_total_dist <= 15.0:
            errs.append(f"max_total_dist {self.max_total_dist} must be > search_max_dist and <= 15 m")
        if not 0 <= self.pass_beyond_m <= 3.0:
            errs.append(f"pass_beyond_m {self.pass_beyond_m} outside 0..3 m")
        if not -90.0 <= self.gimbal_pitch_deg <= -20.0:
            errs.append(f"gimbal_pitch_deg {self.gimbal_pitch_deg} outside -90..-20 (must look down)")
        for pre in ("", "low_"):
            close, dist = getattr(self, pre + "too_close_m"), getattr(self, pre + "align_dist_m")
            if not 0.5 <= close < dist <= self.max_ground_range_m:
                errs.append(f"need 0.5 <= {pre}too_close_m ({close}) < {pre}align_dist_m ({dist}) "
                            f"<= max_ground_range_m ({self.max_ground_range_m})")
            if not 0 < self.approach_tol_m < dist - close:
                errs.append(f"approach_tol_m {self.approach_tol_m} must be > 0 and < {pre}align_dist_m - "
                            f"{pre}too_close_m")
        if not 0 <= self.offset_dist_m <= 3.0:
            errs.append(f"offset_dist_m {self.offset_dist_m} outside 0..3 m")
        if not -90.0 <= self.offset_left_deg <= 90.0:
            errs.append(f"offset_left_deg {self.offset_left_deg} outside -90..90 (no backwards offset)")
        if not 2.0 <= self.alt <= 5.0:
            errs.append(f"alt {self.alt} outside 2..5 m")
        if not HARD_MIN_ALT + 0.5 <= self.pass_alt <= self.alt:
            errs.append(f"pass_alt {self.pass_alt} outside {HARD_MIN_ALT + 0.5}..alt ({self.alt}) m")
        if not 0 < self.descend_speed <= HARD_MAX_DESCENT:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{HARD_MAX_DESCENT} m/s")
        if self.align_tol_m <= 0 or self.arrive_tol_m <= 0 or self.alt_tol_m <= 0:
            errs.append("align_tol_m, arrive_tol_m and alt_tol_m must be > 0")
        if self.on_fail not in ("land", "continue"):
            errs.append("on_fail must be 'land' or 'continue'")
        if not os.path.exists(self.detector_config):
            errs.append(f"detector_config not found: {self.detector_config}")
        return errs


@dataclass
class CorridorSettings(Section):
    SECTION = "corridor"
    dist_m: float = 10.0                    # straight ahead from the end of the green banner pass
    speed: float = 0.5
    accel: float = 0.3
    kp_cross: float = 0.6                   # keeps the straight line (sideways correction, m/s per m)
    max_vy: float = 0.3
    arrive_tol_m: float = 0.15
    timeout_s: float = 45.0                 # -> land

    def check(self):
        errs = self.speeds(self, ("speed", "max_vy")) + self.positive(self, ("accel", "kp_cross", "arrive_tol_m",
                                                                           "timeout_s"))
        if not 0 < self.dist_m <= 30.0:
            errs.append(f"dist_m {self.dist_m} outside 0..30 m")
        return errs


@dataclass
class QRCheckSettings(Section):
    SECTION = "qr_check"
    trigger_results: int = 2                # consecutive scan results with the same QR -> stop the zigzag
    trigger_radius_m: float = 1.5           # "same QR" between two scan results
    stop_timeout_s: float = 6.0             # braking: zero velocity until slow (or this long)
    approach_radius_m: float = 0.5          # "align a little": come this close above the QR, then check it
    approach_speed: float = 0.6
    kp: float = 0.5
    accel: float = 0.5
    approach_timeout_s: float = 20.0        # not there in time -> treated as a wrong QR
    check_s: float = 4.0                    # hover and match this long
    reject_radius_m: float = 2.0            # a QR found wrong is ignored within this radius from now on
    return_speed: float = 0.8
    return_tol_m: float = 0.3
    return_timeout_s: float = 30.0          # -> land
    max_checks: int = 10                    # after this many wrong QRs the zigzag stops looking

    def check(self):
        errs = self.speeds(self, ("approach_speed", "return_speed"))
        errs += self.positive(self, ("trigger_radius_m", "stop_timeout_s", "approach_radius_m", "kp", "accel",
                                     "approach_timeout_s", "check_s", "reject_radius_m", "return_tol_m",
                                     "return_timeout_s"))
        if self.trigger_results < 1 or self.max_checks < 1:
            errs.append("trigger_results and max_checks must be >= 1")
        return errs


@dataclass
class QRDropSettings(Section):
    SECTION = "qr_drop"
    kp: float = 0.4                         # m/s per metre of horizontal error
    deadband_m: float = 0.05
    max_speed: float = 0.4
    accel: float = 0.4
    align_radius_m: float = 0.15            # aligned within this ...
    align_results: int = 10                 # ... for this many results -> straight down
    align_timeout_s: float = 30.0
    search_timeout_s: float = 10.0          # QR lost while aligning: hover this long for it
    drop_alt_m: float = 2.0
    descend_speed: float = 0.3              # slows down over the last metre
    alt_tol_m: float = 0.15
    descend_timeout_s: float = 60.0         # from the zigzag altitude (10 m)
    drop_hold_s: float = 1.0                # hold still at drop_alt_m, then the drop
    climb_speed: float = 0.5                # back up to the zigzag altitude after the drop
    climb_timeout_s: float = 40.0
    on_fail: str = "land"                   # QR lost / timeouts before the drop: "land" | "continue"

    def check(self):
        errs = self.speeds(self, ("max_speed",)) + self.positive(self, (
            "kp", "accel", "align_radius_m", "align_timeout_s", "search_timeout_s", "alt_tol_m",
            "descend_timeout_s", "climb_timeout_s"))
        if self.align_results < 1:
            errs.append("align_results must be >= 1")
        if not HARD_MIN_ALT + 0.5 <= self.drop_alt_m <= 5.0:
            errs.append(f"drop_alt_m {self.drop_alt_m} outside {HARD_MIN_ALT + 0.5}..5 m")
        if not 0 < self.descend_speed <= HARD_MAX_DESCENT:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{HARD_MAX_DESCENT} m/s")
        if not 0 < self.climb_speed <= HARD_MAX_CLIMB:
            errs.append(f"climb_speed {self.climb_speed} outside 0..{HARD_MAX_CLIMB} m/s")
        if not 0 <= self.drop_hold_s <= 10.0:
            errs.append(f"drop_hold_s {self.drop_hold_s} outside 0..10 s")
        if self.on_fail not in ("land", "continue"):
            errs.append("on_fail must be 'land' or 'continue'")
        return errs


@dataclass
class Corner4Settings(Section):
    SECTION = "corner4"
    corner: int = 4                         # fence corner number, as in skyscan/config.py (1..4)
    extra_inset_m: float = 0.0              # go this much further inside than FENCE_BUFFER_M
    speed: float = 1.0
    arrive_tol_m: float = 0.5
    timeout_s: float = 120.0
    banner_alt_m: float = 5.0               # descend to this for the blue banner
    descend_speed: float = 0.4
    alt_tol_m: float = 0.15
    descend_timeout_s: float = 40.0
    search_heading_deg: float = -1.0        # turn to this heading before the blue banner search; < 0 = keep
    yaw_tol_deg: float = 5.0
    yaw_timeout_s: float = 20.0

    def check(self):
        errs = self.speeds(self, ("speed",), HARD_MAX_SPEED)
        errs += self.positive(self, ("arrive_tol_m", "timeout_s", "alt_tol_m", "descend_timeout_s", "yaw_tol_deg",
                                     "yaw_timeout_s"))
        if self.corner < 1:
            errs.append("corner must be >= 1")
        if not 0 <= self.extra_inset_m <= 10.0:
            errs.append(f"extra_inset_m {self.extra_inset_m} outside 0..10 m")
        if not 2.0 <= self.banner_alt_m <= 5.0:
            errs.append(f"banner_alt_m {self.banner_alt_m} outside 2..5 m")
        if not 0 < self.descend_speed <= HARD_MAX_DESCENT:
            errs.append(f"descend_speed {self.descend_speed} outside 0..{HARD_MAX_DESCENT} m/s")
        if self.search_heading_deg >= 360.0:
            errs.append("search_heading_deg must be < 360 (or < 0 to keep the heading)")
        return errs


@dataclass
class Settings:
    mission: MissionSettings
    qr: QRSettings
    register: RegisterSettings
    green: BannerSettings
    corridor: CorridorSettings
    qr_check: QRCheckSettings
    qr_drop: QRDropSettings
    corner4: Corner4Settings
    blue: BannerSettings

    @classmethod
    def load(cls, path=DEFAULT_DRONE_CONFIG):
        return cls(MissionSettings.load(path), QRSettings.load(path), RegisterSettings.load(path),
                   BannerSettings.load(path, "green_banner"), CorridorSettings.load(path), QRCheckSettings.load(path),
                   QRDropSettings.load(path), Corner4Settings.load(path), BannerSettings.load(path, "blue_banner"))

    def as_dict(self):
        return {f.name: asdict(getattr(self, f.name)) for f in fields(self)}
