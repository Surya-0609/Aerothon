#!/usr/bin/env python3
"""
qr_detect_align.py  --  SAE AeroTHON 2026, Team VaanYukthi
Test mission with ANY QR code (no matching): fly forward, find a QR on the ground, centre over it
with solvePnP, hover, land straight down.

    PREFLIGHT -> TAKEOFF (3 m) -> FORWARD (3 m) -> ALIGN -> HOVER (6 s) -> LAND (straight down, LAND mode)
                                     |   QR seen ->^  ^        |
                                     v             |  +--lost--+--> SEARCH
                                  SEARCH (hover 10 s) -- no QR --> LAND in place (or hold)

  * FORWARD flies straight ahead (heading held, no sideways correction). As soon as a QR is seen in
    confirm_results consecutive frames, the drone brakes and goes to ALIGN.
  * ALIGN / HOVER: P-control on the solvePnP position (forward, right) at constant altitude.
  * HOVER: after align_results aligned frames, hover over the QR for hover_s seconds, still correcting.
  * LAND: ArduPilot LAND mode, straight down. No alignment while descending.

Vision: YOLO box -> 4 corners (OpenCV QR detector, else the blob outline, else the YOLO box)
-> solvePnP with the real QR size -> rotated by the gimbal pitch into the body frame.
No YOLO box -> OpenCV QRCodeDetector on the whole frame (--no-opencv-fallback to turn off).
If several candidates are found, the one with the best corners (finder-pattern corners before a blob
outline before a bare YOLO box), then the most confident, is used. Nothing is matched or decoded.
A pose whose solvePnP height differs from the drone altitude by > 40 % is ignored.
Pose / camera-matrix / safety / logging code is shared with qr_pnp_align.py.

DRY-RUN IS THE DEFAULT (nothing is sent to the drone, commands are printed):
    python qr_detect_align.py                                  # dry-run on the SIYI stream
    python qr_detect_align.py --fly                            # REAL FLIGHT
    python qr_detect_align.py --fly --alt 2.5 --forward-dist-m 4 --hover-s 8

BENCH-CHECK FIRST (dry-run, gimbal pointing down, 40 cm QR on the floor):
    QR towards the nose -> "fwd" POSITIVE, QR to the right -> "right" POSITIVE,
    camera held 1.00 m above the QR -> "height" ~1.00 m (checks --qr-size-m: black-square edge to edge).

A 40 cm QR at 3 m is ~96 px wide; keep forward_speed low and the QR well lit.
If no QR is seen during the forward leg, the drone hovers search_timeout_s, then does not_found_action.
Switching mode on the RC (LOITER etc.) stops the script at any time; Ctrl-C -> LAND.
"""
import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

import qr_pnp_align as base
from green_banner_align import slew
from qr_pnp_align import ALIGN, HM, HARD_MAX_SPEED, SEARCH, AlignConfig, Mission, Vision, VisionOut, cam_to_body

FORWARD, HOVER, LAND, DONE = "FORWARD", "HOVER", "LAND", "DONE"

# corner quality: finder-pattern corners first, then the blob outline, the bare YOLO box last
# (a YOLO box that includes the white border gives a QR ~1.7x too big -> wrong solvePnP height)
SRC_RANK = {"detector": 0, "opencv": 0, "blob": 1, "box": 2}


# =====================================================================
# CONFIG  (every field is also a CLI flag: forward_dist_m -> --forward-dist-m)
# =====================================================================
@dataclass
class DetectConfig(AlignConfig):
    # --- changed defaults ---
    qr_size_m: float = 0.40                 # outer edge of the black finder squares, NOT the white border
    alt: float = 3.0
    search_timeout_s: float = 10.0          # hover this long looking for the QR before giving up
    align_timeout_s: float = 30.0
    # --- forward leg ---
    forward_dist_m: float = 3.0             # from LOCAL_POSITION_NED
    forward_speed: float = 0.3              # m/s
    forward_timeout_s: float = 25.0
    # --- detection / hover ---
    confirm_results: int = 3                # consecutive frames with a QR before it counts as found
    opencv_fallback: bool = True            # no YOLO box -> OpenCV QRCodeDetector on the full frame
    hover_s: float = 6.0                    # hover over the QR, then LAND
    not_found_action: str = "land"          # no QR (or align timeout): "land" in place | "hold" for the pilot

    CHOICES = dict(AlignConfig.CHOICES, not_found_action=("land", "hold"))
    UNUSED = ("ref", "register_timeout_s", "hold_time_s", "done_hold_s", "end_action")

    def check(self):
        errs = super().check()
        if not 0 < self.forward_speed <= HARD_MAX_SPEED:
            errs.append(f"forward_speed {self.forward_speed} outside 0..{HARD_MAX_SPEED} m/s")
        if not 0 < self.forward_dist_m <= 10.0:
            errs.append(f"forward_dist_m {self.forward_dist_m} outside 0..10 m")
        if self.hover_s <= 0:
            errs.append("hover_s must be > 0")
        if self.confirm_results < 1:
            errs.append("confirm_results must be >= 1")
        if self.not_found_action not in ("land", "hold"):
            errs.append("not_found_action must be 'land' or 'hold'")
        return errs


# =====================================================================
# VISION: any QR, no matching
# =====================================================================
class DetectVision(Vision):
    """YOLO -> corners of the most confident QR -> solvePnP. No reference, no matching."""

    def __init__(self, cfg, cam, log):
        super().__init__(cfg, cam, log)
        self.streak = 0                             # consecutive results with a QR
        self.qr_det = cv2.QRCodeDetector()

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _process(self, frame, ts):
        c = self.cfg
        boxes, confs = self.detect(frame)
        order = np.argsort(-confs)[:HM.MATCH_MAX_BOXES]
        boxes, confs = boxes[order], confs[order]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        cands = []
        for b, cf in zip(boxes, confs):
            quad, src = HM.get_quad(gray, b)
            if quad is not None:
                cands.append({"quad": HM.order_corners(quad), "conf": float(cf), "src": src,
                              "label": f"QR {cf:.2f} ({src})"})
        if c.opencv_fallback and not any(cd["src"] == "detector" for cd in cands):
            # a small QR in the frame (40 cm at 3 m = ~96 px, ~48 px in YOLO's 640 input) is where YOLO gets unsure;
            # the OpenCV detector finds the 3 finder patterns directly (detect only, nothing decoded)
            ok, pts = self.qr_det.detect(gray)
            if ok and pts is not None:
                cands.append({"quad": HM.order_corners(pts), "conf": 0.0, "src": "opencv",
                              "label": "QR (opencv)"})
        cands.sort(key=lambda cd: (SRC_RANK[cd["src"]], -cd["conf"]))
        self.streak = self.streak + 1 if cands else 0
        res = {"confirmed": bool(cands) and self.streak >= c.confirm_results, "cands": cands}
        out = VisionOut(0, ts, frame, boxes, res, K=self.pnp.K(w, h))
        if not res["confirmed"]:
            return out
        best = cands[0]
        pose = self.pnp.solve(best["quad"], w, h)
        if pose is None:
            out.note = "solvePnP failed"
            return out
        if pose["reproj"] > c.max_reproj_px:
            out.note = f"pose rejected: reprojection {pose['reproj']:.1f} px"
            return out
        fwd, right, down = cam_to_body(pose["t"], c.gimbal_pitch_deg, c.image_rotated_180)
        pose.update(fwd=fwd + c.cam_offset_fwd_m, right=right + c.cam_offset_right_m, height=down,
                    quad=best["quad"], score=best["conf"], sift=None)
        out.pose = pose
        return out


# =====================================================================
# MISSION
# =====================================================================
class DetectMission(Mission):
    NAME = "qr_detect_align"

    def make_vision(self):
        return DetectVision(self.cfg, self.cam, self.log)

    def start_vision(self):
        self.vision.start()

    def on_airborne(self):
        self.set_state(FORWARD, f"airborne at {self.drone.rel_alt:.1f} m, flying {self.cfg.forward_dist_m} m forward")

    def set_state(self, new, reason):
        super().set_state(new, reason)
        if new == FORWARD:
            self.fwd_x0, self.fwd_y0 = self.drone.lx, self.drone.ly

    def fwd_dist(self):
        return math.hypot(self.drone.lx - self.fwd_x0, self.drone.ly - self.fwd_y0)

    def land(self, reason):
        self.zero()
        self.set_state(LAND, reason)
        self.drone.land()                               # LAND mode: straight down, no alignment
        return True

    def on_hovered(self, reason):
        """HOVER over the QR is finished. Here: land. qr_payload_drop.py delivers the payload instead."""
        return self.land(reason)

    def give_up(self, reason):
        if self.cfg.not_found_action == "land":
            return self.land(reason + " - landing in place")
        self.set_state(DONE, reason + " - holding for the pilot")
        return False

    def step(self, dt, new):
        """One state-machine tick with a fresh vision result. Returns True when the mission is finished."""
        c = self.cfg

        if self.state == FORWARD:
            dist = self.fwd_dist()
            if not self.lost():
                self.set_state(ALIGN, f"QR seen after {dist:.2f} m at fwd {self.est[0]:+.2f} m, "
                                      f"right {self.est[1]:+.2f} m")
                return self.step(dt, new)
            if dist >= c.forward_dist_m:
                self.set_state(SEARCH, f"flew {dist:.2f} m, no QR yet - hovering {c.search_timeout_s} s")
                return False
            if self.elapsed() > c.forward_timeout_s:
                self.set_state(SEARCH, f"forward timeout {c.forward_timeout_s} s at {dist:.2f} m")
                return False
            self.send(slew(self.vx, c.forward_speed, c.accel * dt), 0.0)
            self.note = f"forward {dist:.2f} / {c.forward_dist_m} m"
            return False

        if self.state == SEARCH:
            if not self.lost():
                self.set_state(ALIGN, f"QR at fwd {self.est[0]:+.2f} m, right {self.est[1]:+.2f} m")
                return self.step(dt, new)
            if self.elapsed() > c.search_timeout_s:
                return self.give_up(f"no QR found in {c.search_timeout_s} s")
            self.zero("search: hovering, waiting for a QR")
            return False

        if self.state in (ALIGN, HOVER):
            if self.lost():
                self.set_state(SEARCH, f"QR lost during {self.state}")
                return False
            if self.state == ALIGN and self.elapsed() > c.align_timeout_s:
                return self.give_up(f"align timeout {c.align_timeout_s} s")
            if self.misses:
                self.zero("QR missed this frame, holding")
                return False
            self.send(*self.control(dt))
            if not new:
                return False                             # count alignment once per vision result
            e = self.err()
            if self.state == ALIGN:
                self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
                if self.aligned_count >= c.align_results:
                    self.set_state(HOVER, f"within {c.align_radius_m} m for {self.aligned_count} frames "
                                          f"(error {e:.2f} m) - hovering {c.hover_s} s")
            elif e > c.realign_radius_m:
                self.set_state(ALIGN, f"error {e:.2f} m > {c.realign_radius_m} m - re-align")
            elif self.elapsed() >= c.hover_s:
                return self.on_hovered(f"hovered {c.hover_s} s over the QR (error {e:.2f} m)")
            else:
                self.note = f"hover {self.elapsed():.1f} / {c.hover_s} s"
            return False

        if self.state == DONE:
            self.zero("holding - switch mode on the RC to take over")
        return False


if __name__ == "__main__":
    base.main(DetectConfig, DetectMission, __doc__)
