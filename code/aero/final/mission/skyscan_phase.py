"""
skyscan_phase.py  --  SAE AeroTHON 2026, Team VaanYukthi
Steps 6-8: the SkyScan zigzag with live red-zone avoidance (skyscan_mission avoidance.MissionController,
unchanged), started from wherever the corridor ended, plus the QR check on the way.

    RUN          MissionController: CLIMB to SEARCH_ALT_M (and turn to the lane heading), transit to lane 1,
                 lanes, red-zone stop / bypass / re-plan, exit point. YOLO scans every frame while it FOLLOWs.
                 The zigzag finished -> outcome "search_done" (the mission flies to fence corner 4, no RTL).
       | a QR seen in trigger_results scan results in a row, inside the field, not in / behind a keep-out,
       | not the registered QR, not one already found wrong: SAVE this point, PAUSE the controller
    QR_STOP      zero velocity until slow
    QR_APPROACH  "align a little": fly over the QR (approach_radius_m), heading and altitude held
    QR_CHECK     hover check_s, hybrid matcher against the registered QR
                   same QR  -> outcome "match" (core.py runs QR_DROP)
                   no match -> the QR is remembered as wrong (never checked again) -> QR_RETURN
    QR_RETURN    straight back to the saved point, RESUME the controller -> RUN

While paused, the controller's clock is frozen (its leg timeouts do not run) but the red-zone map keeps being
updated, so a zone seen during the check is avoided when the zigzag continues. The red-zone abort distance is
checked in every state (HOLD_MODE = POSHOLD, as in SkyScan).
"""
import math
import time

import config as sky
import geo_utils as G
from avoidance import MissionController
from path_planner import PlanError, Resume, plan_from
from phases import Phase
from qr_drop_phase import QRTrack
from util import Abort, LoiterAbort, clamp, slew

RUN, QR_STOP, QR_APPROACH, QR_CHECK, QR_RETURN = "RUN", "QR_STOP", "QR_APPROACH", "QR_CHECK", "QR_RETURN"


class SkyScanPhase(Phase):
    NAME = "SKYSCAN"

    def start(self):
        m = self.m
        self.c = m.st.qr_check
        self.track = QRTrack(m)
        self.cand, self.cand_n = None, 0
        self.target = self.return_pt = self.match = None
        self.checks = 0
        m.gimbal_target(m.st.qr.gimbal_pitch_deg)
        m.vision.set_mode("idle")                   # YOLO kept running (warm) until it scans in FOLLOW
        fld = m.fld
        ctl = MissionController(sky, fld, log_fn=lambda s: self.log.info(f"SKYSCAN {s}"))
        p = m.pose().xy
        try:                                        # the zigzag from HERE (not from HOME)
            res = plan_from(fld, p, Resume(0, fld.lane_start_s(0, 1), 1, True), [], sky, first_kind="transit")
        except PlanError as e:
            raise LoiterAbort(f"SkyScan plan from ({p[0]:.1f}, {p[1]:.1f}) failed: {e}")
        ctl.legs, ctl.exit_pt = list(res.legs), res.exit_pt
        ctl.k, ctl.seg, ctl.leg_t0 = 0, 0, None
        m.ctl, m.ctl_t0, m.ctl_paused, m.pause_t = ctl, time.monotonic(), 0.0, None
        if m.vision.ref is None:
            self.log.warning("SKYSCAN: no registered QR - the zigzag runs without QR checks")
        self.set_state(RUN, f"climb to {sky.SEARCH_ALT_M} m, then {len(ctl.legs)} legs from LOCAL "
                            f"({p[0]:.1f}, {p[1]:.1f}), lane heading {fld.yaw_deg:.0f} deg")

    # ------------------------------------------------------------ gates
    def uses_camera(self):
        return self.state != RUN                     # RUN: the controller has its own camera-lost fallback

    def uses_qr_vision(self):
        return self.state in (QR_APPROACH, QR_CHECK)

    def holds_for_gimbal(self):
        return self.state != RUN                     # RUN: frames are ignored instead (camera-lost fallback)

    # ------------------------------------------------------------ QR trigger
    def scanning(self):
        m = self.m
        return m.vision.ref is not None and m.ctl.state == "FOLLOW" and self.checks < self.c.max_checks

    def trigger(self, o):
        """New scan result while following the zigzag. True when the zigzag is paused for a QR check."""
        m, c = self.m, self.c
        if not o.qrs:
            self.cand, self.cand_n = None, 0
            return False
        q = max(o.qrs, key=lambda r: r["conf"])
        n, e = m.to_ned(q["fwd"], q["right"])
        if self.cand is not None and math.hypot(n - self.cand[0], e - self.cand[1]) < c.trigger_radius_m:
            self.cand, self.cand_n = ((self.cand[0] + n) / 2, (self.cand[1] + e) / 2), self.cand_n + 1
        else:
            self.cand, self.cand_n = (n, e), 1
        if self.cand_n < c.trigger_results:
            return False
        cand, self.cand, self.cand_n = self.cand, None, 0
        local, here = m.ned_to_local(*cand), m.pose().xy
        why = None
        if not m.fld.in_bypass(local):
            why = "outside the field"
        else:
            for ko in m.ctl.zmap.keepouts():
                if G.point_in_convex(ko, local) or G.clip_segment_convex(here, local, ko) is not None:
                    why = "inside / behind a red-zone keep-out"
                    break
        if why:
            m.ignored.append(cand)
            self.log.info(f"SKYSCAN: QR at N {cand[0]:.1f} E {cand[1]:.1f} ignored ({why})")
            return False
        self.checks += 1
        self.target, self.return_pt = cand, (m.drone.lx, m.drone.ly)
        m.pause_ctl()
        m.zero()
        self.set_state(QR_STOP, f"QR {self.checks}/{c.max_checks} seen at N {cand[0]:.1f} E {cand[1]:.1f} "
                                f"({m.dist_ned(cand):.1f} m) - zigzag paused at N {self.return_pt[0]:.1f} "
                                f"E {self.return_pt[1]:.1f}")
        return True

    def reject(self, why):
        m = self.m
        m.rejected.append(self.target)
        m.vision.set_mode("scan")
        self.set_state(QR_RETURN, f"NOT the registered QR ({why}) - it is ignored from now on; back to the "
                                  f"zigzag at N {self.return_pt[0]:.1f} E {self.return_pt[1]:.1f}")

    def fly_to(self, n, e, speed, accel, dt, kp=0.8):
        """Body-frame P-control to a NED point, heading and altitude held. Returns the distance."""
        m = self.m
        fwd, right = m.body_error(n, e)
        dist = math.hypot(fwd, right)
        if dist < 1e-3:
            m.zero()
            return dist
        v = clamp(kp * dist, 0.1, speed)
        m.send(slew(m.vx, v * fwd / dist, accel * dt), slew(m.vy, v * right / dist, accel * dt), 0.0)
        return dist

    # ------------------------------------------------------------ state machine
    def step(self, dt):
        m, c, ctl = self.m, self.c, self.m.ctl
        m.update_redzones()

        if self.state == RUN:
            scan = self.scanning()
            want = "scan" if scan else "idle"
            if m.vision.mode != want:
                m.vision.set_mode(want)
                self.cand, self.cand_n = None, 0
            if scan and m.new_out and m.out.mode == "scan" and self.trigger(m.out):
                return None
            cmd = ctl.step(m.ctl_time(), m.pose())
            if ctl.state == "ABORT":
                raise LoiterAbort(f"SkyScan: {ctl.abort_reason}", cmd.mode)     # None -> HOLD_MODE
            if ctl.state == "DONE":
                m.zero()
                m.vision.set_mode("off")
                return "search_done"
            if not cmd.stop_commanding:
                m.send_local(cmd.vx, cmd.vy, cmd.vz, cmd.yaw_deg)
            L = ctl.legs[ctl.k] if ctl.k < len(ctl.legs) else None
            self.note = (f"{ctl.state} leg {ctl.k + 1}/{len(ctl.legs)} {L.kind if L else ''} "
                         f"{cmd.note}  zones {len(ctl.zmap.zones)}  QR checks {self.checks}")
            return None

        m.redzone_guard()
        if self.state == QR_STOP:
            m.zero(f"stopping for the QR ({m.groundspeed():.2f} m/s)")
            if m.groundspeed() < sky.STOP_SPEED_MS or self.elapsed() > c.stop_timeout_s:
                self.set_state(QR_APPROACH, f"stopped - flying over the QR ({m.dist_ned(self.target):.1f} m)")
            return None

        if self.state == QR_APPROACH:
            o = m.out
            if m.new_out and o.mode == "scan" and o.qrs:     # refine the target with the QR nearest to it
                pts = [m.to_ned(q["fwd"], q["right"]) for q in o.qrs]
                n, e = min(pts, key=lambda p: math.hypot(p[0] - self.target[0], p[1] - self.target[1]))
                if math.hypot(n - self.target[0], e - self.target[1]) < c.trigger_radius_m:
                    self.target = (0.3 * n + 0.7 * self.target[0], 0.3 * e + 0.7 * self.target[1])
            if self.elapsed() > c.approach_timeout_s:
                m.zero()
                self.reject(f"not over it after {c.approach_timeout_s} s")
                return None
            dist = self.fly_to(*self.target, c.approach_speed, c.accel, dt, c.kp)
            self.note = f"over the QR: {dist:.2f} m to go"
            if dist <= c.approach_radius_m:
                m.zero()
                self.track.reset()
                m.vision.set_mode("match")
                self.set_state(QR_CHECK, f"over the QR ({dist:.2f} m) - matching for {c.check_s} s")
            return None

        if self.state == QR_CHECK:
            m.zero()
            o = m.out
            if m.new_out and o.mode == "match":
                self.track.update(o)
            if not self.track.lost():
                n, e = m.to_ned(*self.track.est)
                self.match = (n, e)
                self.log.info(f"SKYSCAN: SAME QR as the registered one at N {n:.2f} E {e:.2f} "
                              f"(fwd {self.track.est[0]:+.2f} m, right {self.track.est[1]:+.2f} m)")
                return "match"
            if self.elapsed() >= c.check_s:
                self.reject(f"no match in {c.check_s} s")
                return None
            self.note = f"checking the QR: {self.elapsed():.1f} / {c.check_s} s"
            return None

        if self.state == QR_RETURN:
            if self.elapsed() > c.return_timeout_s:
                raise Abort(f"not back on the zigzag after {c.return_timeout_s} s")
            dist = self.fly_to(*self.return_pt, c.return_speed, c.accel, dt)
            self.note = f"back to the zigzag: {dist:.2f} m"
            if dist <= c.return_tol_m and m.groundspeed() < sky.STOP_SPEED_MS:
                m.zero()
                m.resume_ctl()
                self.set_state(RUN, f"back at the saved point ({dist:.2f} m) - zigzag continues")
            return None
        return None
