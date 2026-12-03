"""
qr_drop_phase.py  --  SAE AeroTHON 2026, Team VaanYukthi
Step 9: the right QR was found on the zigzag -> drop the payload on it (final_qr_mission.py ALIGN .. PAYLOAD_DELIVERY),
then climb back to the zigzag altitude so the mission can fly on to fence corner 4.

    ALIGN     P-control on the solvePnP position of the matched QR at the zigzag altitude (constant altitude,
              heading held) until within align_radius_m for align_results results.  QR lost -> SEARCH.
    SEARCH    hover search_timeout_s waiting for it -> ALIGN, else failed
    DESCEND   straight down to drop_alt_m (no centring, the camera is not used), slower over the last metre
    HOVER     hold still drop_hold_s (no alignment)
    DELIVER   spool: lower -> settle -> retract (blocking; zero velocity sent all the time)
    CLIMB     straight up to SEARCH_ALT_M -> outcome "delivered"
Failures before the drop -> outcome "failed: why" (the mission lands, or continues: qr_drop.on_fail).
"""
import math
import time

import config as sky
from phases import Phase
from util import Abort, clamp, slew

ALIGN, SEARCH, DESCEND, HOVER, DELIVER, CLIMB = "ALIGN", "SEARCH", "DESCEND", "HOVER", "DELIVER", "CLIMB"


class QRTrack:
    """Smoothed body position (forward, right) of the matched QR (qr_pnp_align.py Mission.update_track)."""

    def __init__(self, m):
        self.m, self.c = m, m.st.qr
        self.reset()

    def reset(self):
        self.est, self.misses = None, self.c.lost_results         # starts "lost"

    def update(self, out):
        """Once per NEW match-mode vision result."""
        p = out.pose
        if p is None:
            self.misses += 1
            return
        alt = self.m.drone.rel_alt
        if alt > 0.5 and abs(p["height"] - alt) > self.c.max_height_err * alt:
            self.misses += 1
            self.m.note = f"pose rejected: height {p['height']:.2f} m vs alt {alt:.2f} m (check qr_size_m)"
            return
        a = self.c.ema_alpha
        if self.lost():
            self.est = [p["fwd"], p["right"]]       # re-acquired: no smoothing from a stale value
        else:
            self.est = [a * p["fwd"] + (1 - a) * self.est[0], a * p["right"] + (1 - a) * self.est[1]]
        self.misses = 0

    def lost(self):
        return self.est is None or self.misses >= self.c.lost_results

    def err(self):
        return None if self.est is None else math.hypot(*self.est)


class QRDropPhase(Phase):
    NAME = "QR_DROP"

    def __init__(self, m, track):
        super().__init__(m)
        self.track = track
        self.aligned_count = 0
        self._tick_t = 0.0

    def start(self):
        self.c = self.m.st.qr_drop
        if self.m.vision.mode != "match":           # already matching after QR_CHECK: keep its vote history
            self.m.vision.set_mode("match")
        self.set_state(ALIGN, f"aligning over the QR at {self.m.drone.rel_alt:.1f} m")

    def set_state(self, new, reason):
        super().set_state(new, reason)
        if new == ALIGN:
            self.aligned_count = 0

    def uses_camera(self):
        return self.state in (ALIGN, SEARCH)

    def uses_qr_vision(self):
        return self.state in (ALIGN, SEARCH)

    def holds_for_gimbal(self):
        return self.state in (ALIGN, SEARCH)

    def control(self, dt):
        """P-controller on the smoothed QR position, with deadband, clamp and rate limit."""
        c, m = self.c, self.m

        def axis(err, current):
            e = 0.0 if abs(err) <= c.deadband_m else err - math.copysign(c.deadband_m, err)
            return slew(current, clamp(c.kp * e, -c.max_speed, c.max_speed), c.accel * dt)

        vx, vy = axis(self.track.est[0], m.vx), axis(self.track.est[1], m.vy)
        sp = math.hypot(vx, vy)
        if sp > c.max_speed:
            vx, vy = vx * c.max_speed / sp, vy * c.max_speed / sp
        return vx, vy

    def step(self, dt):
        m, c, trk, d = self.m, self.c, self.track, self.m.drone
        m.update_redzones()
        if self.state in (ALIGN, SEARCH):
            m.redzone_guard()
            o = m.out
            if m.new_out and o.mode == "match":
                trk.update(o)

        if self.state == SEARCH:
            if not trk.lost():
                self.set_state(ALIGN, f"QR back at fwd {trk.est[0]:+.2f} m, right {trk.est[1]:+.2f} m")
                return None
            if self.elapsed() > c.search_timeout_s:
                m.zero()
                return f"failed: QR lost for {c.search_timeout_s} s"
            m.zero("QR lost: hovering, waiting for it")
            return None

        if self.state == ALIGN:
            if trk.lost():
                self.set_state(SEARCH, f"QR lost during ALIGN - hovering {c.search_timeout_s} s")
                return None
            if self.elapsed() > c.align_timeout_s:
                m.zero()
                return f"failed: align timeout {c.align_timeout_s} s"
            if trk.misses:
                m.zero("QR missed this frame, holding")
                return None
            m.send(*self.control(dt))
            e = trk.err()
            self.note = f"align: fwd {trk.est[0]:+.2f} m, right {trk.est[1]:+.2f} m, error {e:.2f} m"
            if not m.new_out:
                return None                          # count alignment once per vision result
            self.aligned_count = self.aligned_count + 1 if e < c.align_radius_m else 0
            if self.aligned_count >= c.align_results:
                alt = d.rel_alt
                m.vision.set_mode("idle")            # from here on the camera is not used (display only)
                if alt > c.drop_alt_m + c.alt_tol_m:
                    self.set_state(DESCEND, f"within {c.align_radius_m} m for {self.aligned_count} results "
                                            f"(error {e:.2f} m) at {alt:.1f} m - straight down to {c.drop_alt_m} m")
                else:
                    self.set_state(HOVER, f"aligned at {alt:.1f} m - holding {c.drop_hold_s} s, then the drop")
            return None

        if self.state == DESCEND:
            # straight down from the alignment point: no centring (final_qr_mission.py)
            alt = d.rel_alt
            if alt <= c.drop_alt_m + c.alt_tol_m:
                m.zero()
                self.set_state(HOVER, f"at {alt:.2f} m (drop altitude {c.drop_alt_m} m) - holding {c.drop_hold_s} s")
                return None
            if self.elapsed() > c.descend_timeout_s:
                m.zero()
                return f"failed: descend timeout {c.descend_timeout_s} s at {alt:.1f} m"
            target = min(c.descend_speed, max(0.1, 0.5 * (alt - c.drop_alt_m)))
            m.send(0.0, 0.0, slew(m.vz, target, c.accel * dt))
            self.note = f"straight down {alt:.2f} -> {c.drop_alt_m} m"
            return None

        if self.state == HOVER:
            m.zero(f"hold {self.elapsed():.1f} / {c.drop_hold_s} s before the drop")
            if self.elapsed() >= c.drop_hold_s:
                self.deliver()
            return None

        if self.state == CLIMB:
            err = sky.SEARCH_ALT_M - d.rel_alt
            if err <= 0.3:
                m.zero()
                return "delivered"
            if self.elapsed() > c.climb_timeout_s:
                raise Abort(f"climb timeout {c.climb_timeout_s} s at {d.rel_alt:.1f} m")
            m.send(0.0, 0.0, -clamp(0.8 * err, 0.1, c.climb_speed))
            self.note = f"climbing back {d.rel_alt:.2f} -> {sky.SEARCH_ALT_M} m"
            return None
        return None

    # ------------------------------------------------------------ payload
    def deliver(self):
        m = self.m
        m.zero()
        sp = m.spool
        self.set_state(DELIVER, f"lowering {sp.lower_time_s} s, settling {sp.settle_s} s, retracting "
                                f"{sp.raise_time_s} s at {m.drone.rel_alt:.2f} m")
        sp.deliver(self.interlock, self.tick)       # SpoolError -> the mission aborts (LAND)
        self.log.info("PAYLOAD DELIVERED, rope retracted")
        self.set_state(CLIMB, f"climbing back to {sky.SEARCH_ALT_M} m")

    def interlock(self):
        """(ok, why) for lowering / settling. A mode change by the pilot raises PilotTookOver."""
        d = self.m.drone
        d.check_pilot()
        if not d.armed():
            return False, "vehicle disarmed"
        return d.telemetry_ok()

    def tick(self):
        """Every ~50 ms while the spool runs: at loop_hz, hold position, log and update the display."""
        m = self.m
        now = time.time()
        if now - self._tick_t < 1.0 / m.st.mission.loop_hz:
            return
        self._tick_t = now
        d = m.drone
        if d.flightmode == "GUIDED" and d.armed() and not d.rc_failsafe:   # never command after a takeover
            m.send(0.0, 0.0)
        m.frame, ts = m.cam.read()
        self.note = f"payload: {m.spool.phase} {now - m.spool.phase_t0:.1f} s"
        m.log_row(now, now - ts if ts else float("nan"))
        m.show()
