#!/usr/bin/env python3
"""
qr_payload_drop.py  --  SAE AeroTHON 2026, Team VaanYukthi
qr_detect_align.py with a payload drop: after the hover over the QR, lower the payload on the spool,
let the hook release it, retract the rope, then return to launch.

    PREFLIGHT -> TAKEOFF -> FORWARD -> ALIGN -> HOVER (6 s) -> PAYLOAD_DELIVERY -> RTL
                                                                 lower 10 s (PWM 1300)
                                                                 settle 3 s (neutral)
                                                                 retract 10 s (PWM 1700)

  * PREFLIGHT also sends the spool neutral and checks the FC accepts it (SERVO9_FUNCTION = 0), so a
    servo problem stops the script on the ground, not over the QR.
  * PAYLOAD_DELIVERY: zero velocity (GUIDED holds position on GPS), no vision corrections - the rope
    and payload hang in the camera view. The spool commands go over the mission's own MAVLink link.
  * Lowering / settling stops (neutral) if the pilot changes mode, radio failsafe, disarm or stale
    telemetry. The rope paid out so far is then retracted (in proportion), and the mission stops.
  * Ctrl-C: spool to neutral at once (no retract), zero velocity, then LAND (--abort-action).
    Bring the rope back afterwards with:  python spool_servo.py --pwm 1700 --time <seconds>
  * After the delivery: RTL (--after-delivery land | hold to change). RTL first climbs to RTL_ALT:
    check that parameter before flying.
  * No QR found: same as qr_detect_align.py (land in place / hold), no payload drop.

DRY-RUN IS THE DEFAULT (spool and flight commands are only printed):
    python qr_payload_drop.py --qr-size-m 0.19
    python qr_payload_drop.py --fly --qr-size-m 0.19                 # REAL FLIGHT
    python qr_payload_drop.py --fly --lower-time-s 8 --raise-time-s 9 --servo-num 9

Bench-test the spool alone first: python spool_servo.py --test
"""
import time
from dataclasses import dataclass

import qr_pnp_align as base
from green_banner_align import Abort
from qr_detect_align import DONE, DetectConfig, DetectMission
from spool_servo import (LOWER_TIME_S, MAX_RUN_S, PWM_NEUTRAL, RAISE_TIME_S, SERVO_NUM, SETTLE_S, SpoolError,
                         SpoolServo)

PAYLOAD_DELIVERY, RTL = "PAYLOAD_DELIVERY", "RTL"


@dataclass
class PayloadConfig(DetectConfig):
    servo_num: int = SERVO_NUM              # FC servo output of the spool (S9, mapping not yet confirmed)
    lower_time_s: float = LOWER_TIME_S
    settle_s: float = SETTLE_S
    raise_time_s: float = RAISE_TIME_S
    after_delivery: str = "rtl"             # "rtl" | "land" in place | "hold" for the pilot

    CHOICES = dict(DetectConfig.CHOICES, after_delivery=("rtl", "land", "hold"))

    def check(self):
        errs = super().check()
        for k in ("lower_time_s", "raise_time_s"):
            if not 0 < getattr(self, k) <= MAX_RUN_S:
                errs.append(f"{k} {getattr(self, k)} outside 0..{MAX_RUN_S} s")
        if not 0 <= self.settle_s <= 30.0:
            errs.append(f"settle_s {self.settle_s} outside 0..30 s")
        if self.after_delivery not in ("rtl", "land", "hold"):
            errs.append("after_delivery must be 'rtl', 'land' or 'hold'")
        return errs


class PayloadMission(DetectMission):
    NAME = "qr_payload_drop"

    def __init__(self, cfg, log):
        super().__init__(cfg, log)
        self.spool = None
        self._tick_t = 0.0

    def preflight(self):
        super().preflight()
        c = self.cfg
        self.spool = SpoolServo(self.drone, servo_num=c.servo_num, lower_time_s=c.lower_time_s,
                                settle_s=c.settle_s, raise_time_s=c.raise_time_s)
        self.spool.request_output()
        try:
            self.spool.set_pwm(PWM_NEUTRAL)
        except SpoolError as exc:
            raise Abort(f"spool servo check failed: {exc}")
        self.log.info(f"spool servo {c.servo_num} OK: neutral accepted, FC output {self.spool.read_output()}")

    # ------------------------------------------------------------ delivery
    def on_hovered(self, reason):
        c = self.cfg
        self.zero()
        self.set_state(PAYLOAD_DELIVERY, f"{reason} - lowering {c.lower_time_s} s, settling {c.settle_s} s, "
                                         f"retracting {c.raise_time_s} s")
        self.spool.deliver(self.delivery_interlock, self.delivery_tick)
        self.log.info("payload delivered, rope retracted")
        self.zero()
        if c.after_delivery == "rtl":
            self.set_state(RTL, "payload delivered - returning to launch")
            self.drone.rtl()
            return True
        if c.after_delivery == "land":
            return self.land("payload delivered - landing in place")
        self.set_state(DONE, "payload delivered - holding for the pilot")
        return False

    def delivery_interlock(self):
        """(ok, why) for lowering / settling. A mode change by the pilot raises PilotTookOver."""
        d = self.drone
        d.check_pilot()
        if not d.armed():
            return False, "vehicle disarmed"
        return d.telemetry_ok(self.cfg.hb_timeout, self.cfg.pos_timeout)

    def delivery_tick(self):
        """Every ~50 ms while the spool runs: at loop_hz, hold position, log and update the display."""
        now = time.time()
        if now - self._tick_t < 1.0 / self.cfg.loop_hz:
            return
        self._tick_t = now
        d = self.drone
        if d.flightmode == "GUIDED" and d.armed() and not d.rc_failsafe:   # never command after a takeover
            self.send(0.0, 0.0)
        out = self.vision.latest()
        if out is not None:
            self.out = out                          # live picture only, no tracking / control
        self.note = f"payload: {self.spool.phase} {now - self.spool.phase_t0:.1f} s"
        self.log_row(now, now - self.out.ts if self.out is not None else float("nan"), False)
        self.show()

    def emergency(self, reason):
        if self.spool is not None:
            self.spool.stop()
        super().emergency(reason)


if __name__ == "__main__":
    base.main(PayloadConfig, PayloadMission, __doc__)
