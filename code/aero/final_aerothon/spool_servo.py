#!/usr/bin/env python3
"""
spool_servo.py  --  SAE AeroTHON 2026, Team VaanYukthi
Payload spool: the offboard laptop drives the continuous-rotation servo on the flight controller.

    laptop -> MAVLink link of the mission (drone_config.json "conn") -> HM30 -> STRIX H7 (ArduCopter 4.6.1)
    -> servo output S9 -> continuous-rotation servo -> worm-gear spool, Dyneema rope, passive hook
       (the hook opens by itself when the payload touches the ground)

The laptop sends MAV_CMD_DO_SET_SERVO (servo number, PWM); ArduPilot generates the PWM.
A continuous-rotation servo has no position: the rope length is TIME x speed. There is no end stop,
so retracting longer than was lowered winds the hook into the spool - deliver() retracts only in
proportion to the time actually spent lowering.

FLIGHT CONTROLLER SETUP (Mission Planner > Config > Full Parameter List):
    SERVO9_FUNCTION = 0 (Disabled)  - DO_SET_SERVO is refused on an output that has a function
    SERVO9_MIN/MAX  = 1000/2000, SERVO9_TRIM = 1500
    Safety switch engaged -> outputs are off: press it, or add channel 9 to BRD_SAFETY_MASK for the bench.
    S9 -> SERVO9 mapping is NOT confirmed yet: check with --test (the reported output must follow).

Inside a mission: reuse the mission's link, never open a second one.
    spool = SpoolServo(drone)               # drone_control.Drone (or DryRunDrone: prints only)
    spool.deliver(interlock, tick)          # interlock() -> (ok, why); tick() called every ~50 ms

Bench test (opens its own link - do NOT run it while a mission script is connected):
    python spool_servo.py --stop                    # neutral (servo stops)
    python spool_servo.py --pwm 1300 --time 2       # spin 2 s, then neutral
    python spool_servo.py --test                    # neutral / down / neutral / up, prints FC output
    python spool_servo.py --deliver                 # lower -> settle -> retract, as in the mission
    python spool_servo.py --servo 10 --connect udpin:0.0.0.0:14551 --test

Every spin ends at neutral (try/finally), including errors and Ctrl-C.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                    # drone_control.py / set_mode.py are in this folder
    sys.path.insert(0, HERE)

from pymavlink import mavutil

# ---- TUNABLES: built-in defaults. drone_config.json, section "spool", overrides them (edit it there) ----
SERVO_NUM = 9               # FC servo output (S9 -> SERVO9 mapping NOT yet confirmed)
PWM_NEUTRAL = 1500          # servo stopped (trim the servo's pot if it creeps)
PWM_DOWN = 1100             # lowers the payload
PWM_UP = 1900               # retracts the rope
PWM_MIN, PWM_MAX = 1000, 2000
LOWER_TIME_S = 10.0         # full lowering from the hover altitude
SETTLE_S = 3.0              # wait at neutral for the hook to open on the ground
RAISE_TIME_S = 10.0         # full retract (a cut-short lowering is retracted in proportion)
MAX_RUN_S = 30.0            # no single spin longer than this
HB_MAX_AGE_S = 2.0          # no message from the autopilot for this long = link stale
ACK_TIMEOUT_S = 0.7         # per try
ACK_TRIES = 3
POLL_S = 0.05               # link / interlock poll period while spinning
OUTPUT_HZ = 4.0             # SERVO_OUTPUT_RAW rate requested from the FC
TEST_STEP_S = 2.0           # --test: duration of each step

from drone_control import DEFAULT_DRONE_CONFIG, load_section  # noqa: E402

_SPOOL_KEYS = ("SERVO_NUM", "PWM_NEUTRAL", "PWM_DOWN", "PWM_UP", "PWM_MIN", "PWM_MAX", "LOWER_TIME_S", "SETTLE_S",
               "RAISE_TIME_S", "MAX_RUN_S", "HB_MAX_AGE_S", "ACK_TIMEOUT_S", "ACK_TRIES", "TEST_STEP_S")


def _load_spool_config(path=DEFAULT_DRONE_CONFIG):
    """Module defaults <- section "spool" of drone_config.json (keys in lower case). Checked: a wrong value
    stops here, before any servo command."""
    g = globals()
    p = load_section("spool", {k.lower(): g[k] for k in _SPOOL_KEYS}, path)
    errs = []
    if not 800 <= p["pwm_min"] < p["pwm_max"] <= 2200:
        errs.append(f"pwm_min/pwm_max {p['pwm_min']}/{p['pwm_max']} must satisfy 800 <= min < max <= 2200")
    for k in ("pwm_neutral", "pwm_down", "pwm_up"):
        if not p["pwm_min"] <= p[k] <= p["pwm_max"]:
            errs.append(f"{k} {p[k]} outside pwm_min..pwm_max ({p['pwm_min']}..{p['pwm_max']})")
    if len({p["pwm_neutral"], p["pwm_down"], p["pwm_up"]}) < 3:
        errs.append("pwm_neutral, pwm_down and pwm_up must all be different")
    if not 0 < p["max_run_s"] <= 120:
        errs.append(f"max_run_s {p['max_run_s']} outside 0..120 s")
    for k in ("lower_time_s", "raise_time_s", "test_step_s"):
        if not 0 < p[k] <= p["max_run_s"]:
            errs.append(f"{k} {p[k]} outside 0..max_run_s ({p['max_run_s']} s)")
    if not 0 <= p["settle_s"] <= 30:
        errs.append(f"settle_s {p['settle_s']} outside 0..30 s")
    if p["hb_max_age_s"] <= 0 or p["ack_timeout_s"] <= 0 or p["ack_tries"] < 1:
        errs.append("hb_max_age_s and ack_timeout_s must be > 0, ack_tries >= 1")
    if not 1 <= p["servo_num"] <= 16:
        errs.append(f"servo_num {p['servo_num']} outside 1..16")
    if errs:
        raise ValueError(f"bad \"spool\" section in {path}:\n    " + "\n    ".join(errs))
    g.update({k: p[k.lower()] for k in _SPOOL_KEYS})


_load_spool_config()

MAV_CMD_DO_SET_SERVO = mavutil.mavlink.MAV_CMD_DO_SET_SERVO
MAV_RESULT_ACCEPTED = mavutil.mavlink.MAV_RESULT_ACCEPTED


class SpoolError(RuntimeError):
    """The spool could not be commanded (refused, no ACK, stale link, interlock)."""


def result_name(result):
    try:
        return mavutil.mavlink.enums["MAV_RESULT"][result].name
    except KeyError:
        return str(result)


class SpoolServo:
    def __init__(self, master=None, conn_str=None, servo_num=SERVO_NUM,
                 lower_time_s=LOWER_TIME_S, settle_s=SETTLE_S, raise_time_s=RAISE_TIME_S):
        """master: a drone_control.Drone -> its link and pump() are shared (messages arrive through
        Drone.listeners, nothing is read here); a DryRunDrone -> commands are only printed;
        a pymavlink connection that nobody else reads; or None -> connect to conn_str
        (default: the "conn" of drone_config.json, the same link as the QR mission)."""
        self.servo_num = servo_num
        self.lower_time_s, self.settle_s, self.raise_time_s = lower_time_s, settle_s, raise_time_s
        self.drone = master if hasattr(master, "pump") else None
        self.dry = self.drone is not None and not hasattr(self.drone, "m")
        if self.drone is not None:
            self.m = getattr(self.drone, "m", None)
            if not self.dry:
                self.drone.listeners.append(self._on_msg)
        elif master is not None:
            self.m = master
        else:
            from drone_control import DroneConfig
            from set_mode import connect
            self.m = connect(conn_str or DroneConfig.load().conn)
        self.acks = {}              # command id -> (result, time received)
        self.output = None          # (servoN_raw, time received) from SERVO_OUTPUT_RAW
        self.last_rx = time.time()  # last message of any type from the autopilot
        self._last_hb_sent = 0.0
        self._output_requested = False
        self.pwm = None             # last PWM the FC accepted
        self.phase = "idle"         # lowering / settling / retracting, for logs and display
        self.phase_t0 = time.time()
        self.paid_out_s = 0.0       # seconds spun down minus retracted (scaled), during deliver()
        self.last_run_s = 0.0       # how long the last run_for() actually spun

    # ------------------------------------------------------------ link
    def _on_msg(self, msg):
        if msg.get_srcSystem() == self.m.target_system and msg.get_srcComponent() == self.m.target_component:
            self.last_rx = time.time()          # any autopilot message proves the link (heartbeats get lost)
        t = msg.get_type()
        if t == "COMMAND_ACK":
            self.acks[msg.command] = (msg.result, time.time())
        elif t == "SERVO_OUTPUT_RAW" and msg.port == 0:
            self.output = (getattr(msg, f"servo{self.servo_num}_raw", None), time.time())
        elif t == "STATUSTEXT" and self.drone is None:  # Drone.pump() prints them itself
            print(f"[FC] {msg.text}")

    def pump(self):
        """Process pending messages: through Drone.pump() when shared, else read our own link."""
        if self.drone is not None:
            self.drone.pump()
            return
        now = time.time()
        if now - self._last_hb_sent >= 1.0:
            self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self._last_hb_sent = now
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            self._on_msg(msg)

    def heartbeat_age(self):
        """Seconds since the last message (any type) from the autopilot."""
        if self.dry:
            return 0.0
        if self.drone is not None:
            return self.drone.heartbeat_age()
        return time.time() - self.last_rx

    def _sleep_pumping(self, seconds):
        end = time.time() + seconds
        while True:
            self.pump()
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(POLL_S, left))

    # ------------------------------------------------------------ commands
    def _send(self, pwm, confirmation=0):
        if self.dry:
            print(f"[DRY-RUN] would send: MAV_CMD_DO_SET_SERVO servo={self.servo_num} pwm={pwm}")
            return
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     MAV_CMD_DO_SET_SERVO, confirmation, self.servo_num, pwm, 0, 0, 0, 0, 0)

    def _wait_ack(self, t_sent):
        """MAV_RESULT of the DO_SET_SERVO ACK received after t_sent, or None on timeout."""
        end = t_sent + ACK_TIMEOUT_S
        while time.time() < end:
            self.pump()
            ack = self.acks.get(MAV_CMD_DO_SET_SERVO)
            if ack and ack[1] >= t_sent:
                return ack[0]
            time.sleep(0.01)
        return None

    def set_pwm(self, pwm):
        """Clamp, refuse on a stale link, send DO_SET_SERVO, wait for its ACK (ACK_TRIES tries).
        Raises SpoolError if the FC refuses or never answers."""
        pwm = int(min(max(pwm, PWM_MIN), PWM_MAX))
        self.pump()
        age = self.heartbeat_age()
        if age > HB_MAX_AGE_S:
            raise SpoolError(f"not sending PWM {pwm}: no message from the autopilot for {age:.1f} s")
        if self.dry:
            self._send(pwm)
            self.pwm = pwm
            return
        for attempt in range(ACK_TRIES):
            t_sent = time.time()
            self._send(pwm, confirmation=attempt)
            result = self._wait_ack(t_sent)
            if result is None:
                continue
            if result != MAV_RESULT_ACCEPTED:
                raise SpoolError(f"FC refused DO_SET_SERVO servo {self.servo_num} PWM {pwm}: {result_name(result)}. "
                                 f"SERVO{self.servo_num}_FUNCTION must be 0 (Disabled), and the output must exist.")
            self.pwm = pwm
            return
        raise SpoolError(f"no COMMAND_ACK for DO_SET_SERVO servo {self.servo_num} PWM {pwm} "
                         f"after {ACK_TRIES} tries (link?)")

    def stop(self):
        """Neutral, sent even when the link looks stale. Never raises (used in finally blocks).
        Returns True when the FC acknowledged it."""
        try:
            if self.dry:
                self._send(PWM_NEUTRAL)
                self.pwm = PWM_NEUTRAL
                return True
            for attempt in range(ACK_TRIES):
                t_sent = time.time()
                self._send(PWM_NEUTRAL, confirmation=attempt)
                if self._wait_ack(t_sent) == MAV_RESULT_ACCEPTED:
                    self.pwm = PWM_NEUTRAL
                    return True
            print(f"[!] SPOOL: neutral NOT acknowledged - the servo may still be turning. "
                  f"Send it again: python spool_servo.py --stop")
        except Exception as exc:
            print(f"[!] SPOOL: stop failed ({exc}) - the servo may still be turning")
        return False

    def run_for(self, pwm, seconds, interlock=None, tick=None):
        """Spin at pwm for `seconds`, polling the link (and interlock) every POLL_S, then neutral -
        ALWAYS, also on exceptions and Ctrl-C. interlock() -> (ok, why): not ok stops the spin
        with SpoolError. tick() is called every poll (display, setpoints). Returns the spin time."""
        self.last_run_s = 0.0
        if not 0 < seconds <= MAX_RUN_S:
            raise SpoolError(f"spin time {seconds} s outside 0..{MAX_RUN_S} s")
        t0 = None
        try:
            self.set_pwm(pwm)
            t0 = time.time()
            while time.time() - t0 < seconds:
                self.pump()
                age = self.heartbeat_age()
                if age > HB_MAX_AGE_S:
                    raise SpoolError(f"link stale while spinning: no message from the autopilot for {age:.1f} s")
                if interlock is not None:
                    ok, why = interlock()
                    if not ok:
                        raise SpoolError(f"interlock: {why}")
                if tick is not None:
                    tick()
                time.sleep(POLL_S)
        finally:
            self.last_run_s = 0.0 if t0 is None else time.time() - t0
            self.stop()
        return self.last_run_s

    def _set_phase(self, phase):
        self.phase, self.phase_t0 = phase, time.time()
        print(f"[SPOOL] {phase}")

    # ------------------------------------------------------------ payload sequence
    def lower(self, interlock=None, tick=None, seconds=None):
        self._set_phase("lowering")
        try:
            self.run_for(PWM_DOWN, seconds or self.lower_time_s, interlock, tick)
        finally:
            self.paid_out_s += self.last_run_s
            self._set_phase("idle")

    def retract(self, tick=None, seconds=None):
        """No interlock: the hook is always brought back (link loss / Ctrl-C still stop it)."""
        self._set_phase("retracting")
        try:
            self.run_for(PWM_UP, seconds or self.raise_time_s, None, tick)
        finally:
            self.paid_out_s = max(0.0, self.paid_out_s - self.last_run_s * self.lower_time_s / self.raise_time_s)
            self._set_phase("idle")

    def settle(self, interlock=None, tick=None):
        """Wait at neutral for the hook to release the payload on the ground."""
        self._set_phase("settling")
        end = time.time() + self.settle_s
        try:
            while time.time() < end:
                self.pump()
                if interlock is not None:
                    ok, why = interlock()
                    if not ok:
                        raise SpoolError(f"interlock: {why}")
                if tick is not None:
                    tick()
                time.sleep(POLL_S)
        finally:
            self._set_phase("idle")

    def deliver(self, interlock=None, tick=None):
        """interlock -> lower -> settle -> retract. If lowering or settling fails, the rope that was
        paid out is still retracted (in proportion), then the error is raised. Ctrl-C: neutral, no retract."""
        if interlock is not None:
            ok, why = interlock()
            if not ok:
                raise SpoolError(f"not delivering: {why}")
        self.paid_out_s = 0.0
        try:
            self.lower(interlock, tick)
            self.settle(interlock, tick)
        except Exception as exc:
            print(f"[!] SPOOL: delivery interrupted ({exc}) - retracting what was paid out")
            self._retract_paid_out(tick)
            raise
        self._retract_paid_out(tick)

    def _retract_paid_out(self, tick=None):
        seconds = self.paid_out_s * self.raise_time_s / self.lower_time_s
        if seconds > 0.05:
            self.retract(tick, seconds)

    # ------------------------------------------------------------ feedback
    def request_output(self, hz=OUTPUT_HZ):
        """Ask the FC to stream SERVO_OUTPUT_RAW (what it really outputs on each servo)."""
        self._output_requested = True
        if self.dry:
            print(f"[DRY-RUN] would send: MAV_CMD_SET_MESSAGE_INTERVAL SERVO_OUTPUT_RAW {hz:g} Hz")
            return
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                     mavutil.mavlink.MAVLINK_MSG_ID_SERVO_OUTPUT_RAW, int(1e6 / hz), 0, 0, 0, 0, 0)

    def read_output(self, timeout=1.0):
        """servoN_raw the FC reports (PWM in us), or None if no fresh SERVO_OUTPUT_RAW arrived.
        Servos 9-16 are only in MAVLink2 messages."""
        if self.dry:
            return self.pwm
        if not self._output_requested:
            self.request_output()
        t_call = time.time()
        end = t_call + timeout
        while time.time() < end:
            self.pump()
            if self.output and self.output[1] >= t_call:
                return self.output[0]
            time.sleep(0.02)
        return None


# =====================================================================
# CLI (bench test)
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stop", action="store_true", help="send neutral")
    g.add_argument("--pwm", type=int, help=f"spin at this PWM ({PWM_MIN}..{PWM_MAX}) for --time seconds")
    g.add_argument("--test", action="store_true", help="neutral / down / neutral / up, printing the FC output")
    g.add_argument("--deliver", action="store_true", help="lower -> settle -> retract")
    g.add_argument("--show-config", action="store_true", help="print the spool settings in use and exit")
    ap.add_argument("--time", type=float, help=f"seconds for --pwm (max {MAX_RUN_S})")
    ap.add_argument("--servo", type=int, default=SERVO_NUM, help=f"FC servo output (default {SERVO_NUM})")
    ap.add_argument("--connect", default=None, help="MAVLink connection (default: drone_config.json conn)")
    a = ap.parse_args()
    if a.pwm is not None and a.time is None:
        ap.error("--pwm needs --time (no open-ended spin)")
    if a.show_config:
        print(f"spool settings ({DEFAULT_DRONE_CONFIG}, section \"spool\"):")
        for k in _SPOOL_KEYS:
            print(f"  {k.lower():14s} {globals()[k]}")
        return

    spool = SpoolServo(conn_str=a.connect, servo_num=a.servo)
    spool.request_output()
    last_print = [0.0]

    def show_output():
        if time.time() - last_print[0] >= 0.5:
            last_print[0] = time.time()
            out = spool.output[0] if spool.output else None
            print(f"    commanded {spool.pwm}   FC SERVO{a.servo} output {out if out else 'n/a'}")

    try:
        if a.stop:
            ok = spool.stop()
            print(f"neutral {'acknowledged' if ok else 'NOT acknowledged'}; FC output {spool.read_output()}")
        elif a.pwm is not None:
            ran = spool.run_for(a.pwm, a.time, tick=show_output)
            print(f"spun {ran:.2f} s at {a.pwm}, back to neutral; FC output {spool.read_output()}")
        elif a.test:
            for name, pwm in (("neutral", PWM_NEUTRAL), ("down", PWM_DOWN), ("neutral", PWM_NEUTRAL), ("up", PWM_UP)):
                print(f"[TEST] {name} ({pwm}) for {TEST_STEP_S} s")
                spool.run_for(pwm, TEST_STEP_S, tick=show_output)
            print(f"[TEST] done, neutral; FC output {spool.read_output()}  "
                  f"(n/a = no SERVO_OUTPUT_RAW with servo{a.servo}_raw: MAVLink1 link, or wrong output)")
        else:
            spool.deliver(tick=show_output)
            print("delivery done")
    except KeyboardInterrupt:
        print("\nCtrl-C: spool stopped at neutral")
    except SpoolError as exc:
        sys.exit(f"[!] {exc}")


if __name__ == "__main__":
    main()
