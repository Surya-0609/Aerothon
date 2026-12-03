"""
gimbal_keeper.py  --  SAE AeroTHON 2026, Team VaanYukthi
Keeps the SIYI A8 mini at the pitch the current phase needs, for the whole flight.
(GimbalKeeper + set_gimbal_pitch from the green banner / final QR missions, with a target that can change.)

    QR register, red zone, QR check / drop : -90 deg (straight down)
    green / blue banner                    : -45 deg (forward-down)

A background thread re-sends the pitch every check_s and reads it back: the HM30 radio loses UDP packets in
bursts, and the A8 mini comes back from a reset looking forward. set_target() sends at once. status() tells the
mission whether the camera is at the target (every ground position assumes it is): while it is not, the mission
holds; for longer than the limit it lands.
"""
import threading
import time

from gimbal_control import SiyiGimbal

GIMBAL_TOL_DEG = 5.0        # reported pitch within this of the target = on target
CONFIRM_S = 8.0             # preflight: keep commanding / reading back this long


class GimbalKeeper:
    def __init__(self, target_deg, check_s, lost_abort_s, switch_timeout_s, log):
        self.g = SiyiGimbal(timeout=0.3)
        self.check_s, self.lost_abort_s, self.switch_timeout_s, self.log = check_s, lost_abort_s, switch_timeout_s, log
        self.lock = threading.Lock()
        self.target = target_deg
        self.pitch = None                   # last reported pitch (deg), None = no reply yet
        self.on = False                     # last reading within GIMBAL_TOL_DEG of the target
        self.t_change = time.time()         # when the target was last changed
        self.t_on = None                    # last time a reading was on target (None = not since the change)
        self._kick = threading.Event()
        self._stop = threading.Event()
        self.thread = None

    # ------------------------------------------------------------ preflight
    def confirm(self, timeout=CONFIRM_S):
        """Main thread, before the keeper thread runs: command + read back until on target. True / False."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.g.set_angle(0.0, self.target)
                t_cmd = time.time()
                while time.time() - t_cmd < 0.5:
                    if self._read():
                        self.log.info(f"gimbal confirmed: pitch {self.pitch:.1f} deg (target {self.target} deg)")
                        return True
            except OSError as exc:
                self.log.warning(f"gimbal: {exc}")
                time.sleep(0.2)
        self.log.warning(f"gimbal NOT confirmed at pitch {self.target} deg in {timeout:.0f} s (last reported: "
                         f"{'no reply' if self.pitch is None else f'{self.pitch:.1f} deg'})")
        return False

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ thread
    def _read(self):
        att = self.g.get_attitude()
        if att is None:
            return False                    # no reply: keep the last known state
        now = time.time()
        with self.lock:
            self.pitch = att[1]
            was_on, self.on = self.on, abs(self.pitch - self.target) <= GIMBAL_TOL_DEG
            if self.on:
                self.t_on = now
        if was_on and not self.on:
            self.log.warning(f"gimbal at pitch {self.pitch:.1f} deg, not {self.target} deg - holding, re-commanding")
        return self.on

    def _run(self):
        while not self._stop.is_set():
            try:
                self.g.set_angle(0.0, self.target)      # re-sent every time: a single UDP packet can be lost
                self._read()
            except OSError as exc:
                self.log.warning(f"gimbal: {exc}")
            self._kick.wait(self.check_s)
            self._kick.clear()

    # ------------------------------------------------------------ mission side
    def set_target(self, deg):
        with self.lock:
            if deg == self.target:
                return
            self.target, self.on, self.t_on, self.t_change = deg, False, None, time.time()
        self.log.info(f"gimbal: new target pitch {deg} deg")
        self._kick.set()

    def status(self):
        """(on_target, off_s, limit_s). off_s = seconds not confirmed on target (since the last on-target reading,
        or since the target was changed). limit_s = how long that may last before the mission lands."""
        with self.lock:
            now = time.time()
            if self.on:
                return True, 0.0, self.lost_abort_s
            if self.t_on is None:           # still moving to a new target
                return False, now - self.t_change, self.switch_timeout_s
            return False, now - self.t_on, self.lost_abort_s

    def close(self):
        self._stop.set()
        self._kick.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.g.close()
