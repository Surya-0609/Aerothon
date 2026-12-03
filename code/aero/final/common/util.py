"""
util.py  --  SAE AeroTHON 2026, Team VaanYukthi
Small helpers shared by every phase of the final mission (from green_banner_align.py).
"""
import logging
import os
import sys
import time


class Abort(Exception):
    """Mission must stop: zero velocity, then LAND (or the abort_action of the config)."""


class LoiterAbort(Exception):
    """SkyScan safety layer asked for a flight mode: switch to it and send nothing more.
    mode None = HOLD_MODE of skyscan/config.py (POSHOLD: the pilot takes over with the sticks), or "RTL"."""

    def __init__(self, msg, mode=None):
        super().__init__(msg)
        self.mode = mode


class StopCommanding(Exception):
    """Stop sending at once and change nothing (GPS fix lost: ArduPilot's own failsafe is in charge)."""


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def slew(current, target, max_step):
    return current + clamp(target - current, -max_step, max_step)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


LOG_FORMAT = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%H:%M:%S")


def setup_logging(log_dir, name, to_file=True):
    """Logger `name` printing to the terminal (+ a new <name>_<time>.log in log_dir when to_file)."""
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(LOG_FORMAT)
    log.addHandler(h)
    if to_file:
        add_file_handler(log, log_dir, name)
    return log


def add_file_handler(log, log_dir, name):
    """New <name>_<time>.log in log_dir (one per mission run). Returns the handler."""
    os.makedirs(log_dir, exist_ok=True)
    h = logging.FileHandler(os.path.join(log_dir, time.strftime(f"{name}_%Y%m%d_%H%M%S.log")))
    h.setFormatter(LOG_FORMAT)
    log.addHandler(h)
    return h
