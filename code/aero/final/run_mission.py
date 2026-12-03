#!/usr/bin/env python3
"""
run_mission.py  --  SAE AeroTHON 2026, Team VaanYukthi.   THE ONLY FILE YOU RUN.

Start it early: it loads everything ONCE (CUDA, ultralytics + YOLO warm-up, camera, gimbal pointed down, SkyScan plan
check, MAVLink link, spool check), runs the pre-flight checks, and then waits:

    Type GO to arm and fly, Q to quit:

GO -> quick re-check, arm, take off at once. After the mission it asks for GO again (everything stays loaded,
a fresh reference QR and red-zone map every run). Q (or Ctrl-C while waiting) quits.

     1. TAKEOFF       GUIDED, arm, take off to 5 m (gimbal straight down)
     2. REGISTER      straight ahead up to 2 m; QR seen -> hover, 8 sharp views = the reference QR
     3-4. GREEN       slide 1.5 m at 45 deg forward-left, find the green banner on the ground, stop 5 m before
                      it, centre on it, descend to 2 m, centre again, fly over it to 1 m past it (gimbal -45)
     5. CORRIDOR      straight 10 m at 2 m; green banner detection off from here
     6. SKYSCAN       climb to SEARCH_ALT_M (10 m), SkyScan zigzag from fence point 1 with live red-zone
                      detection, stop / bypass / re-plan around the red zone (gimbal straight down)
     7-8. QR CHECK    a QR seen on the way: stop, fly over it, compare with the reference.
                      wrong QR -> back to the point where it was seen, the zigzag continues
     9. QR DROP       right QR -> centre over it, straight down to 2 m, lower / settle / retract the payload,
                      climb back to 10 m
    10. CORNER 4      fly to fence corner 4 (around red zones), down to 5 m (gimbal -45)
    11. BLUE          the blue banner, same as the green one (no 45 deg offset): find, align, descend, pass
    12. RTL

DRY-RUN IS THE DEFAULT: a simulated vehicle is used and every MAVLink command is only PRINTED.

    python run_mission.py                                  # dry-run (no drone link)
    python run_mission.py --fly                            # REAL FLIGHT
    python run_mission.py --camera test.mp4 --loop-video   # dry-run on a recording
    python run_mission.py --plan-only                      # print the SkyScan zigzag plan, write plan.png, exit

In flight: Ctrl-C or q in the window = abort (spool neutral, zero velocity, then abort_action: LAND, or POSHOLD with
"poshold"); switching mode on the RC = the
script stops commanding at once.
Settings: config/mission_config.json (re-read before every run) and skyscan/config.py (read once at start).
"""
import argparse
import json
import os
import queue
import sys
import threading

FINAL = os.path.dirname(os.path.abspath(__file__))
for _sub in ("mission", "skyscan", "qr", "common"):
    _p = os.path.join(FINAL, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from settings import Settings, SettingsError  # noqa: E402
from util import setup_logging  # noqa: E402


class Keyboard:
    """One thread reads the terminal for the whole session, so the main thread can keep the drone link alive
    while it waits for GO."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            self.q.put(line.strip())
        self.q.put(None)                            # terminal closed

    def ask(self, prompt, keep_alive):
        """Print prompt, return the next line typed (None = terminal closed). Lines typed earlier are dropped."""
        while not self.q.empty():
            self.q.get_nowait()
        print(prompt, flush=True)
        while True:
            try:
                return self.q.get(timeout=0.05)
            except queue.Empty:
                keep_alive()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly", action="store_true", help="REALLY send MAVLink commands (default: dry-run)")
    ap.add_argument("--plan-only", action="store_true", help="print the SkyScan plan, write plan.png and exit")
    ap.add_argument("--camera", help="override mission.camera (RTSP URL, camera index or video file)")
    ap.add_argument("--loop-video", action="store_true", default=None, help="loop a video-file camera source")
    ap.add_argument("--display", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--record", help="write the overlay video to this file")
    args = ap.parse_args()

    def load_settings():
        st = Settings.load()
        for k in ("camera", "loop_video", "display", "record"):
            if getattr(args, k) is not None:
                setattr(st.mission, k, getattr(args, k))
        return st

    try:
        st = load_settings()
    except (SettingsError, ValueError, json.JSONDecodeError) as e:
        sys.exit(f"[!] {e}")
    log = setup_logging(st.mission.log_dir, "final_mission")
    from resources import Resources
    res = Resources(st, log)
    if args.plan_only:
        res.plan_check()
        return

    try:
        res.load(connect_drone=args.fly)
    except (Exception, KeyboardInterrupt) as e:
        log.error(f"LOADING FAILED: {e!r}")
        res.close()
        sys.exit(1)

    from core import FinalMission
    from runner import execute
    kb = Keyboard()

    def wait_go(m):
        """After the pre-flight checks: GO -> True (fly), Q / Ctrl-C / terminal closed -> False (quit)."""
        def keep_alive():
            res.keep_alive()
            m.drone.pump()
            m.preview()                             # live camera picture in the window while waiting ('q' = quit)
        what = "ARM AND FLY (--fly)" if args.fly else "start the DRY-RUN"
        try:
            while True:
                ans = kb.ask(f"\n>>> READY. Type GO to {what}, Q to quit:", keep_alive)
                if ans is None or ans.upper() == "Q":
                    return False
                if ans.upper() == "GO":
                    log.info("GO")
                    return True
                print(f"    '{ans}' - type GO or Q")
        except KeyboardInterrupt:
            return False

    try:
        while True:
            try:
                st = load_settings()                # mission_config.json changes apply to the next run
            except (SettingsError, ValueError, json.JSONDecodeError) as e:
                log.error(f"settings: {e}")
                ans = kb.ask(">>> Fix config/mission_config.json, then press Enter to check again (Q = quit):",
                             res.keep_alive)
                if ans is None or ans.upper() == "Q":
                    break
                continue
            m = FinalMission(st, log, dry_run=not args.fly, res=res)
            result = execute(m, wait_go)
            if result == "quit":
                break
            print(f"\n>>> RESULT: {result}", flush=True)
            if not m.go_given:                      # the pre-flight checks failed: nothing was flown
                ans = kb.ask(">>> Press Enter to run the checks again (Q = quit):", res.keep_alive)
                if ans is None or ans.upper() == "Q":
                    break
    except KeyboardInterrupt:
        pass
    finally:
        res.close()
        log.info("bye")


if __name__ == "__main__":
    main()
