"""
fly_mission.py -- fly the planned zigzag (with red-zone detours) in GUIDED
mode from the laptop, then RTL. ArduCopter, MAVLink. TEST IN SITL FIRST.

    pip install pymavlink numpy matplotlib
    python fly_mission.py              (uses config.CONNECTION_STRING)
    python fly_mission.py --yes        (no GO prompt -- SITL only)

Sequence
    1. connect, wait for heartbeat + 3D GPS fix
    2. check the drone is within HOME_MAX_DISTANCE_M of config HOME
    3. plan with path_planner.py and refuse to fly if the plan check fails
    4. you type GO
    5. GUIDED -> arm -> take off to TAKEOFF_ALT_M
    6. every waypoint: send target (fixed heading), wait until within
       WP_ACCEPT_RADIUS_M and slower than WP_ACCEPT_SPEED_MS, hold
    7. END_ACTION (RTL by default)
    The whole track is logged to output/flight_log.csv.

Safety
    * Mode leaves GUIDED (RC switch, failsafe, fence) -> the script stops
      sending commands at once and exits. It never overrides the autopilot.
    * Closer than REDZONE_ABORT_DISTANCE_M to a red zone -> LOITER, exit.
    * Waypoint not reached in time -> LOITER, exit.
    * Ctrl+C -> LOITER, exit.
    * Sends a GCS heartbeat every second (GCS failsafe keeps working).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time

import numpy as np

import config as C
from path_planner import make_all, out_path


class Abort(Exception):
    pass


class Copter:
    """Thin pymavlink wrapper for ArduCopter in GUIDED mode."""

    def __init__(self, conn, baud):
        from pymavlink import mavutil
        self.L = mavutil.mavlink
        print(f"Connecting to {conn} ...")
        self.m = mavutil.mavlink_connection(conn, baud=baud, source_system=255)
        hb = self.m.wait_heartbeat(timeout=30)
        if hb is None:
            raise Abort("no heartbeat from the autopilot (check CONNECTION_STRING)")
        print(f"Heartbeat from system {self.m.target_system}")
        self.modes = self.m.mode_mapping() or {}
        if "GUIDED" not in self.modes:
            raise Abort("no GUIDED mode reported -- is this ArduCopter?")
        self.mode_num = hb.custom_mode
        self.armed = bool(hb.base_mode & self.L.MAV_MODE_FLAG_SAFETY_ARMED)
        self.pos = None             # lat, lon, rel_alt, vx_north, vy_east (m, m/s)
        self.fix = self.sats = 0
        self.must_be_guided = False
        self._hb_t = 0.0
        for msg_id, hz in ((33, 10), (24, 2)):           # GLOBAL_POSITION_INT, GPS_RAW_INT
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         self.L.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def mode_name(self):
        return next((k for k, v in self.modes.items() if v == self.mode_num), str(self.mode_num))

    def pump(self, timeout=0.1):
        now = time.time()
        if now - self._hb_t > 1.0:
            self.m.mav.heartbeat_send(self.L.MAV_TYPE_GCS, self.L.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self._hb_t = now
        end = now + timeout
        while True:
            msg = self.m.recv_match(blocking=True, timeout=max(0.0, end - time.time()))
            if msg is None:
                break
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system \
                    and msg.autopilot != self.L.MAV_AUTOPILOT_INVALID:
                self.mode_num = msg.custom_mode
                self.armed = bool(msg.base_mode & self.L.MAV_MODE_FLAG_SAFETY_ARMED)
            elif t == "GLOBAL_POSITION_INT":
                self.pos = (msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000.0,
                            msg.vx / 100.0, msg.vy / 100.0)
            elif t == "GPS_RAW_INT":
                self.fix, self.sats = msg.fix_type, msg.satellites_visible
            elif t == "STATUSTEXT":
                print(f"  [autopilot] {msg.text}")
            if time.time() >= end:
                break
        if self.must_be_guided and self.mode_num != self.modes["GUIDED"]:
            raise Abort(f"mode changed to {self.mode_name()} -- autopilot/pilot has control")

    def wait(self, cond, timeout, what):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout:
                raise Abort(f"timeout waiting for {what}")
            self.pump(0.1)

    def set_mode(self, name):
        self.m.mav.set_mode_send(self.m.target_system, self.L.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                 self.modes[name])
        self.wait(lambda: self.mode_num == self.modes[name], 5, f"mode {name}")

    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     command, 0, *p)

    def arm(self):
        self.cmd(self.L.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        self.wait(lambda: self.armed, 10, "arming (see pre-arm messages above)")

    def takeoff(self, alt):
        self.cmd(self.L.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, alt)

    def set_speed(self, v):
        self.cmd(self.L.MAV_CMD_DO_CHANGE_SPEED, 1, v, -1)

    def goto(self, lat, lon, alt, yaw_deg):
        mask = 0b0000_1001_1111_1000          # use position + yaw only
        self.m.mav.set_position_target_global_int_send(
            0, self.m.target_system, self.m.target_component,
            self.L.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, mask,
            int(round(lat * 1e7)), int(round(lon * 1e7)), alt,
            0, 0, 0, 0, 0, 0, math.radians(yaw_deg), 0)


def main():
    ap = argparse.ArgumentParser(description="Fly the zigzag with red-zone avoidance, then RTL")
    ap.add_argument("--conn", default=C.CONNECTION_STRING)
    ap.add_argument("--yes", action="store_true", help="skip the GO prompt (SITL only)")
    a = ap.parse_args()

    planner, plan, ok = make_all(C)
    if not ok:
        print("\nPlan check FAILED -- fix config.py first. Not flying.")
        sys.exit(1)
    geo = planner.geo
    print(f"Plan picture: {out_path('plan.png')}")

    cp = Copter(a.conn, C.BAUD_RATE)
    logf = open(out_path("flight_log.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "lat", "lon", "rel_alt", "groundspeed", "wp", "mode", "redzone_clearance"])
    t0 = time.time()
    min_clear = [math.inf]

    def tick(wp):
        """Read messages, log, and watch red-zone clearance."""
        cp.pump(0.1)
        if cp.pos is None:
            return
        lat, lon, alt, vn, ve = cp.pos
        xy = geo.to_xy(lat, lon)
        clr = planner.keep.clearance(xy)
        min_clear[0] = min(min_clear[0], clr)
        log.writerow([f"{time.time() - t0:.2f}", f"{lat:.8f}", f"{lon:.8f}", f"{alt:.2f}",
                      f"{math.hypot(vn, ve):.2f}", wp, cp.mode_name(),
                      "" if math.isinf(clr) else f"{clr:.2f}"])
        if cp.must_be_guided and clr < C.REDZONE_ABORT_DISTANCE_M:
            raise Abort(f"only {clr:.2f} m from a red zone (limit {C.REDZONE_ABORT_DISTANCE_M} m)")

    try:
        print("Waiting for position and 3D GPS fix ...")
        cp.wait(lambda: cp.pos is not None and cp.fix >= 3, 120, "3D GPS fix")
        here = geo.to_xy(cp.pos[0], cp.pos[1])
        d_home = float(np.linalg.norm(here))
        print(f"GPS fix {cp.fix}, {cp.sats} sats, {d_home:.1f} m from config HOME, "
              f"mode {cp.mode_name()}, {'ARMED' if cp.armed else 'disarmed'}")
        if d_home > C.HOME_MAX_DISTANCE_M:
            raise Abort(f"drone is {d_home:.0f} m from HOME in config.py "
                        f"(limit {C.HOME_MAX_DISTANCE_M} m). Wrong HOME or simulator location?")
        if cp.armed:
            raise Abort("drone is already armed -- start this script with the drone on the ground")

        if not a.yes and input("\nType GO to arm and fly this plan: ").strip() != "GO":
            print("Not flying.")
            return

        cp.set_mode("GUIDED")
        cp.arm()
        cp.must_be_guided = True
        cp.takeoff(C.TAKEOFF_ALT_M)
        print(f"Taking off to {C.TAKEOFF_ALT_M} m ...")
        t_up = time.time()
        while cp.pos[2] < C.TAKEOFF_ALT_M - 0.5:
            tick(0)
            if time.time() - t_up > 45:
                raise Abort("take-off did not reach altitude")

        speed = None
        for w in plan.waypoints:
            if w.speed != speed:
                cp.set_speed(w.speed)
                speed = w.speed
            here = geo.to_xy(cp.pos[0], cp.pos[1])
            dist = float(np.linalg.norm(np.array([w.x, w.y]) - here))
            limit = dist / w.speed * C.WP_TIMEOUT_FACTOR + 20
            hold = 0.0 if w.kind == "DETOUR" else C.WP_HOLD_S
            print(f"-> WP {w.n:2d} {w.kind:10s} {dist:5.1f} m at {w.speed} m/s")
            cp.goto(w.lat, w.lon, w.alt, plan.yaw_deg)
            t_wp = t_sent = time.time()
            t_ok = None
            while True:
                tick(w.n)
                if time.time() - t_sent > 1.0:          # keep the target fresh
                    cp.goto(w.lat, w.lon, w.alt, plan.yaw_deg)
                    t_sent = time.time()
                lat, lon, alt, vn, ve = cp.pos
                d = float(np.linalg.norm(geo.to_xy(lat, lon) - [w.x, w.y]))
                if d < C.WP_ACCEPT_RADIUS_M and math.hypot(vn, ve) < C.WP_ACCEPT_SPEED_MS \
                        and abs(alt - w.alt) < 0.5:
                    t_ok = t_ok or time.time()
                    if time.time() - t_ok >= hold:
                        break
                else:
                    t_ok = None
                if time.time() - t_wp > limit:
                    raise Abort(f"WP {w.n} not reached in {limit:.0f} s ({d:.1f} m away)")

        print(f"Path complete in {time.time() - t0:.0f} s. "
              f"Closest red-zone approach: {min_clear[0]:.2f} m. -> {C.END_ACTION}")
        cp.must_be_guided = False
        if C.END_ACTION.upper() == "RTL":
            cp.set_mode("RTL")
        elif C.END_ACTION.upper() == "LAND":
            cp.set_mode("LAND")
        t_end = time.time()
        while time.time() - t_end < 120:               # log until landed and disarmed
            tick(-1)
            if C.END_ACTION.upper() == "HOVER" or not cp.armed:
                break
        print("Landed and disarmed." if not cp.armed else "Stopped logging.")

    except KeyboardInterrupt:
        print("\nCtrl+C -> LOITER")
        cp.must_be_guided = False
        try:
            cp.set_mode("LOITER")
        except Abort as e:
            print(f"Could not set LOITER ({e}). TAKE MANUAL CONTROL.")
    except Abort as e:
        print(f"\nABORT: {e}")
        if cp.must_be_guided and cp.mode_num == cp.modes.get("GUIDED"):
            cp.must_be_guided = False
            try:
                cp.set_mode("LOITER")
                print("Switched to LOITER.")
            except Abort:
                print("Could not set LOITER. TAKE MANUAL CONTROL.")
        sys.exit(1)
    finally:
        logf.close()
        print(f"Track saved to {out_path('flight_log.csv')}")
        print(f"Compare with the plan:  python path_planner.py {out_path('flight_log.csv')}")


if __name__ == "__main__":
    main()
