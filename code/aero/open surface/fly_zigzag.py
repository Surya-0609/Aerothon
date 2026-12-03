"""
Fly the zigzag in GUIDED mode from the laptop over MAVLink (ArduCopter).
Team VaanYukthi -- AeroTHON 2026. TEST IN SITL FIRST.

    pip install pymavlink numpy matplotlib

SITL, field placed in front of wherever the simulated copter is:
    python fly_zigzag.py --conn udp:127.0.0.1:14550 --field-from-home

SITL or real, with the organiser geofence:
    python fly_zigzag.py --conn udp:127.0.0.1:14550 --fence fence.txt

Then check the flown track against the plan:
    python zigzag_planner.py --log flight_log.csv            (demo field)
    python zigzag_planner.py --fence fence.txt --log flight_log.csv

What it does
    1. waits for the autopilot heartbeat and a 3D GPS fix
    2. builds the zigzag from the current position (= corridor exit)
    3. shows the plan and waits for you to type GO
    4. GUIDED -> arm -> take off to search altitude
    5. sets the sweep speed and the fixed heading
    6. flies each waypoint: sends the target, waits until the copter is
       within 0.5 m AND nearly stopped, holds 1 s, next waypoint
    7. RTL (or --end land / hover)
    Every position is logged to flight_log.csv.

Safety behaviour
    * If the flight mode changes away from GUIDED (pilot switch, RC/GCS/
      battery failsafe, fence breach) the script stops sending commands
      immediately and exits. It never fights the autopilot or the pilot.
    * Ctrl+C switches to LOITER and exits.
    * A waypoint that is not reached in time -> LOITER and exit.
    * The script sends a GCS heartbeat every second, so the autopilot's GCS
      failsafe still works if the laptop or the link dies.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

from zigzag_planner import HERE, LocalFrame, Settings, ZigzagPlan, read_fence

ACCEPT_RADIUS = 0.5     # m, horizontal
ACCEPT_SPEED = 0.3      # m/s, "nearly stopped"
HOLD_AT_WP = 1.0        # s, settle at each waypoint (camera frames are steady)
ALT_TOL = 0.5           # m


class Abort(Exception):
    pass


class Copter:
    def __init__(self, conn, baud):
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.mav_ = mavutil.mavlink
        print(f"Connecting to {conn} ...")
        self.m = mavutil.mavlink_connection(conn, baud=baud, source_system=255)
        hb = self.m.wait_heartbeat(timeout=30)
        if hb is None:
            raise Abort("no heartbeat from the autopilot")
        print(f"Heartbeat from system {self.m.target_system}, component {self.m.target_component}")
        self.modes = self.m.mode_mapping() or {}
        if "GUIDED" not in self.modes:
            raise Abort("autopilot does not report a GUIDED mode (is this ArduCopter?)")
        self.mode_num = hb.custom_mode
        self.armed = bool(hb.base_mode & self.mav_.MAV_MODE_FLAG_SAFETY_ARMED)
        self.pos = None          # (lat, lon, rel_alt_m, vx, vy, vz) in m and m/s
        self.fix, self.sats = 0, 0
        self.guided_only = False # set True once we have taken control
        self._last_hb = 0.0
        self._interval(33, 10)   # GLOBAL_POSITION_INT 10 Hz
        self._interval(24, 2)    # GPS_RAW_INT 2 Hz

    # ------------------------------------------------------------- plumbing
    def _interval(self, msg_id, hz):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     self.mav_.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                     msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def mode_name(self):
        for k, v in self.modes.items():
            if v == self.mode_num:
                return k
        return str(self.mode_num)

    def pump(self, timeout=0.1):
        """Send our heartbeat, read messages, enforce the 'stay in GUIDED' rule."""
        now = time.time()
        if now - self._last_hb > 1.0:
            self.m.mav.heartbeat_send(self.mav_.MAV_TYPE_GCS, self.mav_.MAV_AUTOPILOT_INVALID,
                                      0, 0, 0)
            self._last_hb = now
        end = now + timeout
        while True:
            msg = self.m.recv_match(blocking=True, timeout=max(0.0, end - time.time()))
            if msg is None:
                break
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system \
                    and msg.autopilot != self.mav_.MAV_AUTOPILOT_INVALID:
                self.mode_num = msg.custom_mode
                self.armed = bool(msg.base_mode & self.mav_.MAV_MODE_FLAG_SAFETY_ARMED)
            elif t == "GLOBAL_POSITION_INT":
                self.pos = (msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000.0,
                            msg.vx / 100.0, msg.vy / 100.0, msg.vz / 100.0)
            elif t == "GPS_RAW_INT":
                self.fix, self.sats = msg.fix_type, msg.satellites_visible
            elif t == "STATUSTEXT":
                print(f"  [autopilot] {msg.text}")
            if time.time() >= end:
                break
        if self.guided_only and self.mode_num != self.modes["GUIDED"]:
            raise Abort(f"mode changed to {self.mode_name()} -> stopping, autopilot/pilot in control")

    def wait(self, cond, timeout, what):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout:
                raise Abort(f"timeout waiting for {what}")
            self.pump(0.1)

    # ------------------------------------------------------------- commands
    def set_mode(self, name):
        self.m.mav.set_mode_send(self.m.target_system,
                                 self.mav_.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, self.modes[name])
        self.wait(lambda: self.mode_num == self.modes[name], 5, f"mode {name}")

    def arm(self):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     self.mav_.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                     1, 0, 0, 0, 0, 0, 0)
        self.wait(lambda: self.armed, 10, "arming (check pre-arm messages above)")

    def takeoff(self, alt):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     self.mav_.MAV_CMD_NAV_TAKEOFF, 0,
                                     0, 0, 0, 0, 0, 0, alt)

    def set_speed(self, v):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     self.mav_.MAV_CMD_DO_CHANGE_SPEED, 0,
                                     1, v, -1, 0, 0, 0, 0)

    def goto(self, lat, lon, alt, yaw_deg):
        """Position + fixed yaw target (velocity, acceleration, yaw-rate ignored)."""
        mask = 0b0000_1001_1111_1000
        self.m.mav.set_position_target_global_int_send(
            0, self.m.target_system, self.m.target_component,
            self.mav_.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, mask,
            int(round(lat * 1e7)), int(round(lon * 1e7)), alt,
            0, 0, 0, 0, 0, 0, math.radians(yaw_deg), 0)


def field_from_home(lat, lon, heading_deg=90.0, size=(40.0, 30.0), gap=5.0):
    """Demo field like the competition diagram, placed relative to the copter:
    the copter is the corridor exit, the field starts `gap` m ahead (along
    heading_deg) and is centred on it sideways."""
    g = LocalFrame(lat, lon)
    h = math.radians(heading_deg)
    f = np.array([math.sin(h), math.cos(h)])          # forward (E, N)
    r = np.array([math.cos(h), -math.sin(h)])         # right
    L, W = size
    pts = [gap * f + a * f + b * r for a, b in ((0, -W / 2), (L, -W / 2), (L, W / 2), (0, W / 2))]
    return [g.to_latlon(*p) for p in pts]


def main():
    ap = argparse.ArgumentParser(description="Fly the zigzag in GUIDED mode (SITL first!)")
    ap.add_argument("--conn", default="udp:127.0.0.1:14550",
                    help="MAVLink connection, e.g. udp:127.0.0.1:14550, tcp:127.0.0.1:5762, COM5")
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--fence", help="fence file (lat,lon per line)")
    ap.add_argument("--field-from-home", action="store_true",
                    help="SITL test: put a 40x30 m field just ahead of the copter")
    ap.add_argument("--field-heading", type=float, default=90.0,
                    help="with --field-from-home: direction the field extends, deg (90 = East)")
    ap.add_argument("--alt", type=float, default=Settings.alt)
    ap.add_argument("--speed", type=float, default=Settings.speed)
    ap.add_argument("--buffer", type=float, default=Settings.fence_buffer)
    ap.add_argument("--qr", type=float, default=Settings.qr_size)
    ap.add_argument("--end", choices=["rtl", "land", "hover"], default="rtl")
    ap.add_argument("--yes", action="store_true", help="skip the GO prompt (SITL only!)")
    a = ap.parse_args()
    if not (a.fence or a.field_from_home):
        ap.error("give --fence FILE or --field-from-home")

    cp = Copter(a.conn, a.baud)
    log_path = os.path.join(HERE, "flight_log.csv")
    logf = open(log_path, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "lat", "lon", "rel_alt", "groundspeed", "wp", "mode"])
    t0 = time.time()

    def logpos(wp):
        if cp.pos:
            lat, lon, alt, vx, vy, _ = cp.pos
            log.writerow([f"{time.time() - t0:.2f}", f"{lat:.8f}", f"{lon:.8f}", f"{alt:.2f}",
                          f"{math.hypot(vx, vy):.2f}", wp, cp.mode_name()])

    try:
        print("Waiting for position and 3D GPS fix ...")
        cp.wait(lambda: cp.pos is not None and cp.fix >= 3, 120, "GPS 3D fix")
        lat0, lon0 = cp.pos[0], cp.pos[1]
        print(f"GPS fix {cp.fix}, {cp.sats} satellites, at {lat0:.7f}, {lon0:.7f}, "
              f"mode {cp.mode_name()}, {'ARMED' if cp.armed else 'disarmed'}")

        fence = read_fence(a.fence) if a.fence else field_from_home(lat0, lon0, a.field_heading)
        s = Settings(alt=a.alt, speed=a.speed, fence_buffer=a.buffer, qr_size=a.qr)
        plan = ZigzagPlan(fence, (lat0, lon0), s)
        print("\n" + plan.summary())
        d_first = plan.length(True) - plan.length()
        print(f"First waypoint is {d_first:.1f} m from the copter.")
        if d_first > 60:
            raise Abort("first waypoint is more than 60 m away -- wrong fence or wrong location?")
        with open(os.path.join(HERE, "flown_fence.txt"), "w") as f:
            f.write("# fence used for this flight\n")
            f.writelines(f"{la:.8f},{lo:.8f}\n" for la, lo in fence)
        plan.plot(os.path.join(HERE, "zigzag_plot.png"))
        plan.save_mission_planner(os.path.join(HERE, "zigzag_mission.waypoints"), (lat0, lon0))
        print("Saved zigzag_mission.waypoints -- in Mission Planner: PLAN > Load File to SEE "
              "the path (do not Write it, this script flies in GUIDED)")

        if not a.yes:
            if input("\nType GO to arm and fly this plan: ").strip() != "GO":
                print("Not flying.")
                return

        # ---- take off
        if not cp.armed:
            cp.set_mode("GUIDED")
            cp.arm()
            cp.guided_only = True
            cp.takeoff(s.alt)
            print(f"Taking off to {s.alt} m ...")
        else:
            cp.set_mode("GUIDED")
            cp.guided_only = True
            cp.goto(cp.pos[0], cp.pos[1], s.alt, plan.yaw_deg)
            print(f"Already armed: climbing/descending to {s.alt} m ...")
        t_up = time.time()
        while cp.pos[2] < s.alt - ALT_TOL:
            cp.pump(0.1)
            logpos(0)
            if time.time() - t_up > 40:
                raise Abort("take-off did not reach search altitude")

        cp.set_speed(s.speed)
        # ---- sweep
        for w in plan.waypoints:
            print(f"-> WP {w['n']} ({w['kind']}, lane {w['lane']})")
            here = plan.geo.to_xy(cp.pos[0], cp.pos[1])
            dist0 = float(np.linalg.norm(np.array([w["x"], w["y"]]) - here))
            limit = dist0 / s.speed * 2.5 + 20
            cp.goto(w["lat"], w["lon"], w["alt"], plan.yaw_deg)
            t_wp, t_sent, t_ok = time.time(), time.time(), None
            while True:
                cp.pump(0.1)
                logpos(w["n"])
                if time.time() - t_sent > 1.0:          # keep the target fresh
                    cp.goto(w["lat"], w["lon"], w["alt"], plan.yaw_deg)
                    t_sent = time.time()
                lat, lon, alt, vx, vy, _ = cp.pos
                d = float(np.linalg.norm(plan.geo.to_xy(lat, lon) - [w["x"], w["y"]]))
                ok = d < ACCEPT_RADIUS and math.hypot(vx, vy) < ACCEPT_SPEED \
                    and abs(alt - w["alt"]) < ALT_TOL
                if ok:
                    t_ok = t_ok or time.time()
                    if time.time() - t_ok >= HOLD_AT_WP:
                        break
                else:
                    t_ok = None
                if time.time() - t_wp > limit:
                    raise Abort(f"WP {w['n']} not reached in {limit:.0f} s (still {d:.1f} m away)")
            print(f"   reached, {time.time() - t0:.1f} s since start")

        print("Zigzag complete.")
        cp.guided_only = False
        if a.end == "rtl":
            cp.set_mode("RTL")
        elif a.end == "land":
            cp.set_mode("LAND")
        for _ in range(30):            # log a few more seconds
            cp.pump(0.1)
            logpos(-1)

    except KeyboardInterrupt:
        print("\nCtrl+C -> LOITER")
        cp.guided_only = False
        try:
            cp.set_mode("LOITER")
        except Abort as e:
            print(f"Could not set LOITER: {e}. TAKE MANUAL CONTROL.")
    except Abort as e:
        print(f"\nABORT: {e}")
        if cp.guided_only and cp.mode_num == cp.modes.get("GUIDED"):
            cp.guided_only = False
            try:
                cp.set_mode("LOITER")
                print("Switched to LOITER.")
            except Abort:
                print("Could not set LOITER. TAKE MANUAL CONTROL.")
        sys.exit(1)
    finally:
        logf.close()
        print(f"Track saved to {log_path}")


if __name__ == "__main__":
    main()
