#!/usr/bin/env python3
"""
check_flight.py  --  SAE AeroTHON 2026, Team VaanYukthi
STANDALONE flight check: does the camera feed stay alive while the drone flies a plain route?

    takeoff to 5 m  ->  hover 20 s  ->  forward 5 m at 1 m/s  ->  hover 5 s  ->  land

This file imports nothing from the project. It needs only:  pip install pymavlink av opencv-python numpy

    python check_flight.py --fly                # LIVE: you type GO, then it arms and flies
    python check_flight.py                      # VIDEO ONLY, no MAVLink at all: camera + window + recording
                                                #   + stall log for --video-seconds (bench test of the feed)
    python check_flight.py --fly --no-camera
    python check_flight.py --fly --alt 3 --hover1 10 --dist 3 --speed 0.5

Video: RTSP opened like gimbal_control.py (FFmpeg defaults: UDP first, TCP only as a fallback), decoded in its OWN PROCESS (this same file, "--worker"), so nothing in the
flight code can starve it. The worker writes decoded frames into shared memory; the main program copies the
newest one out. The camera is only READ here: a stalled feed is logged and NEVER aborts the flight.

Threads / processes:
    camera reader process   decodes the RTSP stream (+ a monitor thread here that restarts it if it dies)
    RawRecorder thread      every new camera frame -> logs/check_flight_<time>_raw.mp4
    FlightLog thread        every 0.2 s: telemetry + camera age/fps -> logs/<name>.csv, and the stall log
    Display thread          live camera window from the first frame to the end: frame age, fps, a running
                            clock and a red STALE banner when the picture freezes (--no-display to turn off)
    main thread             the ONLY owner of the MAVLink link (pymavlink is not thread-safe): 10 Hz
                            setpoints, GCS heartbeat, telemetry; every wait in it keeps pumping the link

Things that failed in earlier runs, and what is done about each:
    no LOCAL_POSITION_NED yet     stream request re-sent every second, up to 60 s
    arming not answered / late    arm command re-sent every 2 s; the whole arm retried 3 times
    mode change not confirmed     10 s per try, retried 4 times (GUIDED and LAND)
    takeoff command lost          NAV_TAKEOFF re-sent every 3 s until the drone climbs; 60 s allowed
    camera stalls                 never abort; logged and counted
    stale telemetry in flight     hold (zero velocity); land after 10 s of it
    pilot switches mode / RC failsafe   stop, send NOTHING more (the pilot has control)
    Ctrl-C / any error            zero velocity, then LAND (retried), only while we own the vehicle (GUIDED + armed)
"""
import argparse
import csv
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing import shared_memory

import cv2
import numpy as np
from pymavlink import mavutil

try:
    import av
except ImportError:                                   # only the camera needs it
    av = None

HERE = os.path.dirname(os.path.abspath(__file__))

# =====================================================================
# SETTINGS
# =====================================================================
DEFAULT_CONN = "udpout:192.168.144.12:19856"          # HM30 ground unit; udpout = we are the client (Mission Planner owns 14550)
DEFAULT_CAMERA = "rtsp://192.168.144.25:8554/main.264"   # SIYI A8 mini

HEARTBEAT_WAIT_S = 20.0       # wait this long for the first autopilot HEARTBEAT
GCS_HEARTBEAT_HZ = 1.0
STREAM_HZ = {"GLOBAL_POSITION_INT": 5.0, "GPS_RAW_INT": 2.0, "LOCAL_POSITION_NED": 10.0, "SYS_STATUS": 2.0}
HB_TIMEOUT_S = 2.5            # s without any autopilot message = stale
POS_TIMEOUT_S = 1.0           # s without position telemetry = stale
GPS_MIN_FIX, GPS_MIN_SATS, GPS_TIMEOUT_S = 3, 10, 60.0

LOCAL_WAIT_S = 60.0           # wait for LOCAL_POSITION_NED (EKF origin), re-requesting every second
MODE_TRIES = 4                # set_mode attempts (GUIDED, LAND)
MODE_TIMEOUT_S = 10.0         # per attempt
ARM_TRIES = 3                 # whole-arm attempts
ARM_TIMEOUT_S = 20.0          # per attempt (the command is re-sent every 2 s inside it)
TAKEOFF_WAIT_S = 60.0         # total time allowed to reach the altitude
TAKEOFF_RESEND_S = 3.0        # re-send NAV_TAKEOFF this often while the drone has not left the ground
TAKEOFF_REACHED_FRAC = 0.95
LINK_LOST_LAND_S = 10.0       # telemetry stale this long during the flight -> land
LAND_TRIES = 4
LAND_TIMEOUT_S = 90.0
CAMERA_FIRST_FRAME_S = 30.0   # preflight wait for the first camera frame (then the flight goes on regardless)
STALL_S = 0.5                 # a camera frame older than this counts as a stall in the log

TEXT_CHUNK = 50               # STATUSTEXT holds 50 characters
TEXT_MAX_CHUNKS = 6           # longer lines are cut
TEXT_BACKLOG = 60             # chunks waiting to be sent; more are dropped (never blocks the caller)
TEXT_PERIOD_S = 0.25          # at most 4 chunks per second on the radio link

# body-frame velocity + yaw-rate setpoint: ignore position, acceleration and yaw angle; USE vx, vy, vz, yaw_rate
VEL_YAWRATE_MASK = 0b0000010111000111

CSV_COLUMNS = ["t_wall", "t_flight", "phase", "mode", "armed", "alt_m", "lx_m", "ly_m", "heading",
               "batt_v", "link_ok", "cam_age_s", "cam_fps", "cam_frames"]


class Abort(Exception):
    """Something is wrong and the flight must end (LAND if we own the vehicle)."""


class PilotTookOver(Exception):
    """Mode changed away from what the script expects, or radio failsafe -> stop all commands."""


# =====================================================================
# CAMERA: RTSP over UDP, decoded in its own process
# =====================================================================
def quiet_decoder():
    """Hide the H.265 decoder's "Could not find ref with POC n" lines (normal after a (re)connect)."""
    av.logging.set_level(None)
    av.logging.set_libav_level(av.logging.PANIC)


if av is not None:
    quiet_decoder()

# The RTSP stream is opened EXACTLY like gimbal_control.py, which shows no glitch and no growing latency on this
# camera and HM30 link: no options at all = FFmpeg's defaults (tries UDP first, falls back to TCP only if UDP is
# blocked; waits a moment for late packets and puts them back in order; probes the stream before decoding) and the
# decoder's default threading. The earlier low-latency options (forced transport, no reorder wait, tiny probe,
# forced slice threading) traded clean frames for a few milliseconds - the QR needs clean frames.
# (open, read) timeouts as gimbal_control.py: a frozen stream raises after 3 s and is reopened.
AV_TIMEOUT = (30.0, 3.0)
RECONNECT_WAIT_S = 0.2

# shared memory layout (reader process -> main program)
#   header (1024 B): int64[64] at 0, float64[16] at 512, error text (256 B) at 640; then N_SLOTS BGR frame slots
MAX_W, MAX_H = 3840, 2160
N_SLOTS = 3
HDR_BYTES = 1024
SLOT_BYTES = MAX_W * MAX_H * 3
ERR_OFF, ERR_LEN = 640, 256
I_LATEST, I_COUNT, I_STOP = 0, 1, 2     # newest slot (-1 = none), frames published, stop request
I_VER, I_NUM, I_H, I_W = 8, 12, 16, 20  # per slot: seqlock version (odd = being written), frame number, height, width
F_FPS, F_HB, F_TS = 0, 1, 2             # stream fps, parent heartbeat (time.time()), per-slot arrival time
WORKER_HB_TIMEOUT_S = 10.0              # no parent heartbeat this long -> the reader process exits


class _Shared:
    """numpy views onto the shared block (same code on both sides)."""

    def __init__(self, shm):
        self.shm = shm
        self.i = np.ndarray((64,), np.int64, shm.buf, 0)
        self.f = np.ndarray((16,), np.float64, shm.buf, 512)

    def slot(self, k, h, w):
        return np.ndarray((h, w, 3), np.uint8, self.shm.buf, HDR_BYTES + k * SLOT_BYTES)

    def set_error(self, text):
        raw = text.encode("utf-8", "replace")[:ERR_LEN - 1]
        self.shm.buf[ERR_OFF:ERR_OFF + ERR_LEN] = raw.ljust(ERR_LEN, b"\0")

    def get_error(self):
        raw = bytes(self.shm.buf[ERR_OFF:ERR_OFF + ERR_LEN]).split(b"\0", 1)[0]
        return raw.decode("utf-8", "replace") or None

    def close(self):
        self.i = self.f = None                      # exported pointers must go before shm.close()
        try:
            self.shm.close()
        except BufferError:
            pass


class CameraStream:
    """Newest-frame holder for an RTSP stream. read() never blocks: (frame, ts) of the newest frame, or (None, 0.0)."""

    def __init__(self, url):
        if av is None:
            raise RuntimeError("the camera needs PyAV:  pip install av")
        if not url.startswith("rtsp"):
            raise RuntimeError("--camera must be an rtsp:// URL")
        self.url = url
        self.lock, self.frame, self.ts = threading.Lock(), None, 0.0
        self._fps, self._error, self._frame_count, self._seen = 0.0, None, 0, 0
        self._stop = threading.Event()
        self._sh = self._shm = self._proc = None
        self._proc_error = None
        if not self._start_process():                   # fallback: decode in this process
            self._thread = threading.Thread(target=self._loop_av, daemon=True)
            self._thread.start()

    # ---- stats (header in process mode)
    @property
    def fps(self):
        sh = self._sh
        return self._fps if sh is None else float(sh.f[F_FPS])

    @property
    def frame_count(self):
        sh = self._sh
        return self._frame_count if sh is None else int(sh.i[I_COUNT])

    @property
    def error(self):
        sh = self._sh
        return self._error if sh is None else (sh.get_error() or self._proc_error)

    # ---- fallback reader thread (only if the reader process cannot be started)
    def _loop_av(self):
        count, start = 0, time.perf_counter()
        while not self._stop.is_set():
            container = None
            try:
                quiet_decoder()
                container = av.open(self.url, timeout=AV_TIMEOUT)
                stream = container.streams.video[0]
                for decoded in container.decode(stream):
                    if self._stop.is_set():
                        break
                    img = decoded.to_ndarray(format="bgr24")
                    with self.lock:
                        self.frame, self.ts = img, time.time()
                        self._frame_count += 1
                    self._error = None
                    count += 1
                    if time.perf_counter() - start >= 1.0:
                        self._fps, count, start = count / (time.perf_counter() - start), 0, time.perf_counter()
            except Exception as exc:
                self._error = str(exc)
                print(f"[STREAM] {exc} - reconnecting", flush=True)
            finally:
                if container is not None:
                    container.close()
            if not self._stop.is_set():
                time.sleep(RECONNECT_WAIT_S)

    # ---- reader process
    def _start_process(self):
        try:
            self._shm = shared_memory.SharedMemory(create=True, size=HDR_BYTES + N_SLOTS * SLOT_BYTES)
            sh = _Shared(self._shm)
            sh.i[:] = 0
            sh.i[I_LATEST] = -1
            sh.f[:] = 0.0
            sh.f[F_HB] = time.time()
            sh.set_error("")
            self._sh = sh
            self._spawn()
        except Exception as exc:
            print(f"[STREAM] reader process not available ({exc!r}) - reading in this process", flush=True)
            self._teardown_shared()
            return False
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()
        return True

    def _spawn(self):
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0   # Ctrl-C stops the script, not the reader
        self._proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", self._shm.name, self.url],
                                      creationflags=flags)

    def _monitor(self):
        """Heartbeat for the reader, and restart it if it dies."""
        while not self._stop.wait(0.25):
            self._sh.f[F_HB] = time.time()
            if self._proc.poll() is None:
                continue
            self._proc_error = f"camera reader process exited (code {self._proc.returncode})"
            print(f"[STREAM] {self._proc_error} - restarting", flush=True)
            if self._stop.wait(0.5):
                return
            try:
                self._spawn()
                self._proc_error = None
            except Exception as exc:
                self._proc_error = f"camera reader process cannot restart: {exc!r}"

    def _teardown_shared(self):
        if self._sh is not None:
            self._sh.close()
            self._sh = None
        elif self._shm is not None:
            try:
                self._shm.close()
            except BufferError:
                pass
        if self._shm is not None:
            try:
                self._shm.unlink()                  # no-op on Windows (the block goes with the last handle)
            except OSError:
                pass
            self._shm = None

    # ---- API
    def read(self):
        sh = self._sh
        with self.lock:
            if sh is None:
                return self.frame, self.ts
            n = int(sh.i[I_COUNT])
            if n == 0 or n == self._seen:           # nothing new: every consumer gets the cached copy
                return self.frame, self.ts
            for _ in range(10):                     # seqlock: retry if the reader overwrote the slot while copying
                k = int(sh.i[I_LATEST])
                v1 = int(sh.i[I_VER + k])
                if v1 & 1:
                    time.sleep(0.001)
                    continue
                h, w = int(sh.i[I_H + k]), int(sh.i[I_W + k])
                img = np.array(sh.slot(k, h, w), copy=True)
                ts, num = float(sh.f[F_TS + k]), int(sh.i[I_NUM + k])
                if int(sh.i[I_VER + k]) == v1:
                    self.frame, self.ts, self._seen = img, ts, num
                    break
            return self.frame, self.ts

    def age(self):
        """Seconds since the newest frame arrived (inf before the first frame)."""
        sh = self._sh
        if sh is not None:
            if int(sh.i[I_COUNT]) == 0:
                return float("inf")
            return time.time() - float(sh.f[F_TS + int(sh.i[I_LATEST])])
        with self.lock:
            return float("inf") if self.frame is None else time.time() - self.ts

    def wait_first_frame(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.read()[0] is not None:
                return True
            time.sleep(0.02)
        return False

    def release(self):
        self._stop.set()
        if self._shm is not None:
            if self._sh is not None:
                self._sh.i[I_STOP] = 1
            self._thread.join(timeout=1.0)
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._teardown_shared()
        else:
            self._thread.join(timeout=1.0)


def worker_main(shm_name, url):
    """The reader process:  python check_flight.py --worker <shared memory name> <url>"""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # only the parent decides when this process ends
    sh = _Shared(shared_memory.SharedMemory(name=shm_name))

    def watchdog():
        while True:
            time.sleep(0.5)
            if sh.i[I_STOP] or time.time() - sh.f[F_HB] > WORKER_HB_TIMEOUT_S:
                os._exit(0)                         # asked to stop, or the parent is gone

    threading.Thread(target=watchdog, daemon=True).start()
    n, count, start, had_error = int(sh.i[I_COUNT]), 0, time.perf_counter(), False
    while True:
        container = None
        try:
            quiet_decoder()
            container = av.open(url, timeout=AV_TIMEOUT)
            stream = container.streams.video[0]
            count, start = 0, time.perf_counter()
            for decoded in container.decode(stream):
                img = decoded.to_ndarray(format="bgr24")
                h, w = img.shape[:2]
                if h > MAX_H or w > MAX_W:
                    raise RuntimeError(f"frame {w}x{h} is larger than the shared slots ({MAX_W}x{MAX_H})")
                n += 1
                k = (int(sh.i[I_LATEST]) + 1) % N_SLOTS
                sh.i[I_VER + k] += 1                    # odd: slot is being written
                np.copyto(sh.slot(k, h, w), img)
                sh.i[I_H + k], sh.i[I_W + k], sh.i[I_NUM + k] = h, w, n
                sh.f[F_TS + k] = time.time()
                sh.i[I_VER + k] += 1                    # even: slot is complete
                sh.i[I_LATEST] = k
                sh.i[I_COUNT] = n
                if had_error:
                    sh.set_error("")
                    had_error = False
                count += 1
                if time.perf_counter() - start >= 1.0:
                    sh.f[F_FPS] = count / (time.perf_counter() - start)
                    count, start = 0, time.perf_counter()
        except Exception as exc:
            sh.set_error(str(exc))
            had_error = True
            print(f"[STREAM] {exc} - reconnecting", flush=True)
        finally:
            if container is not None:
                container.close()
        time.sleep(RECONNECT_WAIT_S)


# =====================================================================
# MAVLINK LINK  (ArduCopter over the HM30, pymavlink)
# =====================================================================
class Link:
    """Everything the flight needs from the Pixhawk. Used from the main thread ONLY."""

    def __init__(self, conn):
        print(f"Connecting to {conn} ...")
        self.m = mavutil.mavlink_connection(conn, source_system=254)    # MP is 255: use another GCS id
        t0 = time.time()
        while True:
            if time.time() - t0 > HEARTBEAT_WAIT_S:
                raise RuntimeError("no heartbeat from the autopilot (check IP/port, HM30, and that the drone is powered)")
            # udpout: the HM30 only learns our address once we send something -> heartbeat first
            self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            try:
                hb = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
            except TypeError:                                           # a pymavlink internal hiccup seen once while connecting
                continue
            if hb is None:
                continue
            # only the flight controller itself: component 1, a vehicle type, a real autopilot (other devices on
            # the HM30 link send heartbeats too - one was once taken for the drone and got all the commands)
            if (hb.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1 and self.m.probably_vehicle_heartbeat(hb)
                    and hb.type != mavutil.mavlink.MAV_TYPE_CAMERA):
                # setting target_system also re-locks pymavlink's mode / armed tracking onto THIS system
                self.m.target_system, self.m.target_component = hb.get_srcSystem(), hb.get_srcComponent()
                break
            print(f"[*] ignoring heartbeat from system {hb.get_srcSystem()}, component {hb.get_srcComponent()} "
                  f"(type {hb.type}) - not the flight controller")
        print(f"Heartbeat from system {self.m.target_system}, component {self.m.target_component}, "
              f"mode {self.m.flightmode}")
        self.vehicle_component = self.m.target_component
        self.modes = self.m.mode_mapping()
        self.expected_mode = None
        self.rc_failsafe = False
        self.lx = self.ly = 0.0                     # local position North / East, m
        self.have_local = False
        self.rel_alt = 0.0                          # m above home
        self.heading = None                         # deg 0..360
        self.fix_type, self.sats = 0, 0
        self.batt_v = None
        self.last_ack = {}                          # command id -> last COMMAND_ACK result
        self.text_out = queue.SimpleQueue()         # STATUSTEXT chunks for Mission Planner, see send_text()
        self._text_t = 0.0
        self._last_hb_sent = 0.0
        self.last_rx = time.time()                  # last message of any type from the autopilot itself
        self.last_pos_rx = 0.0

    # ---- text for Mission Planner
    def send_text(self, severity, text):
        """Queue a line for Mission Planner's Messages tab (MAVLink STATUSTEXT, 50 characters per chunk). Safe from ANY
        thread: nothing is sent here, pump() - in the thread that owns the link - sends it (max 4 chunks a second)."""
        text = " ".join(str(text).split())
        step = TEXT_CHUNK - 2
        parts = [text[i:i + step] for i in range(0, len(text), step)] or [""]
        for i, part in enumerate(parts[:TEXT_MAX_CHUNKS]):
            if self.text_out.qsize() >= TEXT_BACKLOG:
                return
            self.text_out.put((severity, part if i == 0 else ".." + part))

    def _flush_text(self):
        if self.text_out.empty() or time.time() - self._text_t < TEXT_PERIOD_S:
            return
        try:
            severity, text = self.text_out.get_nowait()
        except queue.Empty:
            return
        self._text_t = time.time()
        try:
            self.m.mav.statustext_send(severity, text.encode("ascii", "replace")[:TEXT_CHUNK])
        except OSError:
            pass                                    # a lost status line must never disturb the flight

    # ---- messages
    def pump(self):
        """Read all pending messages, update the state, send the GCS heartbeat."""
        now = time.time()
        if now - self._last_hb_sent >= 1.0 / GCS_HEARTBEAT_HZ:
            self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self._last_hb_sent = now
        self._flush_text()
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            from_fc = (msg.get_srcSystem() == self.m.target_system
                       and msg.get_srcComponent() == self.vehicle_component)
            if from_fc:
                self.last_rx = time.time()          # any autopilot message proves the link is alive
            t = msg.get_type()
            if t == "SYS_STATUS" and from_fc:
                self.batt_v = None if msg.voltage_battery == 65535 else msg.voltage_battery / 1000.0
            elif t == "GLOBAL_POSITION_INT" and from_fc:      # position only from the flight controller
                self.rel_alt = msg.relative_alt / 1000.0
                self.heading = None if msg.hdg == 65535 else msg.hdg / 100.0
                self.last_pos_rx = time.time()
            elif t == "LOCAL_POSITION_NED" and from_fc:
                self.lx, self.ly = msg.x, msg.y
                self.have_local = True
                self.last_pos_rx = time.time()
            elif t == "GPS_RAW_INT" and from_fc:
                self.fix_type, self.sats = msg.fix_type, msg.satellites_visible
            elif t == "STATUSTEXT":
                print(f"[FC] {msg.text}")
                if "Radio Failsafe Cleared" in msg.text:
                    self.rc_failsafe = False
                elif "Radio Failsafe" in msg.text:
                    self.rc_failsafe = True
            elif t == "COMMAND_ACK":
                self.last_ack[msg.command] = msg.result
                if msg.result != 0:
                    print(f"[!] Command {msg.command} rejected, result={msg.result}")

    def check_pilot(self):
        """Pump; abort everything if the pilot changed the mode or the radio failsafe is active."""
        self.pump()
        if self.rc_failsafe:
            raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
        if self.expected_mode and self.m.flightmode != self.expected_mode:
            raise PilotTookOver(f"Mode is {self.m.flightmode}, expected {self.expected_mode}")

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check_pilot()
            time.sleep(0.05)

    def request_streams(self):
        ids = {"GLOBAL_POSITION_INT": mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
               "GPS_RAW_INT": mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT,
               "LOCAL_POSITION_NED": mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
               "SYS_STATUS": mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS}
        for name, hz in STREAM_HZ.items():
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         ids[name], int(1e6 / hz), 0, 0, 0, 0, 0)

    # ---- state
    @property
    def flightmode(self):
        return self.m.flightmode

    def armed(self):
        return bool(self.m.motors_armed())

    def telemetry_ok(self):
        hb, pos = time.time() - self.last_rx, time.time() - self.last_pos_rx
        if hb > HB_TIMEOUT_S:
            return False, f"no message from the autopilot for {hb:.1f} s"
        if pos > POS_TIMEOUT_S:
            return False, f"no position telemetry for {pos:.1f} s"
        return True, ""

    def wait_gps(self):
        print(f"[*] Waiting for GPS fix >= {GPS_MIN_FIX}, >= {GPS_MIN_SATS} sats ...")
        t0 = time.time()
        while time.time() - t0 < GPS_TIMEOUT_S:
            self.pump()
            if self.fix_type >= GPS_MIN_FIX and self.sats >= GPS_MIN_SATS:
                print(f"[+] GPS OK: fix={self.fix_type}, sats={self.sats}")
                return
            time.sleep(0.2)
        raise RuntimeError(f"GPS not good enough (fix={self.fix_type}, sats={self.sats})")

    # ---- actions
    def set_mode(self, name):
        self.check_pilot()                          # last look before commanding: did the pilot just switch?
        before = self.m.flightmode
        self.expected_mode = None                   # check_pilot would trip while the mode is changing...
        self.m.set_mode(self.modes[name])
        t0 = time.time()
        while time.time() - t0 < MODE_TIMEOUT_S:
            self.pump()
            if self.rc_failsafe:
                raise PilotTookOver("RADIO FAILSAFE - transmitter link lost; Pixhawk failsafe is in charge")
            if self.m.flightmode == name:
                self.expected_mode = name
                print(f"[+] Mode: {name}")
                return
            if self.m.flightmode != before:         # ...so watch for a mode that is neither old nor requested
                raise PilotTookOver(f"mode changed to {self.m.flightmode} while switching to {name}")
            time.sleep(0.05)
        raise RuntimeError(f"Could not enter {name} mode (still {self.m.flightmode})")

    def arm(self):
        """Arm. The command is re-sent every 2 s until the autopilot answers (one packet can be lost on the HM30)."""
        print("[*] Arming ...")
        cmd = mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM
        self.last_ack.pop(cmd, None)
        t0, last_sent = time.time(), 0.0
        while time.time() - t0 < ARM_TIMEOUT_S:
            if cmd not in self.last_ack and time.time() - last_sent >= 2.0:
                self.m.mav.command_long_send(self.m.target_system, self.m.target_component, cmd, 0, 1, 0, 0, 0, 0, 0, 0)
                last_sent = time.time()
            self.check_pilot()
            if self.armed():
                print("[+] Armed")
                return
            time.sleep(0.1)
        result = self.last_ack.get(cmd)
        if result is None:
            raise RuntimeError("Arming failed - the FC never answered the arm command (link dropping packets?)")
        if result == 0:
            raise RuntimeError("Arming failed - FC ACCEPTED the arm command but no armed heartbeat arrived")
        raise RuntimeError(f"Arming failed - FC REFUSED (result {result}); see the [FC] PreArm lines above")

    def command_takeoff(self, alt):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt)

    def send_body_velocity(self, vx, vy, vz=0.0, yaw_rate=0.0):
        """Body-frame velocity setpoint (vx forward, vy right, vz DOWN, m/s). GUIDED stops the vehicle if no new
        setpoint arrives for ~3 s, so this is called continuously (10 Hz)."""
        self.m.mav.set_position_target_local_ned_send(
            0, self.m.target_system, self.m.target_component, mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            VEL_YAWRATE_MASK, 0, 0, 0, vx, vy, vz, 0, 0, 0, 0, yaw_rate)

    def land(self):
        print("[*] Landing ...")
        self.set_mode("LAND")
        t0 = time.time()
        while time.time() - t0 < LAND_TIMEOUT_S:
            self.check_pilot()
            if not self.armed():
                print("[+] Landed and disarmed")
                return
            time.sleep(0.2)
        print(f"[!] Still armed after {LAND_TIMEOUT_S:.0f} s - check the drone")


# =====================================================================
# THREADS
# =====================================================================
class RawRecorder:
    """Background thread: writes every NEW camera frame, untouched, to an mp4."""

    def __init__(self, cam, path, fps, log):
        self.cam, self.path, self.fps, self.log = cam, path, fps, log
        self.frames = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        log.info(f"recording raw camera video to {path} at {fps:.0f} fps")

    def _run(self):
        writer, last_ts = None, 0.0
        try:
            while not self._stop.is_set():
                frame, ts = self.cam.read()
                if frame is None or ts == last_ts:
                    time.sleep(0.003)
                    continue
                last_ts = ts
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    if not writer.isOpened():
                        self.log.error(f"raw video: cannot write {self.path}")
                        return
                writer.write(frame)
                self.frames += 1
        except Exception as exc:                        # a recording problem must never stop the flight
            self.log.error(f"raw video stopped: {exc!r}")
        finally:
            if writer is not None:
                writer.release()

    def close(self):
        self._stop.set()
        self.thread.join(timeout=3.0)
        self.log.info(f"raw video saved: {self.path} ({self.frames} frames)")


class FlightLog:
    """Background thread: telemetry + camera health every 0.2 s -> CSV, and the camera stall log.
    Only READS the mission's state (never touches MAVLink), so it cannot disturb the flight."""

    def __init__(self, mission, path, log):
        self.m, self.path, self.log = mission, path, log
        self.stalls, self.longest_stall = 0, 0.0
        self._stop = threading.Event()
        self.t0 = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with open(self.path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(CSV_COLUMNS)
                stall_since = None
                while not self._stop.wait(0.2):
                    now, m = time.time(), self.m
                    d, cam = m.d, m.cam
                    age = fps = frames = None
                    if cam is not None:
                        age, fps, frames = cam.age(), cam.fps, cam.frame_count
                        if frames and age > STALL_S and stall_since is None:    # (no stall before the first frame)
                            stall_since = now - age
                            self.log.warning(f"camera stall started (newest frame {age:.2f} s old)")
                        elif age <= STALL_S and stall_since is not None:
                            dur = now - stall_since
                            self.stalls += 1
                            self.longest_stall = max(self.longest_stall, dur)
                            self.log.info(f"camera recovered after a {dur:.1f} s stall (phase {m.phase})")
                            stall_since = None
                    cam_cols = ["" if age is None else f"{age:.3f}", "" if fps is None else f"{fps:.1f}",
                                "" if frames is None else frames]
                    if d is None:
                        w.writerow([f"{now:.3f}", f"{now - self.t0:.2f}", m.phase] + [""] * 8 + cam_cols)
                    else:
                        link_ok, _ = d.telemetry_ok()
                        w.writerow([f"{now:.3f}", f"{now - self.t0:.2f}", m.phase, d.flightmode, int(d.armed()),
                                    f"{d.rel_alt:.2f}", f"{d.lx:.2f}", f"{d.ly:.2f}",
                                    "" if d.heading is None else f"{d.heading:.0f}",
                                    "" if d.batt_v is None else f"{d.batt_v:.2f}", int(link_ok)] + cam_cols)
                    f.flush()
        except Exception as exc:
            self.log.error(f"flight log stopped: {exc!r}")

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2.0)


class Display:
    """Background thread: live camera window from the first frame to the end. The window is created, pumped and
    destroyed by this thread only. The overlay shows the frame age and fps and a clock that keeps running, so a
    frozen picture is obvious (the clock moves, the picture and its age do not). Closing it with q only closes
    the preview; it never affects the flight."""

    NAME = "check_flight camera"
    WIDTH = 960

    def __init__(self, mission, log):
        self.m, self.log = mission, log
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        shown = False
        try:
            while not self._stop.wait(0.033):
                m, cam = self.m, self.m.cam
                if cam is None:
                    continue
                frame, _ = cam.read()
                age = cam.age()
                if frame is None:
                    img = np.zeros((540, self.WIDTH, 3), np.uint8)
                else:
                    scale = self.WIDTH / frame.shape[1]
                    img = cv2.resize(frame, None, fx=scale, fy=scale)       # draw on the small copy: cheap
                d = m.d
                lines = [(f"{m.phase}   mode {'--' if d is None else d.flightmode}   "
                          f"alt {0.0 if d is None else d.rel_alt:.1f} m", (255, 255, 255)),
                         (("waiting for the first camera frame" if frame is None else
                           f"frame age {1000 * age:.0f} ms   cam {cam.fps:.1f} fps   frames {cam.frame_count}"),
                          (255, 255, 255)),
                         (time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}   (clock = this "
                          f"window is alive)", (200, 200, 200))]
                for i, (text, col) in enumerate(lines):
                    cv2.putText(img, text, (12, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                    cv2.putText(img, text, (12, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
                if frame is not None and age > STALL_S:
                    banner = f"STALE  {age:.1f} s"
                    cv2.putText(img, banner, (12, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8)
                    cv2.putText(img, banner, (12, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
                cv2.imshow(self.NAME, img)
                shown = True
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.log.info("preview closed with q (the flight is not affected)")
                    return
        except Exception as exc:                        # a preview problem must never stop the flight
            self.log.warning(f"preview stopped: {exc!r}")
        finally:
            if shown:
                cv2.destroyAllWindows()

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2.0)


# =====================================================================
# THE CHECK
# =====================================================================
class CheckFlight:
    def __init__(self, args, log):
        self.a, self.log = args, log
        self.d = None                                   # Link (None in the video-only check)
        self.cam, self.rec, self.flog, self.display = None, None, None, None
        self.phase = "PREFLIGHT"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(HERE, "logs", f"check_flight_{stamp}")
        self.period = 1.0 / args.loop_hz

    # ---------------------------------------------------------------- helpers
    def send(self, vx, vy):
        """One velocity setpoint (body frame), sent at 10 Hz in flight."""
        if self.d.flightmode == "GUIDED":
            self.d.send_body_velocity(vx, vy, 0.0)

    def pace(self, next_t):
        next_t += self.period
        delay = next_t - time.time()
        if delay > 0:
            time.sleep(delay)
            return next_t
        return time.time()                              # fell behind: do not try to catch up

    def set_mode_retry(self, name):
        for i in range(1, MODE_TRIES + 1):
            try:
                self.d.set_mode(name)
                return
            except PilotTookOver:
                raise
            except RuntimeError as exc:
                self.log.warning(f"mode {name}: try {i}/{MODE_TRIES} failed ({exc})")
                if i == MODE_TRIES:
                    raise
                self.d.wait(1.0)

    def arm_retry(self):
        d = self.d
        for i in range(1, ARM_TRIES + 1):
            if d.armed():
                return
            try:
                d.arm()
                return
            except PilotTookOver:
                raise
            except RuntimeError as exc:
                if d.armed():                           # armed late: good
                    return
                self.log.warning(f"arm: try {i}/{ARM_TRIES} failed ({exc})")
                if i == ARM_TRIES:
                    raise Abort("could not arm - read the [FC] PreArm lines above or Mission Planner > Messages")
                d.wait(3.0)

    def land_robust(self):
        d = self.d
        for i in range(1, LAND_TRIES + 1):
            try:
                d.land()                                # LAND mode, then waits for the disarm
                if not d.armed():
                    return True
                self.log.warning("still armed after the landing wait")
            except PilotTookOver:
                raise
            except RuntimeError as exc:
                self.log.warning(f"land: try {i}/{LAND_TRIES} failed ({exc})")
            d.wait(1.0)
        self.log.error("COULD NOT CONFIRM LANDING - take over with the transmitter now")
        return False

    def require_armed(self):
        if not self.d.armed():
            raise Abort("vehicle disarmed")

    def link_gate(self, stale_since):
        """Telemetry freshness in flight: warn once per episode, land after LINK_LOST_LAND_S. Returns stale_since."""
        ok, why = self.d.telemetry_ok()
        if ok:
            if stale_since is not None:
                self.log.info(f"telemetry back after {time.time() - stale_since:.1f} s")
            return None
        if stale_since is None:
            stale_since = time.time()
            self.log.warning(f"telemetry stale: {why} - holding")
        elif time.time() - stale_since > LINK_LOST_LAND_S:
            raise Abort(f"telemetry lost for {time.time() - stale_since:.1f} s")
        return stale_since

    # ---------------------------------------------------------------- camera
    def start_camera(self):
        a, log = self.a, self.log
        if a.no_camera:
            return
        try:
            self.cam = CameraStream(a.camera)           # RTSP over UDP, decoded in its own process
            if not a.no_display:
                self.display = Display(self, log)       # live window from the very start
            if self.cam.wait_first_frame(CAMERA_FIRST_FRAME_S):
                n0, t0 = self.cam.frame_count, time.time()
                time.sleep(2.0)
                fps = (self.cam.frame_count - n0) / (time.time() - t0)
                h, w = self.cam.read()[0].shape[:2]
                log.info(f"camera OK: {fps:.1f} fps, frame {w}x{h}")
            else:
                log.warning(f"camera: no frame in {CAMERA_FIRST_FRAME_S:.0f} s ({self.cam.error}) - "
                            f"carrying on, the feed keeps reconnecting")
        except Exception as exc:                        # the camera is not needed to fly
            log.warning(f"camera unavailable ({exc}) - carrying on without it")
            self.cam = None
        self.flog = FlightLog(self, self.base + ".csv", log)

    def start_recorder(self):
        if self.cam is not None:
            fps = self.cam.fps
            self.rec = RawRecorder(self.cam, self.base + "_raw.mp4", fps if fps >= 5 else 25.0, self.log)

    # ---------------------------------------------------------------- preflight
    def preflight(self):
        log = self.log
        log.info("STATE PREFLIGHT: *** LIVE: --fly ***")
        self.start_camera()
        self.d = Link(self.a.conn)
        d = self.d
        log.mp_handler.attach(d)                        # from here every log line also goes to Mission Planner
        log.info("log lines are also sent to Mission Planner (Messages tab)")
        end = time.time() + LOCAL_WAIT_S
        while True:                                     # EKF origin: LOCAL_POSITION_NED only flows once it exists
            d.request_streams()                         # re-sent: one packet can be lost on the HM30 link
            d.wait(1.0)
            if d.have_local:
                break
            if time.time() > end:
                raise Abort(f"no LOCAL_POSITION_NED in {LOCAL_WAIT_S:.0f} s - EKF has no origin yet "
                            f"(wait for GPS lock / 'EKF3 IMU0 is using GPS', or reboot the FC)")
            log.info("waiting for LOCAL_POSITION_NED (EKF origin) ...")
        d.wait_gps()
        for _ in range(10):                             # telemetry fresh before anything is commanded
            ok, why = d.telemetry_ok()
            if ok:
                break
            d.wait(1.0)
        else:
            raise Abort(f"telemetry not fresh: {why}")
        log.info(f"battery before takeoff: {'unknown' if d.batt_v is None else f'{d.batt_v:.2f} V'}")
        a = self.a
        log.info(f"route: takeoff {a.alt:g} m, hover {a.hover1:g} s, forward {a.dist:g} m at {a.speed:g} m/s, "
                 f"hover {a.hover2:g} s, land")

    def wait_go(self):
        """Type GO to start (the link keeps being pumped while waiting). False = quit."""
        if self.a.yes:
            return True
        answer = []

        def ask():
            try:
                answer.append(input("\n>>> READY. Type GO to ARM AND FLY, Q to quit: ").strip().upper())
            except EOFError:
                answer.append("Q")

        while True:
            answer.clear()
            threading.Thread(target=ask, daemon=True).start()
            while not answer:
                self.d.check_pilot()                    # heartbeat + telemetry stay fresh while waiting
                time.sleep(0.1)
            if answer[0] == "GO":
                return True
            if answer[0] == "Q":
                return False
            print(f"    '{answer[0]}' - type GO or Q")

    # ---------------------------------------------------------------- flight phases
    def takeoff(self):
        a, d, log = self.a, self.d, self.log
        self.phase = "TAKEOFF"
        self.set_mode_retry("GUIDED")
        self.arm_retry()
        # the flight controller disarms by itself if no takeoff follows the arming for a few seconds
        t0, last_cmd = time.time(), 0.0
        while time.time() - t0 < TAKEOFF_WAIT_S:
            d.check_pilot()
            if not d.armed():
                raise Abort("disarmed during takeoff")
            if d.rel_alt >= a.alt * TAKEOFF_REACHED_FRAC:
                log.info(f"airborne at {d.rel_alt:.1f} m after {time.time() - t0:.1f} s")
                return
            if d.rel_alt < 0.3 and time.time() - last_cmd >= TAKEOFF_RESEND_S:
                d.command_takeoff(a.alt)                # re-sent until the drone climbs: one packet can be lost
                last_cmd = time.time()
            time.sleep(0.1)
        raise Abort(f"did not reach {a.alt:g} m in {TAKEOFF_WAIT_S:.0f} s (at {d.rel_alt:.1f} m)")

    def hold(self, seconds, phase):
        """Hover: zero velocity at 10 Hz for `seconds`."""
        d, log = self.d, self.log
        self.phase = phase
        log.info(f"STATE {phase}: hovering {seconds:g} s at {d.rel_alt:.1f} m")
        end, next_t, stale_since = time.time() + seconds, time.time(), None
        while time.time() < end:
            d.check_pilot()
            self.require_armed()
            stale_since = self.link_gate(stale_since)
            self.send(0.0, 0.0)
            next_t = self.pace(next_t)

    def forward(self):
        a, d, log = self.a, self.d, self.log
        self.phase = "FORWARD"
        lx0, ly0 = d.lx, d.ly
        log.info(f"STATE FORWARD: {a.dist:g} m at {a.speed:g} m/s")
        t0 = time.time()
        limit = a.dist / a.speed + 10.0
        next_t, stale_since, done = time.time(), None, 0.0
        while True:
            d.check_pilot()
            self.require_armed()
            now = time.time()
            ok, _ = d.telemetry_ok()
            done = math.hypot(d.lx - lx0, d.ly - ly0)
            remaining = a.dist - done
            if not ok:
                stale_since = self.link_gate(stale_since)   # position unknown: hold, never fly blind
                self.send(0.0, 0.0)
            else:
                stale_since = None
                if remaining <= 0.10:
                    break
                if now - t0 > limit:
                    log.warning(f"forward leg timed out after {limit:.0f} s at {done:.2f} m - stopping")
                    break
                v = a.speed if remaining > 1.0 else max(0.3, min(a.speed, remaining))   # gentle stop
                self.send(v, 0.0)
            next_t = self.pace(next_t)
        self.send(0.0, 0.0)
        log.info(f"forward leg done: {done:.2f} m in {time.time() - t0:.1f} s")

    # ---------------------------------------------------------------- run / shutdown
    def run_flight(self):
        a, log = self.a, self.log
        self.preflight()
        if not self.wait_go():
            log.info("quit before takeoff - nothing was flown")
            return
        self.start_recorder()
        self.takeoff()
        self.hold(a.hover1, "HOVER_1")
        self.forward()
        self.hold(a.hover2, "HOVER_2")
        self.phase = "LAND"
        log.info("STATE LAND")
        self.land_robust()                              # sets LAND mode itself, with retries
        self.phase = "DONE"
        log.info("STATE DONE: flight check finished")

    def run_video_only(self):
        """No --fly: camera + window + recording + stall log, no MAVLink at all."""
        a, log = self.a, self.log
        log.info(f"VIDEO ONLY (no --fly): nothing is sent to the vehicle, checking the feed for {a.video_seconds:g} s")
        self.phase = "VIDEO_ONLY"
        self.start_camera()
        if self.cam is None:
            log.error("no camera - nothing to check")
            return
        self.start_recorder()
        t_end, next_report = time.time() + a.video_seconds, time.time() + 5.0
        while time.time() < t_end:
            time.sleep(0.2)
            if time.time() >= next_report:
                next_report += 5.0
                log.info(f"cam {self.cam.fps:.1f} fps, newest frame {self.cam.age():.2f} s old, "
                         f"stalls so far {self.flog.stalls}")
        self.phase = "DONE"

    def emergency(self, reason):
        """Ctrl-C / error: zero velocity, then LAND. Only while WE own the vehicle (GUIDED + armed)."""
        log, d = self.log, self.d
        log.error(f"ABORT: {reason}")
        if d is None:
            return
        try:
            d.pump()
            if d.flightmode != "GUIDED" or not d.armed():
                log.info(f"mode {d.flightmode}, armed={d.armed()} - not commanding anything")
                return
            for _ in range(5):
                self.send(0.0, 0.0)
                time.sleep(0.1)
            self.phase = "LAND"
            log.info("commanding LAND")
            self.land_robust()
        except PilotTookOver as exc:
            log.warning(f"pilot took over during the abort ({exc}) - sending nothing more")
        except Exception as exc:
            log.error(f"emergency command failed: {exc!r} - take over with the transmitter")

    def close(self):
        try:
            if self.rec:
                self.rec.close()
            if self.display:
                self.display.close()
            if self.cam:
                self.cam.release()
        finally:
            if self.flog:
                self.flog.close()
                self.log.info(f"camera stalls > {STALL_S:g} s: {self.flog.stalls}, longest {self.flog.longest_stall:.1f} s")
                self.log.info(f"per-sample log: {self.base}.csv")


# =====================================================================
class MissionPlannerHandler(logging.Handler):
    """Every log line -> a STATUSTEXT to the flight controller -> Mission Planner's Messages tab (and HUD).
    Lines logged before the link exists wait and are sent once attach() is called."""

    SEVERITY = {logging.INFO: 6, logging.WARNING: 4, logging.ERROR: 3, logging.CRITICAL: 2}   # MAV_SEVERITY
    PREFIX = "CHK: "
    MAX_PENDING = 30

    def __init__(self):
        super().__init__(logging.INFO)
        self.link, self.pending = None, []

    def attach(self, link):
        self.link = link
        for item in self.pending:
            link.send_text(*item)
        self.pending.clear()

    def emit(self, record):
        try:
            text = record.getMessage().strip()
            if not text:
                return
            if "\n" in text:                                    # a traceback: keep its first and its last line
                lines = [ln for ln in text.splitlines() if ln.strip()]
                text = f"{lines[0].strip()}: {lines[-1].strip()}"
            item = (self.SEVERITY.get(record.levelno, 6), self.PREFIX + text)
            if self.link is not None:
                self.link.send_text(*item)
            elif len(self.pending) < self.MAX_PENDING:
                self.pending.append(item)
        except Exception:
            pass                                                # a status line must never break the flight


def setup_logging(base):
    log = logging.getLogger("check_flight")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(base + ".log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.mp_handler = MissionPlannerHandler()                    # attached to the link in preflight()
    log.addHandler(log.mp_handler)
    return log


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fly", action="store_true", help="LIVE: arm and fly (default: video-only check, no MAVLink)")
    ap.add_argument("--yes", action="store_true", help="do not wait for GO (dangerous with --fly)")
    ap.add_argument("--camera", default=DEFAULT_CAMERA, help=f"RTSP URL (default {DEFAULT_CAMERA})")
    ap.add_argument("--no-camera", action="store_true", help="fly without the camera")
    ap.add_argument("--no-display", action="store_true", help="no live camera window")
    ap.add_argument("--conn", default=DEFAULT_CONN, help=f"MAVLink connection (default {DEFAULT_CONN})")
    ap.add_argument("--alt", type=float, default=5.0, help="takeoff altitude, m (default 5)")
    ap.add_argument("--hover1", type=float, default=20.0, help="first hover, s (default 20)")
    ap.add_argument("--dist", type=float, default=5.0, help="forward distance, m (default 5)")
    ap.add_argument("--speed", type=float, default=1.0, help="forward speed, m/s (default 1)")
    ap.add_argument("--hover2", type=float, default=5.0, help="second hover, s (default 5)")
    ap.add_argument("--loop-hz", type=float, default=10.0, help="setpoint rate (default 10)")
    ap.add_argument("--video-seconds", type=float, default=60.0, help="length of the video-only check (default 60)")
    a = ap.parse_args()
    errs = []
    if not 1.0 <= a.alt <= 30.0:
        errs.append("--alt must be 1..30 m")
    if not 0.5 <= a.dist <= 30.0:
        errs.append("--dist must be 0.5..30 m")
    if not 0.1 <= a.speed <= 2.0:
        errs.append("--speed must be 0.1..2 m/s")
    if a.hover1 < 0 or a.hover2 < 0:
        errs.append("hover times must be >= 0")
    if not 2.0 <= a.loop_hz <= 20.0:
        errs.append("--loop-hz must be 2..20 (GUIDED needs a setpoint at least every 3 s)")
    if errs:
        ap.error("; ".join(errs))
    return a


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":    # the camera reader process
        worker_main(sys.argv[2], sys.argv[3])
        return
    a = parse_args()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    m = CheckFlight(a, None)
    log = m.log = setup_logging(m.base)
    if a.fly:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    code = 0
    try:
        if a.fly:
            m.run_flight()
        else:
            m.run_video_only()
    except PilotTookOver as exc:
        log.warning(f"PILOT TOOK OVER ({exc}). Script stopped, no more commands sent.")
        code = 2
    except KeyboardInterrupt:
        m.emergency("Ctrl-C")
        code = 130
    except Abort as exc:
        m.emergency(str(exc))
        code = 1
    except Exception as exc:
        log.error("error\n" + traceback.format_exc())
        m.emergency(repr(exc))
        code = 1
    finally:
        m.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
