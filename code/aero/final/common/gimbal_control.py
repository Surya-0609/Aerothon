# gimbal_control.py
# Interactive control of a SIYI A8 mini gimbal over Ethernet, with live PyAV video.
# Self-contained: you do not need any other gimbal file.
#
# Keys (click on the video window first):
#   W / S  -> look up / down
#   A / D  -> look left / right
#   C      -> center gimbal
#   X      -> look straight down
#   E / R  -> zoom in / zoom out (software zoom: crops the center of the video)
#   = / -  -> bigger / smaller step size
#   V      -> start / stop recording the video (camera frames at full size, no zoom / HUD)
#             -> final/recordings/gimbal_YYYYMMDD_HHMMSS.mp4  (use it to test the banner detectors:
#                python common/banner_detector.py --source recordings/<file>.mp4 --config config/...json)
#             Every recorded frame has a dim strip along the top: clock time, REC time (flight time on the
#             battery), battery voltage / current / flight mode from the drone (MAVLink).
#             Connection loss is shown in RED in the strip (live window and recording) and printed with its
#             time in the terminal: "VIDEO LOST" (no camera frame for VIDEO_LOST_S) and "DRONE LINK LOST" (no
#             message from the autopilot for DRONE_LOST_S). While the camera picture is missing, the last
#             frame is repeated, so the recording keeps real time. The stream reconnects by itself.
#   Q      -> quit (stops a running recording)
#
# Options:  python gimbal_control.py --no-drone     no MAVLink link (no battery, no drone-link warning)
#           the drone link is the "conn" of config/mission_config.json, "drone" section
#
# Orientation helpers (use them when the camera is mounted facing down / inverted):
#   F      -> rotate the video image by 180 degrees
#   I      -> reverse W/S direction
#   O      -> reverse A/D direction
#   L      -> turn the software angle limits on/off
#
# Requires:  pip install av opencv-python numpy
import argparse
import os
import socket
import struct
import threading
import time

import av
import cv2
import numpy as np

CAM_IP = "192.168.144.25"
CAM_PORT = 37260
RTSP_URL = f"rtsp://{CAM_IP}:8554/main.264"
DISPLAY_SIZE = (1280, 720)

# Command IDs (verify against the official A8 mini SDK document for your firmware)
CMD_CENTER = 0x08
CMD_ATTITUDE = 0x0D
CMD_SET_ANGLE = 0x0E

# Software limits for the target angle (adjust to your unit's specification)
YAW_LIMITS = (-135.0, 135.0)
PITCH_LIMITS = (-90.0, 25.0)

# Your readings (center -> 179.9, command -30 -> 149.9) suggest the reported
# pitch is shifted by 180 degrees. Set this to 0 if the video shows it is not.
PITCH_READBACK_OFFSET = 180.0

# Start-up values for the orientation helpers (you can also toggle them with F / I / O
# while the program runs, then copy the values that work into these lines).
ROTATE_IMAGE_180 = False     # True if the video appears upside down
INVERT_PITCH_KEYS = False    # True if W makes the camera look DOWN
INVERT_YAW_KEYS = False      # True if D makes the camera look LEFT

# Pitch used by the X key (straight down)
DOWN_PITCH = -90.0

# Software zoom: crops the center of the video. (The camera's own zoom command
# was acknowledged but never changed the picture on your unit.)
ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 1.0, 8.0, 0.25

# Video recording (V key)
RECORD_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "recordings"))
RECORD_FPS_DEFAULT = 25.0    # used if the stream FPS is not measured yet (SIYI A8 mini: 25 fps)

# Connection loss
VIDEO_LOST_S = 1.0           # no new camera frame for this long = VIDEO LOST
DRONE_LOST_S = 2.5           # no message from the autopilot for this long = DRONE LINK LOST (as hb_timeout)
BACK_SHOW_S = 6.0            # "... back after x s" stays on the picture this long
BATT_OLD_S = 5.0             # battery value older than this is shown as "last known"
STREAM_TIMEOUT_S = (30.0, 3.0)   # (open, read) timeouts of the RTSP stream, as camera_stream.py: a frozen
                                 # stream raises after 3 s and is reopened


def crc16_xmodem(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap180(angle):
    """Wrap any angle into the range -180..180."""
    return (angle + 180.0) % 360.0 - 180.0


class VideoStream:
    """Decodes the RTSP stream in a background thread and keeps ONLY the newest frame.

    The main loop (keyboard, gimbal polling, drawing) can never slow the decoder
    down, so old frames cannot pile up and create latency.
    """

    def __init__(self, url):
        self.url = url
        self.frame = None
        self.seq = 0                 # number of the newest frame (the recorder writes each frame once)
        self.t_frame = 0.0           # time.time() of the newest frame (0 = none yet)
        self.error = None
        self.fps = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():               # connection lost / stream frozen: reopen it
            container = None
            try:
                container = av.open(self.url, timeout=STREAM_TIMEOUT_S)
                stream = container.streams.video[0]
                count, start = 0, time.perf_counter()
                for packet_frame in container.decode(stream):
                    if self._stop.is_set():
                        break
                    img = packet_frame.to_ndarray(format="bgr24")
                    with self._lock:
                        self.frame = img
                        self.seq += 1
                        self.t_frame = time.time()
                    self.error = None
                    count += 1
                    elapsed = time.perf_counter() - start
                    if elapsed >= 1.0:
                        self.fps = count / elapsed
                        count, start = 0, time.perf_counter()
            except Exception as exc:                 # report instead of dying silently
                self.error = str(exc)
            finally:
                if container is not None:
                    container.close()
            self.fps = 0.0
            self._stop.wait(1.0)                     # then try again

    def read(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def read_seq(self):
        """(newest frame, its number); the number grows by one per decoded frame."""
        with self._lock:
            return (None if self.frame is None else self.frame.copy()), self.seq

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


class Recorder:
    """Writes the camera frames to an .mp4 (each decoded frame once; hold() repeats one while video is lost)."""

    def __init__(self):
        self.writer = None
        self.path = None
        self.frames = 0
        self.t0 = 0.0
        self.fps = RECORD_FPS_DEFAULT
        self.last_seq = 0

    @property
    def on(self):
        return self.writer is not None

    def start(self, frame, fps):
        os.makedirs(RECORD_DIR, exist_ok=True)
        self.path = os.path.join(RECORD_DIR, time.strftime("gimbal_%Y%m%d_%H%M%S.mp4"))
        h, w = frame.shape[:2]
        fps = fps if fps > 1.0 else RECORD_FPS_DEFAULT
        self.fps = fps
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self.writer.isOpened():
            print(f"[REC] could not open {self.path}")
            self.writer = None
            return
        self.frames, self.t0 = 0, time.time()
        print(f"[REC] recording {w}x{h} at {fps:.1f} fps -> {self.path}")

    def write(self, frame, seq):
        if self.writer is None or frame is None or seq == self.last_seq:
            return
        self.last_seq = seq
        self.writer.write(frame)
        self.frames += 1

    def hold(self, make_frame, now):
        """Video lost: repeat the last picture so the recording keeps real time (frames written = REC time x fps).
        make_frame() builds the picture (with the current red text); called only when frames are due."""
        if self.writer is None:
            return
        due = int((now - self.t0) * self.fps) - self.frames
        if due <= 0:
            return
        f = make_frame()
        for _ in range(min(due, int(2 * self.fps))):
            self.writer.write(f)
            self.frames += 1

    def stop(self):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        print(f"[REC] stopped: {self.frames} frames, {time.time() - self.t0:.1f} s -> {self.path}")


class DroneLink:
    """MAVLink link to the autopilot in its own thread (drone_control.Drone, the "drone" section of
    config/mission_config.json): battery, flight mode, and how long ago the autopilot last sent anything.
    Read-only: it only reads telemetry and sends the GCS heartbeat. Do NOT run it together with run_mission.py
    (both would be GCS id 254 on the same link)."""

    def __init__(self):
        self.state = "connecting"    # connecting | ok | failed (it retries every 5 s)
        self.error = ""
        self.d = None
        self.batt_v = self.batt_a = None
        self.t_batt = 0.0            # time.time() of the last SYS_STATUS
        self.mode = None
        self.armed = False
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _on_msg(self, msg):
        if msg.get_type() == "SYS_STATUS" and msg.get_srcSystem() == self.d.m.target_system:
            self.t_batt = time.time()

    def _run(self):
        try:
            from drone_control import Drone          # needs pymavlink; only this thread is affected if missing
        except Exception as exc:
            self.state, self.error = "failed", f"drone_control not available: {exc}"
            print(f"[DRONE] {self.error}")
            return
        while not self._stop.is_set() and self.d is None:
            try:
                d = Drone()                          # waits up to heartbeat_wait_s for the autopilot
                d.request_streams()
                d.listeners.append(self._on_msg)
                self.d = d
            except Exception as exc:
                self.state, self.error = "failed", str(exc)
                print(f"[DRONE] no link yet ({exc}) - retrying")
                self._stop.wait(5.0)
        if self.d is None:
            return
        self.state = "ok"
        print("[DRONE] link OK")
        d, last_req = self.d, time.time()
        while not self._stop.is_set():
            try:
                d.pump()
                self.batt_v, self.batt_a = d.batt_v, d.batt_a
                self.mode, self.armed = d.flightmode, d.armed()
                if time.time() - last_req > 10.0:    # the autopilot forgets the rates after a reboot
                    d.request_streams()
                    last_req = time.time()
            except Exception as exc:
                self.error = str(exc)
            time.sleep(0.02)

    def age(self):
        """Seconds since the autopilot last sent anything; None until the first connection."""
        return None if self.d is None else self.d.heartbeat_age()

    def close(self):
        self._stop.set()


class LossWatch:
    """One connection: lost when its data is older than limit_s. Prints every loss and recovery with its time."""

    def __init__(self, name, limit_s):
        self.name, self.limit = name, limit_s
        self.started = False         # True after the first good reading (never connected is not a "loss")
        self.lost_at = None          # when the gap really began
        self.back_at, self.back_dur = 0.0, 0.0

    def update(self, age, now, when):
        """age = seconds since the last data (None = nothing yet). when(t) -> "HH:MM:SS (REC hh:mm:ss)"."""
        if age is None:
            return
        if age <= self.limit:
            if self.lost_at is not None:
                self.back_at, self.back_dur = now, now - self.lost_at
                print(f"[BACK] {when(now)}  {self.name} back after {self.back_dur:.1f} s")
                self.lost_at = None
            self.started = True
        elif self.started and self.lost_at is None:
            self.lost_at = now - age
            print(f"[LOST] {when(self.lost_at)}  {self.name} LOST")

    def alert(self, now):
        """(text, colour) for the strip, or None."""
        if self.lost_at is not None:
            return f"{self.name} LOST {now - self.lost_at:.1f} s", (0, 0, 255)
        if now - self.back_at < BACK_SHOW_S:
            return f"{self.name} back after {self.back_dur:.1f} s", (0, 200, 255)
        return None


def hms(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def battery_item(link, now):
    """(text, colour) for the strip, or None without a drone link (--no-drone)."""
    if link is None:
        return None
    if link.batt_v is None or not link.t_batt:
        return {"connecting": "BATT -- (connecting to the drone)",
                "failed": "BATT -- (no drone link)"}.get(link.state, "BATT -- (no battery data yet)"), (0, 200, 255)
    text = f"BATT {link.batt_v:.2f} V" + ("" if link.batt_a is None else f"  {link.batt_a:.1f} A")
    text += f"  {link.mode} {'ARMED' if link.armed else 'disarmed'}"
    age = now - link.t_batt
    if age > BATT_OLD_S:
        return text + f"  (last known, {age:.0f} s old)", (0, 200, 255)
    return text, (255, 255, 255)


def draw_stamp(img, now, rec, link, alerts):
    """Dim strip along the top of img: clock, REC time, battery; red alerts on a second row.
    Returns the strip height in pixels. Scales with the image width (1280 px = 34 px per row)."""
    h, w = img.shape[:2]
    k = w / 1280.0
    fs, th, row = 0.7 * k, max(1, int(round(2 * k))), int(34 * k)
    items = [(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), (255, 255, 255)),
             (f"REC {hms(now - rec.t0)}" if rec.on else "not recording", (0, 0, 255) if rec.on else (170, 170, 170))]
    batt = battery_item(link, now)
    if batt:
        items.append(batt)
    rows = [items] + ([alerts] if alerts else [])
    strip = row * len(rows)
    img[:strip] = (img[:strip] * 0.35).astype(np.uint8)
    for r, row_items in enumerate(rows):
        x, y = int(12 * k), int(row * r + row * 0.72)
        for text, col in row_items:
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2)
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)
            x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] + int(34 * k)
    return strip


class SiyiGimbal:
    def __init__(self, ip=CAM_IP, port=CAM_PORT, timeout=0.3):
        self.addr = (ip, port)
        self.timeout = timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def _packet(self, cmd, data=b""):
        head = (b"\x55\x66" + bytes([0x01])
                + struct.pack("<HH", len(data), self.seq)
                + bytes([cmd]) + data)
        self.seq = (self.seq + 1) & 0xFFFF
        return head + struct.pack("<H", crc16_xmodem(head))

    @staticmethod
    def _valid(resp, cmd):
        if len(resp) < 10 or resp[:2] != b"\x55\x66" or resp[7] != cmd:
            return False
        (crc,) = struct.unpack("<H", resp[-2:])
        return crc == crc16_xmodem(resp[:-2])

    def _drain(self):
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recvfrom(1024)
        except OSError:
            pass

    def _send(self, cmd, data=b"", wait=True):
        self._drain()
        self.sock.sendto(self._packet(cmd, data), self.addr)
        if not wait:
            return None
        deadline = time.time() + self.timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            self.sock.settimeout(remaining)
            try:
                resp, _ = self.sock.recvfrom(1024)
            except (socket.timeout, ConnectionResetError):
                return None
            if self._valid(resp, cmd):
                return resp

    def center(self):
        return self._send(CMD_CENTER, bytes([1]), wait=False)

    def set_angle(self, yaw_deg, pitch_deg):
        yaw = int(clamp(yaw_deg * 10, -32768, 32767))
        pitch = int(clamp(pitch_deg * 10, -32768, 32767))
        return self._send(CMD_SET_ANGLE, struct.pack("<hh", yaw, pitch), wait=False)

    def get_attitude(self):
        resp = self._send(CMD_ATTITUDE)
        if resp is None or len(resp) < 20:
            return None
        yaw, pitch, roll = struct.unpack("<hhh", resp[8:14])
        return yaw / 10.0, pitch / 10.0, roll / 10.0

    def close(self):
        self.sock.close()


def crop_zoom(frame, zoom):
    """Software zoom: keep the center 1/zoom of the full-resolution frame."""
    if zoom <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return frame[y0:y0 + ch, x0:x0 + cw]


def draw_hud(frame, target, reported, step, fps, error, flags, zoom_text, y0=25):
    lines = [
        f"Video FPS {fps:4.1f}" + (f"  ERROR: {error}" if error else ""),
        flags,
        zoom_text,
        f"Target   yaw {target[0]:6.1f}  pitch {target[1]:6.1f}",
        f"Reported yaw {reported[0]:6.1f}  pitch {reported[1]:6.1f}" if reported
        else "Reported: no reply",
        f"Step {step:.1f} deg   W/S up/down  A/D left/right  C center  V record  Q quit",
    ]
    for i, text in enumerate(lines):
        y = y0 + i * 25
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)


def main():
    ap = argparse.ArgumentParser(description="SIYI gimbal control with live video, recording and connection watch")
    ap.add_argument("--no-drone", action="store_true", help="no MAVLink link: no battery / drone-link warning")
    args = ap.parse_args()
    gimbal = SiyiGimbal()
    video = VideoStream(RTSP_URL)
    link = None if args.no_drone else DroneLink()
    watch_video = LossWatch("VIDEO", VIDEO_LOST_S)
    watch_drone = LossWatch("DRONE LINK", DRONE_LOST_S)

    target = [0.0, 0.0]          # yaw, pitch we ask the gimbal to hold
    step = 5.0
    reported = None
    last_poll = 0.0

    rotate_image = ROTATE_IMAGE_180
    invert_pitch = INVERT_PITCH_KEYS
    invert_yaw = INVERT_YAW_KEYS
    limits_on = True
    zoom = 1.0
    rec = Recorder()

    def when(t):
        """Time t as "HH:MM:SS" (+ " (REC hh:mm:ss)" while recording), for the terminal messages."""
        clock = time.strftime("%H:%M:%S", time.localtime(t))
        return f"{clock} (REC {hms(t - rec.t0)})" if rec.on and t >= rec.t0 else clock

    gimbal.center()
    time.sleep(1.0)

    try:
        while True:
            now = time.time()
            frame, seq = video.read_seq()
            raw = frame
            watch_video.update(now - video.t_frame if video.t_frame else None, now, when)
            watch_drone.update(None if link is None else link.age(), now, when)
            alerts = [a for a in (watch_video.alert(now), watch_drone.alert(now)) if a]

            def stamped():
                out = raw.copy()
                draw_stamp(out, time.time(), rec, link, alerts)
                return out
            if rec.on and raw is not None:           # full-size camera frame + strip; before zoom / HUD
                if seq != rec.last_seq:
                    rec.write(stamped(), seq)
                elif watch_video.lost_at is not None:
                    rec.hold(stamped, now)           # camera picture missing: repeat the last frame
            if frame is None:
                frame = np.zeros((DISPLAY_SIZE[1], DISPLAY_SIZE[0], 3), np.uint8)
            else:
                frame = crop_zoom(frame, zoom)
                frame = cv2.resize(frame, DISPLAY_SIZE)
                if rotate_image:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)

            # Read the gimbal angle twice per second (not every frame)
            if time.time() - last_poll > 0.5:
                att = gimbal.get_attitude()
                reported = (att[0], wrap180(att[1] - PITCH_READBACK_OFFSET)) if att else None
                last_poll = time.time()

            flags = (f"Image180 {'ON' if rotate_image else 'off'} | "
                     f"W/S reversed {'ON' if invert_pitch else 'off'} | "
                     f"A/D reversed {'ON' if invert_yaw else 'off'} | "
                     f"Limits {'ON' if limits_on else 'OFF'}")
            zoom_text = f"Zoom {zoom:.2f}x (software)   E in / R out"
            strip = draw_stamp(frame, now, rec, link, alerts)
            draw_hud(frame, target, reported, step, video.fps, video.error, flags, zoom_text, y0=strip + 25)
            if rec.on:
                cv2.circle(frame, (DISPLAY_SIZE[0] - 30, strip + 25), 10, (0, 0, 255), -1)
                cv2.putText(frame, "V = stop", (DISPLAY_SIZE[0] - 110, strip + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("Gimbal control (PyAV)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("v"):
                if rec.on:
                    rec.stop()
                elif raw is None:
                    print("[REC] no video yet - not recording")
                else:
                    rec.start(raw, video.fps)
                    rec.write(stamped(), seq)
            elif key == ord("c"):
                target = [0.0, 0.0]
                gimbal.center()
            elif key == ord("x"):
                target = [0.0, DOWN_PITCH]
                gimbal.set_angle(*target)
            elif key == ord("f"):
                rotate_image = not rotate_image
            elif key == ord("i"):
                invert_pitch = not invert_pitch
            elif key == ord("o"):
                invert_yaw = not invert_yaw
            elif key == ord("l"):
                limits_on = not limits_on
            elif key == ord("e"):
                zoom = min(zoom + ZOOM_STEP, ZOOM_MAX)
            elif key == ord("r"):
                zoom = max(zoom - ZOOM_STEP, ZOOM_MIN)
            elif key in (ord("="), ord("+")):
                step = min(step + 1.0, 30.0)
            elif key == ord("-"):
                step = max(step - 1.0, 1.0)
            elif key in (ord("w"), ord("s"), ord("a"), ord("d")):
                p = -1.0 if invert_pitch else 1.0
                y = -1.0 if invert_yaw else 1.0
                if key == ord("w"):
                    target[1] += step * p
                elif key == ord("s"):
                    target[1] -= step * p
                elif key == ord("d"):
                    target[0] += step * y
                elif key == ord("a"):
                    target[0] -= step * y
                if limits_on:
                    target[0] = clamp(target[0], *YAW_LIMITS)
                    target[1] = clamp(target[1], *PITCH_LIMITS)
                gimbal.set_angle(target[0], target[1])
    finally:
        rec.stop()                                   # also on Q / Ctrl-C: the file is always closed properly
        if link is not None:
            link.close()
        video.stop()
        cv2.destroyAllWindows()
        gimbal.close()


if __name__ == "__main__":
    main()
