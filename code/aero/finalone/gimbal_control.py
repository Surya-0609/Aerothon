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
#   Q      -> quit
#
# Orientation helpers (use them when the camera is mounted facing down / inverted):
#   F      -> rotate the video image by 180 degrees
#   I      -> reverse W/S direction
#   O      -> reverse A/D direction
#   L      -> turn the software angle limits on/off
#
# Requires:  pip install av opencv-python numpy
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
        self.error = None
        self.fps = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        container = None
        try:
            container = av.open(self.url)           # default options, as in your test
            stream = container.streams.video[0]
            count, start = 0, time.perf_counter()
            for packet_frame in container.decode(stream):
                if self._stop.is_set():
                    break
                img = packet_frame.to_ndarray(format="bgr24")
                with self._lock:
                    self.frame = img
                count += 1
                elapsed = time.perf_counter() - start
                if elapsed >= 1.0:
                    self.fps = count / elapsed
                    count, start = 0, time.perf_counter()
        except Exception as exc:                     # report instead of dying silently
            self.error = str(exc)
        finally:
            if container is not None:
                container.close()

    def read(self):
        with self._lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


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


def draw_hud(frame, target, reported, step, fps, error, flags, zoom_text):
    lines = [
        f"Video FPS {fps:4.1f}" + (f"  ERROR: {error}" if error else ""),
        flags,
        zoom_text,
        f"Target   yaw {target[0]:6.1f}  pitch {target[1]:6.1f}",
        f"Reported yaw {reported[0]:6.1f}  pitch {reported[1]:6.1f}" if reported
        else "Reported: no reply",
        f"Step {step:.1f} deg   W/S up/down  A/D left/right  C center  Q quit",
    ]
    for i, text in enumerate(lines):
        y = 25 + i * 25
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)


def main():
    gimbal = SiyiGimbal()
    video = VideoStream(RTSP_URL)

    target = [0.0, 0.0]          # yaw, pitch we ask the gimbal to hold
    step = 5.0
    reported = None
    last_poll = 0.0

    rotate_image = ROTATE_IMAGE_180
    invert_pitch = INVERT_PITCH_KEYS
    invert_yaw = INVERT_YAW_KEYS
    limits_on = True
    zoom = 1.0

    gimbal.center()
    time.sleep(1.0)

    try:
        while True:
            frame = video.read()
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
            draw_hud(frame, target, reported, step, video.fps, video.error, flags, zoom_text)
            cv2.imshow("Gimbal control (PyAV)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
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
        video.stop()
        cv2.destroyAllWindows()
        gimbal.close()


if __name__ == "__main__":
    main()
