"""
gimbal.py  --  points the SIYI A8 mini gimbal to GIMBAL_PITCH_DEG (-90 = straight down) and checks it stays there.

GIMBAL_CONTROL:
  "siyi"    SIYI SDK over UDP (GIMBAL_IP:GIMBAL_PORT, the camera's own IP on the HM30 link).
            Works without the flight controller. Sets follow mode (yaw follows the drone, so
            image-up = drone forward), commands yaw 0 / pitch GIMBAL_PITCH_DEG, reads the attitude
            back 4x per second and re-sends the angle if it drifts.
  "mavlink" gimbal wired to the flight controller (MNT1_TYPE = 8 SIYI): MAV_CMD_DO_MOUNT_CONTROL every
            2 s. The attitude is not read back -> pre-flight shows WARN, check the picture.
  "none"    nothing is sent; point the gimbal yourself (pre-flight shows WARN).

status() -> (ok, text): ok True = measured on target, False = measured OFF target or no reply,
None = cannot be measured (mavlink / none).
"""
import socket
import struct
import threading
import time

from pymavlink import mavutil

MAV = mavutil.mavlink

CMD_ATTITUDE = 0x0D      # -> yaw, pitch, roll, rates (int16, 0.1 deg)
CMD_SET_ANGLE = 0x0E     # yaw, pitch (int16, 0.1 deg)
CMD_MODE = 0x0C          # data 4 = follow mode
FOLLOW_MODE = 4


def crc16(data):
    """CRC-16/XMODEM, as in the SIYI SDK manual."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def siyi_frame(cmd, data=b"", seq=0):
    body = b"\x55\x66\x01" + struct.pack("<HHB", len(data), seq & 0xFFFF, cmd) + data
    return body + struct.pack("<H", crc16(body))


def make_gimbal(cfg, vehicle=None):
    if cfg.GIMBAL_CONTROL == "siyi":
        return SiyiGimbal(cfg.GIMBAL_IP, cfg.GIMBAL_PORT, cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_TOL_DEG,
                          yaw_tol_deg=getattr(cfg, "GIMBAL_YAW_TOL_DEG", None))
    if cfg.GIMBAL_CONTROL == "mavlink" and vehicle is not None:
        return MavlinkGimbal(vehicle, cfg.GIMBAL_PITCH_DEG)
    return NoGimbal(cfg.GIMBAL_CONTROL)


class SiyiGimbal:
    def __init__(self, ip, port, pitch_deg, tol_deg, rate_hz=4.0, yaw_tol_deg=None):
        self.addr, self.pitch_cmd, self.tol, self.period = (ip, port), pitch_deg, tol_deg, 1.0 / rate_hz
        self.yaw_tol = yaw_tol_deg if yaw_tol_deg is not None else tol_deg
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(min(0.25, self.period))
        self.att = None              # (t, yaw, pitch, roll) deg
        self.seq = 0
        self.run = True
        self.lock = threading.Lock()
        self._send(CMD_MODE, bytes([FOLLOW_MODE]))
        self._send_angle()
        threading.Thread(target=self._loop, daemon=True).start()

    def _send(self, cmd, data=b""):
        self.seq += 1
        try:
            self.sock.sendto(siyi_frame(cmd, data, self.seq), self.addr)
        except OSError:
            pass

    def _send_angle(self):
        self._send(CMD_SET_ANGLE, struct.pack("<hh", 0, int(round(self.pitch_cmd * 10))))
        self.t_sent = time.monotonic()

    def _loop(self):
        while self.run:
            self._send(CMD_ATTITUDE)
            try:
                r, _ = self.sock.recvfrom(256)
            except (socket.timeout, OSError):
                r = b""
            if len(r) >= 14 and r[:2] == b"\x55\x66" and r[7] == CMD_ATTITUDE:
                yaw, pitch, roll = struct.unpack("<hhh", r[8:14])
                with self.lock:
                    self.att = (time.monotonic(), yaw / 10.0, pitch / 10.0, roll / 10.0)
            ok, _ = self.status()
            if ok is False and time.monotonic() - self.t_sent > 1.0:
                self._send_angle()
            time.sleep(self.period)

    def set_pitch(self, pitch_deg):
        self.pitch_cmd = pitch_deg
        self._send_angle()

    def attitude(self):
        with self.lock:
            return self.att

    def status(self):
        a = self.attitude()
        if a is None:
            return False, f"no reply from the gimbal at {self.addr[0]}:{self.addr[1]}"
        t, yaw, pitch, roll = a
        age = time.monotonic() - t
        if age > 2.0:
            return False, f"gimbal silent for {age:.1f} s"
        ok = abs(pitch - self.pitch_cmd) <= self.tol and abs(yaw) <= self.yaw_tol
        return ok, (f"pitch {pitch:+.1f} yaw {yaw:+.1f} deg (want {self.pitch_cmd:+.0f} +-{self.tol:.0f} / "
                    f"0 +-{self.yaw_tol:.0f})")

    def wait_on_target(self, timeout=6.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.status()[0]:
                return True
            time.sleep(0.1)
        return False

    def tick(self):
        pass

    def close(self):
        self.run = False


class MavlinkGimbal:
    def __init__(self, vehicle, pitch_deg):
        self.veh, self.pitch_cmd, self.t_sent = vehicle, pitch_deg, 0.0
        self.tick()

    def tick(self):
        """Called from the main loop (the MAVLink connection is not thread-safe)."""
        if time.monotonic() - self.t_sent >= 2.0:
            self.t_sent = time.monotonic()
            self.veh.m.mav.command_long_send(self.veh.fc_sys, self.veh.fc_comp, MAV.MAV_CMD_DO_MOUNT_CONTROL, 0,
                                             self.pitch_cmd, 0, 0, 0, 0, 0, MAV.MAV_MOUNT_MODE_MAVLINK_TARGETING)

    def status(self):
        return None, f"pitch {self.pitch_cmd:+.0f} deg commanded via the FC (not read back -- check the picture)"

    def wait_on_target(self, timeout=6.0):
        return False

    def attitude(self):
        return None

    def close(self):
        pass


class NoGimbal:
    def __init__(self, mode):
        self.mode = mode

    def tick(self):
        pass

    def status(self):
        return None, "GIMBAL_CONTROL = 'none' -- make sure the camera points straight down"

    def wait_on_target(self, timeout=6.0):
        return False

    def attitude(self):
        return None

    def close(self):
        pass
