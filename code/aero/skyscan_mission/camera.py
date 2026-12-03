"""
camera.py  --  SIYI A8 mini model: calibration, undistortion, pixel -> ground (LOCAL metres),
ground footprint, lane spacing, a time-stamped pose buffer and a synthetic camera for tests.

Camera frame (OpenCV): x = image right, y = image down, z = out of the lens.
Body frame (FRD):      x = forward, y = right, z = down.
With the gimbal at pitch -90 deg: optical axis = body down, image up = body forward,
image right = body right.
"""
import bisect
import json
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np


# =====================================================================================
# Pose
# =====================================================================================
@dataclass
class Pose:
    t: float          # time (s, same clock as the frames)
    x: float          # LOCAL metres
    y: float
    z: float          # height above ground (m)
    roll: float       # rad, ArduPilot ATTITUDE (NED)
    pitch: float
    yaw: float        # rad, clockwise from North
    vx: float = 0.0   # LOCAL m/s
    vy: float = 0.0

    @property
    def xy(self):
        return np.array([self.x, self.y])

    @property
    def groundspeed(self):
        return math.hypot(self.vx, self.vy)


class PoseBuffer:
    """Keeps the last `span_s` seconds of poses; `at(t)` returns the pose closest to t."""

    def __init__(self, span_s=1.0):
        self.span = span_s
        self.t = []
        self.p = []

    def add(self, pose):
        self.t.append(pose.t)
        self.p.append(pose)
        while self.t and self.t[0] < pose.t - self.span:
            self.t.pop(0)
            self.p.pop(0)

    def at(self, t):
        if not self.t:
            return None
        i = bisect.bisect_left(self.t, t)
        cands = [k for k in (i - 1, i) if 0 <= k < len(self.t)]
        return self.p[min(cands, key=lambda k: abs(self.t[k] - t))]

    def latest(self):
        return self.p[-1] if self.p else None


# =====================================================================================
# Rotations
# =====================================================================================
def rot_ned_body(roll, pitch, yaw):
    """Body FRD -> NED (aerospace ZYX)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def rot_body_cam(gimbal_pitch_deg):
    """Camera (OpenCV) -> body FRD for a gimbal pitched by p (deg, -90 = straight down)."""
    p = math.radians(gimbal_pitch_deg)
    z_c = np.array([math.cos(p), 0.0, -math.sin(p)])    # optical axis
    x_c = np.array([0.0, 1.0, 0.0])                     # image right = body right
    y_c = np.cross(z_c, x_c)                            # image down
    return np.stack([x_c, y_c, z_c], axis=1)


# =====================================================================================
# Camera model
# =====================================================================================
class Camera:
    def __init__(self, K, dist, width, height, source=""):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.dist = np.asarray(dist, float).reshape(-1)
        self.w = int(width)
        self.h = int(height)
        self.source = source
        self.Kinv = np.linalg.inv(self.K)
        self._maps = None
        self._border = None

    # ---- loading ---------------------------------------------------------------------
    @classmethod
    def load(cls, calib_dir):
        """a8mini_calib.json first, then K.npy / dist.npy / img_size.npy."""
        jp = os.path.join(calib_dir, "a8mini_calib.json")
        if os.path.isfile(jp):
            with open(jp) as f:
                j = json.load(f)
            return cls(j["camera_matrix"], j["dist_coeffs"], j["image_width"], j["image_height"], source=jp)
        kp, dp, sp = (os.path.join(calib_dir, n) for n in ("K.npy", "dist.npy", "img_size.npy"))
        if all(os.path.isfile(p) for p in (kp, dp, sp)):
            w, h = np.load(sp).reshape(-1)[:2]
            return cls(np.load(kp), np.load(dp), w, h, source=calib_dir + " (npy)")
        raise FileNotFoundError(f"no camera calibration in {calib_dir!r} (need a8mini_calib.json or K/dist/img_size.npy)")

    def scaled(self, width, height):
        """Same lens at another stream resolution: scale K (pixel-centre convention),
        distortion coefficients are resolution independent."""
        sx, sy = width / self.w, height / self.h
        K = self.K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return Camera(K, self.dist, width, height, source=f"{self.source} scaled to {width}x{height}")

    @property
    def fx(self):
        return self.K[0, 0]

    @property
    def fy(self):
        return self.K[1, 1]

    # ---- footprint / lanes -----------------------------------------------------------
    def footprint_m(self, alt_m):
        """(across, along) ground size of the UNDISTORTED image for a nadir camera at alt_m."""
        return self.w / self.fx * alt_m, self.h / self.fy * alt_m

    def lane_spacing(self, alt_m, usable_fraction, qr_m, overlap):
        """Max lane spacing so every QR (fully) appears in the usable part of at least one frame:
        usable width minus the QR size, minus the sidelap."""
        across, along = self.footprint_m(alt_m)
        eff_across = across * usable_fraction - qr_m
        eff_along = along * usable_fraction - qr_m
        return eff_across * (1.0 - overlap), eff_across, eff_along

    # ---- undistortion ----------------------------------------------------------------
    def undistort(self, img):
        """Undistort to the same K (precomputed remap)."""
        if self._maps is None:
            self._maps = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (self.w, self.h), cv2.CV_16SC2)
            ones = np.full((self.h, self.w), 255, np.uint8)
            valid = cv2.remap(ones, self._maps[0], self._maps[1], cv2.INTER_NEAREST, borderValue=0)
            valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
            valid[:2, :] = valid[-2:, :] = 0
            valid[:, :2] = valid[:, -2:] = 0
            self._border = valid == 0
        return cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    def is_border(self, uv):
        """True for undistorted pixels on/near the edge of the valid image area."""
        if self._border is None:
            self.undistort(np.zeros((self.h, self.w), np.uint8))
        uv = np.asarray(uv)
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, self.w - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, self.h - 1)
        return self._border[v, u]

    # ---- projection ------------------------------------------------------------------
    def rays_cam(self, uv_undist):
        """Undistorted pixel coordinates -> camera-frame direction vectors."""
        uv = np.asarray(uv_undist, float).reshape(-1, 2)
        h = np.c_[uv, np.ones(len(uv))]
        return h @ self.Kinv.T

    @staticmethod
    def rot_local_cam(pose, frame, gimbal_pitch_deg, stabilized):
        """Camera -> LOCAL rotation for a pose (yaw always; roll/pitch only if not stabilized)."""
        roll, pitch = (0.0, 0.0) if stabilized else (pose.roll, pose.pitch)
        return frame.M_local_ned @ rot_ned_body(roll, pitch, pose.yaw) @ rot_body_cam(gimbal_pitch_deg)

    def pixels_to_ground(self, uv_undist, pose, frame, gimbal_pitch_deg=-90.0, stabilized=True):
        """Undistorted pixels -> LOCAL ground points (flat ground at z = 0).
        Returns (N, 2) points and a validity mask (ray must point down)."""
        R = self.rot_local_cam(pose, frame, gimbal_pitch_deg, stabilized)
        d = self.rays_cam(uv_undist) @ R.T
        ok = d[:, 2] < -1e-6
        t = np.where(ok, -pose.z / np.where(ok, d[:, 2], -1.0), 0.0)
        g = np.c_[pose.x + t * d[:, 0], pose.y + t * d[:, 1]]
        return g, ok

    def ground_footprint(self, pose, frame, gimbal_pitch_deg=-90.0, stabilized=True, fraction=1.0):
        """Ground quadrilateral seen by the (central `fraction` of the) undistorted image."""
        cx, cy = (self.w - 1) / 2.0, (self.h - 1) / 2.0
        hw, hh = fraction * self.w / 2.0, fraction * self.h / 2.0
        uv = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
        g, ok = self.pixels_to_ground(uv, pose, frame, gimbal_pitch_deg, stabilized)
        return g if ok.all() else None

    def ground_to_pixels(self, pts_local, pose, frame, gimbal_pitch_deg=-90.0, stabilized=True, distorted=False):
        """LOCAL ground points -> pixels (undistorted, or with lens distortion)."""
        R = self.rot_local_cam(pose, frame, gimbal_pitch_deg, stabilized)
        P = np.c_[np.asarray(pts_local, float).reshape(-1, 2), np.zeros(len(pts_local))]
        Pc = (P - np.array([pose.x, pose.y, pose.z])) @ R          # LOCAL -> camera (R orthonormal)
        if distorted:
            uv, _ = cv2.projectPoints(Pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
            return uv.reshape(-1, 2)
        uvw = Pc @ self.K.T
        return uvw[:, :2] / uvw[:, 2:3]


# =====================================================================================
# Synthetic camera (tests / --sim-camera): renders the DISTORTED image a real lens would give
# =====================================================================================
class SyntheticCamera:
    """Top-down renderer. The scene is a procedural ground texture plus analytic squares.
    For every distorted pixel the undistorted ray is precomputed once (cv2.undistortPoints),
    so a frame costs one matrix product + lookups."""

    TEX_RES_M = 0.05

    def __init__(self, cam, frame, red_zones, red_size_m, border_m, gimbal_pitch_deg=-90.0, stabilized=True,
                 distractors=(), qr_points=(), qr_size_m=1.0, seed=1, red_bgr=(0, 0, 255), extent=(-40, 80, -30, 60)):
        self.cam, self.frame = cam, frame
        self.gp, self.stab = gimbal_pitch_deg, stabilized
        self.size, self.border = red_size_m, border_m
        self.red_bgr = np.array(red_bgr, np.uint8)
        self.zones = [(np.array([z["x"], z["y"]], float), math.radians(z.get("rotation_deg", 0.0))) for z in red_zones]
        u, v = np.meshgrid(np.arange(cam.w, dtype=np.float32), np.arange(cam.h, dtype=np.float32))
        pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, cam.K, cam.dist).reshape(-1, 2)
        self.rays_c = np.c_[und, np.ones(len(und))].astype(np.float32)
        # ground texture: grass/soil noise, QR codes, red distractors
        rng = np.random.default_rng(seed)
        x0, x1, y0, y1 = extent
        self.ext = extent
        nx, ny = int((x1 - x0) / self.TEX_RES_M), int((y1 - y0) / self.TEX_RES_M)
        base = rng.normal(0, 1, (ny // 8 + 1, nx // 8 + 1)).astype(np.float32)
        base = cv2.resize(base, (nx, ny), interpolation=cv2.INTER_CUBIC)
        fine = rng.normal(0, 1, (ny, nx)).astype(np.float32)
        g = np.clip(110 + 25 * base + 10 * fine, 40, 200)
        tex = np.stack([g * 0.45, g * 0.85, g * 0.55], axis=-1)       # BGR: greenish-brown
        self.tex = np.clip(tex, 0, 255).astype(np.uint8)
        for (qx, qy) in qr_points:
            self._paint_rect(qx, qy, qr_size_m, qr_size_m, 0.0, (255, 255, 255))
            self._paint_rect(qx, qy, qr_size_m * 0.6, qr_size_m * 0.6, 0.0, (20, 20, 20))
        for d in distractors:
            self._paint_rect(d["x"], d["y"], d["w"], d["h"], math.radians(d.get("rotation_deg", 0.0)),
                             d.get("bgr", (0, 0, 230)))
        self.glare = []          # list of (t0, t1, x, y, radius_m): white-out patches on the ground

    def _paint_rect(self, cx, cy, w, h, rot, bgr):
        x0, _, y0, _ = self.ext
        r = self.TEX_RES_M
        corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        c, s = math.cos(rot), math.sin(rot)
        corners = corners @ np.array([[c, -s], [s, c]]).T + [cx, cy]
        px = np.round((corners - [x0, y0]) / r).astype(np.int32)
        cv2.fillConvexPoly(self.tex, px, tuple(int(v) for v in bgr))

    def render(self, pose, t=None, noise=4.0, rng=None):
        R = Camera.rot_local_cam(pose, self.frame, self.gp, self.stab).astype(np.float32)
        d = self.rays_c @ R.T
        dz = np.minimum(d[:, 2], -1e-6)
        tt = -np.float32(pose.z) / dz
        gx = (np.float32(pose.x) + tt * d[:, 0]).reshape(self.cam.h, self.cam.w)
        gy = (np.float32(pose.y) + tt * d[:, 1]).reshape(self.cam.h, self.cam.w)
        x0, _, y0, _ = self.ext
        img = cv2.remap(self.tex, ((gx - x0) / self.TEX_RES_M).astype(np.float32),
                        ((gy - y0) / self.TEX_RES_M).astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        hb = self.size / 2 + self.border
        for (c, rot) in self.zones:
            dx, dy = gx - np.float32(c[0]), gy - np.float32(c[1])
            if min(np.abs(dx).min(), np.abs(dy).min()) > 2 * hb:
                continue
            cr, sr = np.float32(math.cos(rot)), np.float32(math.sin(rot))
            a = np.abs(dx * cr + dy * sr)
            b = np.abs(-dx * sr + dy * cr)
            img[(a <= hb) & (b <= hb)] = (235, 235, 235)
            img[(a <= self.size / 2) & (b <= self.size / 2)] = self.red_bgr
        if t is not None:
            for (t0, t1, x, y, rad) in self.glare:
                if t0 <= t <= t1:
                    img[(gx - x) ** 2 + (gy - y) ** 2 <= rad ** 2] = (250, 250, 250)
        if noise > 0:
            if not hasattr(self, "_noise"):
                g = np.random.default_rng(3)
                self._noise = [g.normal(0, noise, img.shape).astype(np.int16) for _ in range(4)]
                self._ni = 0
            self._ni = (self._ni + 1) % len(self._noise)
            img = np.clip(img.astype(np.int16) + self._noise[self._ni], 0, 255).astype(np.uint8)
        return img
