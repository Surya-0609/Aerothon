"""
geo_utils.py -- lat/lon <-> local metres, and small convex-polygon helpers.
 
Local frame: x = East (m), y = North (m), origin = HOME.
Polygons are numpy arrays of shape (N, 2), not closed (last != first).
"""
from __future__ import annotations
 
import math
 
import numpy as np
 
EARTH_R = 6378137.0
FT = 0.3048                      # metres per foot
 
 
class LocalFrame:
    """Flat-earth conversion around (lat0, lon0). Error < 1 cm over 100 m."""
 
    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self._k = math.cos(math.radians(lat0))
 
    def to_xy(self, lat, lon):
        return np.array([math.radians(lon - self.lon0) * EARTH_R * self._k,
                         math.radians(lat - self.lat0) * EARTH_R])
 
    def to_latlon(self, x, y):
        return (self.lat0 + math.degrees(y / EARTH_R),
                self.lon0 + math.degrees(x / (EARTH_R * self._k)))
 
 
class FieldFrame:
    """Your drawing's frame: metres, x = NORTH, y = WEST, origin = the field
    corner you measure from. HOME sits at home_xy in this frame.
    (North to the right and West up = the map turned 90 deg; a proper
    rotation, so shapes are not mirrored.)"""
 
    def __init__(self, home_lat, home_lon, home_xy):
        self.geo = LocalFrame(home_lat, home_lon)
        self.hx, self.hy = map(float, home_xy)
 
    def to_enu(self, x, y):
        """field (x North, y West) -> East/North metres from HOME"""
        return np.array([-(y - self.hy), x - self.hx])
 
    def from_enu(self, e, n):
        return np.array([n + self.hx, -e + self.hy])
 
    def view(self, pts):
        """Many ENU points -> field frame (for plots)."""
        p = np.asarray(pts, float).reshape(-1, 2)
        return np.stack([p[:, 1] + self.hx, -p[:, 0] + self.hy], 1)
 
    def to_latlon(self, x, y):
        return self.geo.to_latlon(*self.to_enu(x, y))
 
 
# ---------------------------------------------------------------------------
# polygons
# ---------------------------------------------------------------------------
def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
 
 
def ccw(p):
    p = np.asarray(p, float)
    return p if area(p) > 0 else p[::-1].copy()
 
 
def is_convex(p):
    p = ccw(p)
    d1 = np.roll(p, -1, 0) - p
    d2 = np.roll(d1, -1, 0)
    return bool(np.all(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] >= -1e-9))
 
 
def convex_hull(pts):
    pts = sorted(set(map(tuple, np.round(np.asarray(pts, float), 9))))
    if len(pts) < 3:
        return np.array(pts)
 
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
 
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])
 
 
def inset(p, d):
    """Shrink a convex polygon by d metres (mitred corners)."""
    p = ccw(p)
    n = len(p)
    lines = []
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        t = (b - a) / np.linalg.norm(b - a)
        lines.append((a + np.array([-t[1], t[0]]) * d, t))
    out = []
    for i in range(n):
        (p1, t1), (p2, t2) = lines[i - 1], lines[i]
        den = t1[0] * t2[1] - t1[1] * t2[0]
        if abs(den) < 1e-12:
            out.append(p2)
            continue
        s = ((p2 - p1)[0] * t2[1] - (p2 - p1)[1] * t2[0]) / den
        out.append(p1 + s * t1)
    out = np.array(out)
    if area(out) <= 0 or not is_convex(out):
        raise ValueError(f"shrinking the fence by {d} m leaves nothing -- buffer too big")
    return out
 
 
def grow_round(p, r, n=16):
    """Grow a convex polygon by r metres with rounded corners (convex result).
    Vertices are pushed out by r/cos(pi/n) so every edge is >= r away."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circ = np.stack([np.cos(ang), np.sin(ang)], 1) * (r / math.cos(math.pi / n))
    return convex_hull((np.asarray(p)[:, None, :] + circ[None]).reshape(-1, 2))
 
 
def clip_line(p0, d, poly):
    """Parameter range [t0, t1] of the line p0 + t*d inside a convex polygon,
    or None. (Cyrus-Beck)"""
    t0, t1 = -np.inf, np.inf
    poly = ccw(poly)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        nrm = np.array([-e[1], e[0]])            # inward normal
        num = float(np.dot(nrm, p0 - a))
        den = float(np.dot(nrm, d))
        if abs(den) < 1e-12:
            if num < 0:
                return None
            continue
        t = -num / den
        if den > 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return t0, t1
 
 
def segment_crosses(a, b, poly, eps=1e-3):
    """True if segment a-b passes through the inside of a convex polygon."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return point_inside(a, poly, eps)
    r = clip_line(a, d, poly)
    if r is None:
        return False
    return (min(r[1], 1.0) - max(r[0], 0.0)) * L > eps
 
 
def point_inside(p, poly, eps=0.0):
    """True if p is inside the convex polygon by more than eps metres."""
    poly = ccw(poly)
    e = np.roll(poly, -1, 0) - poly
    c = e[:, 0] * (p[1] - poly[:, 1]) - e[:, 1] * (p[0] - poly[:, 0])
    return bool(np.all(c / np.linalg.norm(e, axis=1) > eps))
 
 
def points_inside(P, poly):
    """Vectorised point_inside for many points (boundary counts as inside)."""
    poly = ccw(poly)
    e = np.roll(poly, -1, 0) - poly
    c = e[None, :, 0] * (P[:, None, 1] - poly[None, :, 1]) - \
        e[None, :, 1] * (P[:, None, 0] - poly[None, :, 0])
    return np.all(c >= -1e-9, axis=1)
 
 
def dist_to_polygon(p, poly):
    """Distance from p to a convex polygon (0 if inside)."""
    if point_inside(p, poly):
        return 0.0
    d = math.inf
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        d = min(d, float(np.linalg.norm(p - (a + t * (b - a)))))
    return d
 
 
def nearest_point_on_boundary(p, poly):
    best = None
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        c = a + t * (b - a)
        d = float(np.linalg.norm(p - c))
        if best is None or d < best[0]:
            best = (d, c)
    return best[1]
 
 
def square(center, side, rotation_deg=0.0):
    """Square polygon of given side length, rotated by rotation_deg (CCW)."""
    h = side / 2
    r = math.radians(rotation_deg)
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    return np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ R.T + np.asarray(center, float)
 