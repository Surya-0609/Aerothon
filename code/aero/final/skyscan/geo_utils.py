"""
geo_utils.py  --  coordinate frames and polygon helpers (numpy only, no shapely).

Frames
  LOCAL  x = metres along FIELD_X_HEADING_DEG (North by default), y = 90 deg LEFT of x (West),
         z = up. Origin = one field corner. HOME sits at HOME_LOCAL_M.
  ENU    east, north, up, metres from HOME.
  NED    north, east, down (MAVLink / ArduPilot), metres or m/s.
  LATLON degrees, small-area equirectangular projection around HOME (error << 1 cm over 100 m).

Polygons are (N, 2) float arrays. Convex polygons are kept counter-clockwise (CCW).
"""
import heapq
import math

import numpy as np

R_EARTH_M = 6378137.0
EPS = 1e-9


# =====================================================================================
# Frames
# =====================================================================================
class FieldFrame:
    def __init__(self, home_lat, home_lon, home_local_m, x_heading_deg):
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)
        self.home_local = np.asarray(home_local_m, float)
        h = math.radians(x_heading_deg)
        self.xhat_en = np.array([math.sin(h), math.cos(h)])     # LOCAL x axis in (east, north)
        self.yhat_en = np.array([-math.cos(h), math.sin(h)])    # LOCAL y axis = 90 deg left of x
        # rows: LOCAL (x, y, z_up) from NED (n, e, d)
        self.M_local_ned = np.array([[self.xhat_en[1], self.xhat_en[0], 0.0],
                                     [self.yhat_en[1], self.yhat_en[0], 0.0],
                                     [0.0, 0.0, -1.0]])

    # ---- LOCAL <-> ENU ---------------------------------------------------------------
    def local_to_en(self, p):
        d = np.asarray(p, float) - self.home_local
        return d[..., 0:1] * self.xhat_en + d[..., 1:2] * self.yhat_en

    def en_to_local(self, en):
        en = np.asarray(en, float)
        return self.home_local + np.stack([en @ self.xhat_en, en @ self.yhat_en], axis=-1)

    # ---- ENU <-> LATLON --------------------------------------------------------------
    def en_to_latlon(self, en):
        en = np.asarray(en, float)
        lat = self.home_lat + np.degrees(en[..., 1] / R_EARTH_M)
        lon = self.home_lon + np.degrees(en[..., 0] / (R_EARTH_M * math.cos(math.radians(self.home_lat))))
        return np.stack([lat, lon], axis=-1)

    def latlon_to_en(self, ll):
        ll = np.asarray(ll, float)
        n = np.radians(ll[..., 0] - self.home_lat) * R_EARTH_M
        e = np.radians(ll[..., 1] - self.home_lon) * R_EARTH_M * math.cos(math.radians(self.home_lat))
        return np.stack([e, n], axis=-1)

    def local_to_latlon(self, p):
        return self.en_to_latlon(self.local_to_en(p))

    def latlon_to_local(self, ll):
        return self.en_to_local(self.latlon_to_en(ll))

    # ---- vectors ---------------------------------------------------------------------
    def local_vec_to_ned(self, v):
        """LOCAL horizontal vector (x, y) -> (north, east)."""
        v = np.asarray(v, float)
        en = v[..., 0:1] * self.xhat_en + v[..., 1:2] * self.yhat_en
        return np.stack([en[..., 1], en[..., 0]], axis=-1)

    def ned_vec_to_local(self, ne):
        ne = np.asarray(ne, float)
        en = np.stack([ne[..., 1], ne[..., 0]], axis=-1)
        return np.stack([en @ self.xhat_en, en @ self.yhat_en], axis=-1)

    def heading_deg(self, v_local):
        """Compass heading (deg, clockwise from North) of a LOCAL direction."""
        n, e = self.local_vec_to_ned(v_local)
        return math.degrees(math.atan2(e, n)) % 360.0

    def local_dir_from_heading(self, heading_deg):
        h = math.radians(heading_deg)
        return self.ned_vec_to_local([math.cos(h), math.sin(h)])


# =====================================================================================
# Small vector helpers
# =====================================================================================
def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > EPS else v * 0.0


def right_of(d):
    """Unit vector 90 deg to the RIGHT of direction d (LOCAL frame is z-up, right-handed)."""
    return np.array([d[1], -d[0]], float)


def left_of(d):
    return np.array([-d[1], d[0]], float)


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def rot2(theta_rad):
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s], [s, c]])


class LegFrame:
    """Coordinates along a line: s = along `d` from `origin`, c = along the lateral axis `n`."""

    def __init__(self, origin, d, n):
        self.o = np.asarray(origin, float)
        self.d = unit(d)
        self.n = unit(n)

    def to_sc(self, p):
        q = np.asarray(p, float) - self.o
        return np.stack([q @ self.d, q @ self.n], axis=-1)

    def to_local(self, s, c):
        return self.o + np.multiply.outer(s, self.d) + np.multiply.outer(c, self.n) if np.ndim(s) \
            else self.o + s * self.d + c * self.n


# =====================================================================================
# Polygons
# =====================================================================================
def signed_area(poly):
    p = np.asarray(poly, float)
    return 0.5 * float(np.sum(cross2(p, np.roll(p, -1, axis=0))))


def area(poly):
    return abs(signed_area(poly))


def ensure_ccw(poly):
    p = np.asarray(poly, float)
    return p[::-1].copy() if signed_area(p) < 0 else p.copy()


def centroid(poly):
    p = np.asarray(poly, float)
    a = signed_area(p)
    if abs(a) < EPS:
        return p.mean(axis=0)
    q = np.roll(p, -1, axis=0)
    c = cross2(p, q)
    return np.array([np.sum((p[:, 0] + q[:, 0]) * c), np.sum((p[:, 1] + q[:, 1]) * c)]) / (6.0 * a)


def is_convex(poly, tol=1e-7):
    p = ensure_ccw(poly)
    if len(p) < 3:
        return False
    e = np.roll(p, -1, axis=0) - p
    turns = cross2(e, np.roll(e, -1, axis=0))
    return bool(np.all(turns >= -tol * np.max(np.abs(e)) ** 2))


def remove_duplicate_points(poly, tol=1e-6):
    out = []
    for q in np.asarray(poly, float):
        if not out or np.linalg.norm(q - out[-1]) > tol:
            out.append(q)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= tol:
        out.pop()
    return np.array(out)


def convex_hull(points):
    """Andrew monotone chain, CCW, no collinear points."""
    pts = sorted(set(map(tuple, np.round(np.asarray(points, float).reshape(-1, 2), 9))))
    if len(pts) <= 2:
        return np.array(pts, float)

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1], float)


def point_in_convex(poly, p, tol=0.0):
    """True if p is inside (or within tol of) CCW convex polygon. Works on (M, 2) arrays too."""
    poly = np.asarray(poly, float)
    p = np.asarray(p, float)
    e = np.roll(poly, -1, axis=0) - poly
    ln = np.linalg.norm(e, axis=1)
    rel = p[..., None, :] - poly                       # (..., N, 2)
    dist_inside = cross2(e, rel) / ln                   # > 0 inside for CCW
    return np.all(dist_inside >= -tol, axis=-1)


def signed_distance_convex(poly, p):
    """Negative inside (distance to the boundary), positive outside (true Euclidean distance)."""
    poly = np.asarray(poly, float)
    p = np.asarray(p, float)
    d = dist_point_to_boundary(poly, p)
    return np.where(point_in_convex(poly, p), -d, d)


def dist_point_segment(p, a, b):
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip(((p - a) @ ab) / L2, 0.0, 1.0) if L2 > EPS else np.zeros(p.shape[:-1])
    proj = a + np.multiply.outer(t, ab) if np.ndim(t) else a + t * ab
    return np.linalg.norm(p - proj, axis=-1)


def dist_point_to_boundary(poly, p):
    poly = np.asarray(poly, float)
    q = np.roll(poly, -1, axis=0)
    return np.min(np.stack([dist_point_segment(p, a, b) for a, b in zip(poly, q)], axis=-1), axis=-1)


def segments_intersect(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def dist_segment_segment(a, b, c, d):
    if segments_intersect(a, b, c, d):
        return 0.0
    return float(min(dist_point_segment(a, c, d), dist_point_segment(b, c, d),
                     dist_point_segment(c, a, b), dist_point_segment(d, a, b)))


def dist_segment_polygon(a, b, poly):
    """0 if the segment touches/enters the convex polygon, else the minimum distance."""
    if clip_segment_convex(a, b, poly) is not None or point_in_convex(poly, a) or point_in_convex(poly, b):
        return 0.0
    q = np.roll(poly, -1, axis=0)
    return min(dist_segment_segment(a, b, c, d) for c, d in zip(poly, q))


def dist_polyline_polygon(path, poly):
    path = np.asarray(path, float)
    if len(path) == 1:
        return float(max(0.0, signed_distance_convex(poly, path[0])))
    return min(dist_segment_polygon(path[i], path[i + 1], poly) for i in range(len(path) - 1))


def clip_segment_convex(a, b, poly, eps=1e-9):
    """Cyrus-Beck: parameter interval (t0, t1) of segment a->b strictly inside the CCW convex
    polygon, or None. Touching the boundary only (zero-length) returns None."""
    a = np.asarray(a, float)
    d = np.asarray(b, float) - a
    poly = np.asarray(poly, float)
    t0, t1 = 0.0, 1.0
    for i in range(len(poly)):
        p0, p1 = poly[i], poly[(i + 1) % len(poly)]
        e = p1 - p0
        # inside: cross(e, x - p0) > 0
        num = e[0] * (a[1] - p0[1]) - e[1] * (a[0] - p0[0])
        den = e[0] * d[1] - e[1] * d[0]
        if abs(den) < eps:
            if num <= eps:
                return None
            continue
        t = -num / den
        if den > 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t1 - t0 <= 1e-7:
            return None
    return (t0, t1)


def clip_line_convex(p, d, poly):
    """Infinite line p + t*d against convex polygon -> (tmin, tmax) or None."""
    p = np.asarray(p, float)
    d = unit(d)
    big = 1e4
    r = clip_segment_convex(p - big * d, p + big * d, poly)
    if r is None:
        return None
    return (-big + 2 * big * r[0], -big + 2 * big * r[1])


def clip_polygon_halfplane(poly, n, c0):
    """Keep the part of the polygon where (x . n) >= c0  (Sutherland-Hodgman, one plane)."""
    poly = np.asarray(poly, float)
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = P @ n - c0, Q @ n - c0
        if fp >= 0:
            out.append(P)
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            out.append(P + t * (Q - P))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def inset_convex(poly, d):
    """Move every edge of a CCW convex polygon inward by d (> 0) and re-intersect.
    Returns an empty array if the polygon vanishes."""
    poly = ensure_ccw(poly)
    lines = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        t = unit(b - a)
        nin = left_of(t)                  # inward normal for CCW
        lines.append((a + d * nin, t))
    out = []
    for i in range(len(lines)):
        (p1, t1), (p2, t2) = lines[i - 1], lines[i]
        den = cross2(t1, t2)
        if abs(den) < EPS:
            out.append(p2)
            continue
        s = cross2(p2 - p1, t2) / den
        out.append(p1 + s * t1)
    out = np.array(out)
    # the result is valid only if every new vertex is inside all shifted half-planes
    for (p, t) in lines:
        if np.any(cross2(t, out - p) < -1e-6):
            return np.zeros((0, 2))
    out = remove_duplicate_points(out)
    if len(out) < 3 or signed_area(out) <= EPS:
        return np.zeros((0, 2))
    return out


def expand_convex(poly, r, arc_step_deg=22.5):
    """Minkowski sum of a convex polygon and a disc of radius r, as a polygon that CONTAINS the
    exact rounded shape (arc vertices are pushed out so the chords stay outside the arc)."""
    poly = ensure_ccw(poly)
    if r <= 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        prev, cur, nxt = poly[i - 1], poly[i], poly[(i + 1) % n]
        n1 = right_of(unit(cur - prev))       # outward normal of the incoming edge (CCW)
        n2 = right_of(unit(nxt - cur))        # outward normal of the outgoing edge
        a1, a2 = math.atan2(n1[1], n1[0]), math.atan2(n2[1], n2[0])
        da = (a2 - a1) % (2 * math.pi)
        if da > math.pi:                      # should not happen for convex input
            da = 0.0
        steps = max(1, int(math.ceil(math.degrees(da) / arc_step_deg)))
        rr = r / math.cos(da / steps / 2.0)   # circumscribed so chords lie outside the true arc
        out.append(cur + r * n1)
        for k in range(steps):
            a = a1 + (k + 0.5) * da / steps
            out.append(cur + rr * np.array([math.cos(a), math.sin(a)]))
        out.append(cur + r * n2)
    return convex_hull(np.array(out))


def square_polygon(center, side, rotation_rad=0.0):
    h = side / 2.0
    corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    return ensure_ccw(corners @ rot2(rotation_rad).T + np.asarray(center, float))


def min_area_rect(poly):
    """Minimum-area bounding rectangle of a convex polygon via its edge directions.
    Returns (angle_rad of the first side, (len_a, len_b), corners CCW)."""
    hull = convex_hull(poly)
    best = None
    for i in range(len(hull)):
        e = unit(hull[(i + 1) % len(hull)] - hull[i])
        nrm = left_of(e)
        a = hull @ e
        b = hull @ nrm
        ar = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or ar < best[0]:
            best = (ar, e, nrm, a.min(), a.max(), b.min(), b.max())
    _, e, nrm, a0, a1, b0, b1 = best
    corners = np.array([a0 * e + b0 * nrm, a1 * e + b0 * nrm, a1 * e + b1 * nrm, a0 * e + b1 * nrm])
    return math.atan2(e[1], e[0]), (a1 - a0, b1 - b0), corners


def sample_polyline(path, step):
    path = np.asarray(path, float)
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        L = np.linalg.norm(b - a)
        k = max(1, int(math.ceil(L / step)))
        for j in range(1, k + 1):
            out.append(a + (b - a) * j / k)
    return np.array(out)


def polyline_length(path):
    path = np.asarray(path, float)
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0


# =====================================================================================
# Routing: shortest path inside a convex region around convex obstacles (visibility graph)
# =====================================================================================
def route_around(p_from, p_to, region, obstacles, clearance=0.5):
    """Shortest polyline from p_from to p_to that stays inside the convex `region` and does not
    enter any convex obstacle. Graph nodes are the obstacle corners pushed out by `clearance`.
    Returns an (N, 2) array (including both ends) or None if unreachable."""
    p_from, p_to = np.asarray(p_from, float), np.asarray(p_to, float)
    obstacles = [ensure_ccw(o) for o in obstacles if len(o) >= 3]
    for o in obstacles:
        if point_in_convex(o, p_to, tol=-1e-6):
            return None

    def free(a, b):
        return all(clip_segment_convex(a, b, o) is None for o in obstacles)

    nodes = [p_from, p_to]
    for o in obstacles:
        for v in expand_convex(o, clearance, arc_step_deg=45.0):
            if point_in_convex(region, v, tol=1e-6) and not any(point_in_convex(q, v, tol=-1e-6) for q in obstacles):
                nodes.append(v)
    nodes = np.array(nodes)
    n = len(nodes)
    dist = [math.inf] * n
    prev = [-1] * n
    dist[0] = 0.0
    pq = [(0.0, 0)]
    done = [False] * n
    while pq:
        d0, i = heapq.heappop(pq)
        if done[i]:
            continue
        done[i] = True
        if i == 1:
            break
        for j in range(n):
            if done[j] or j == i:
                continue
            if not free(nodes[i], nodes[j]):
                continue
            nd = d0 + float(np.linalg.norm(nodes[j] - nodes[i]))
            if nd < dist[j] - 1e-9:
                dist[j] = nd
                prev[j] = i
                heapq.heappush(pq, (nd, j))
    if not math.isfinite(dist[1]):
        return None
    path, k = [], 1
    while k != -1:
        path.append(nodes[k])
        k = prev[k]
    return np.array(path[::-1])
