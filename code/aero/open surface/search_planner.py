"""
Delivery-zone search planner -- SAE AeroTHON 2026, Team VaanYukthi
=================================================================

Zigzag (boustrophedon) coverage of the delivery area inside the organiser
geofence, with restricted (red) zone avoidance, resume-after-interrupt, and
camera-detection georeferencing.

Pure Python + NumPy (no shapely needed), so it runs on the offboard laptop
without extra dependencies.

Frames
------
* Geo:   WGS-84 lat/lon (what the organisers give you, what MAVLink takes).
* ENU:   local metres, x = East, y = North, origin = first fence vertex.
* Lane:  ENU rotated so that +x runs along the sweep lanes (parallel to the
         longest fence edge) and +y runs across them. Used internally only.

Design choices (see analysis in chat / project doc)
-----------------------------------------------------
* Lanes run along the LONG side (fewer turns).
* Yaw is held constant for the whole sweep (lane heading); alternate lanes
  are flown "backwards". With a nadir gimbal this keeps the image footprint
  orientation fixed, removes yaw manoeuvres and keeps georeferencing simple.
* Lane spacing is computed from the camera footprint at search altitude,
  minus QR size, minus an overlap margin. Lanes are pulled in from the fence
  only as far as needed for the camera to still see the fence line.
* Red zones are handled as MAP OBSTACLES, not as image-left/right reflexes:
  every accepted detection is projected to the ground into a RedZoneMap
  (occupancy grid, multi-frame confirmation), and the remaining path is
  re-planned around the buffered zones (shortest detour that stays inside
  the inset geofence). The image left/right rule in the report falls out of
  this automatically, including "fence blocks this side -> use the other".
* Progress along each lane is recorded, so after a bypass or a QR
  verification excursion the sweep resumes exactly where it left off.

Limits: the geofence must be convex (a rectangle, or any convex polygon).
Red zones are treated as convex (the convex hull of what was observed),
which is conservative.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EARTH_R = 6378137.0


# ---------------------------------------------------------------------------
# Geo <-> local
# ---------------------------------------------------------------------------
class LocalFrame:
    """Flat-earth lat/lon <-> ENU. Error < 1 cm over a 100 m field."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self._k = math.cos(math.radians(lat0))

    def to_enu(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        e = np.radians(lon - self.lon0) * EARTH_R * self._k
        n = np.radians(lat - self.lat0) * EARTH_R
        return np.stack([e, n], axis=-1)

    def to_geo(self, xy):
        xy = np.asarray(xy, float)
        lat = self.lat0 + np.degrees(xy[..., 1] / EARTH_R)
        lon = self.lon0 + np.degrees(xy[..., 0] / (EARTH_R * self._k))
        return np.stack([lat, lon], axis=-1)


# ---------------------------------------------------------------------------
# Convex geometry helpers (CCW polygons, (N,2) arrays, not closed)
# ---------------------------------------------------------------------------
def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ccw(p):
    p = np.asarray(p, float)
    return p if poly_area(p) > 0 else p[::-1].copy()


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


def is_convex(p):
    p = ccw(p)
    d1 = np.roll(p, -1, 0) - p
    d2 = np.roll(d1, -1, 0)
    return bool(np.all(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] >= -1e-9))


def inset_convex(p, d):
    """Shrink a convex CCW polygon by distance d (negative d grows it, mitred)."""
    p = ccw(p)
    n = len(p)
    lines = []
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        t = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-t[1], t[0]])  # inward normal for CCW
        lines.append((a + nrm * d, t))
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
    if poly_area(out) <= 0 or not is_convex(out):
        raise ValueError(f"inset of {d} m collapses the polygon")
    return out


def buffer_convex(p, r, n=16):
    """Round outward buffer (Minkowski sum with a circle), as a convex hull."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circ = np.stack([np.cos(ang), np.sin(ang)], 1) * (r / math.cos(math.pi / n))
    return convex_hull((np.asarray(p)[:, None, :] + circ[None]).reshape(-1, 2))


def clip_line(p0, d, poly):
    """Cyrus-Beck: parameter interval [t0,t1] of p0 + t*d inside convex poly."""
    t0, t1 = -np.inf, np.inf
    poly = ccw(poly)
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        nrm = np.array([-e[1], e[0]])  # inward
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


def segment_hits(a, b, poly, eps=1e-3):
    """True if segment a-b passes through the interior of convex poly."""
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return point_inside(a, poly, eps)
    r = clip_line(a, d, poly)
    if r is None:
        return False
    t0, t1 = max(r[0], 0.0), min(r[1], 1.0)
    return (t1 - t0) * L > eps


def point_inside(p, poly, eps=0.0):
    poly = ccw(poly)
    a = poly
    b = np.roll(poly, -1, 0)
    e = b - a
    c = e[:, 0] * (p[1] - a[:, 1]) - e[:, 1] * (p[0] - a[:, 0])
    return bool(np.all(c / np.linalg.norm(e, axis=1) > eps))


def convex_overlap(p, q):
    """Separating-axis test for two convex polygons."""
    for poly in (p, q):
        e = np.roll(poly, -1, 0) - poly
        for nx, ny in np.stack([-e[:, 1], e[:, 0]], 1):
            a = p @ (nx, ny)
            b = q @ (nx, ny)
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def merge_close(polys, dist):
    """Merge convex polygons that come within `dist` of each other (convex hull
    of the group). Noise splinters next to a zone join it; two zones too close
    to fly between become one obstacle."""
    polys = [ccw(p) for p in polys if len(p) >= 3]
    grown = [buffer_convex(p, dist / 2, n=8) for p in polys]
    changed = True
    while changed:
        changed = False
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                if convex_overlap(grown[i], grown[j]):
                    polys[i] = convex_hull(np.vstack([polys[i], polys[j]]))
                    grown[i] = buffer_convex(polys[i], dist / 2, n=8)
                    del polys[j], grown[j]
                    changed = True
                    break
            if changed:
                break
    return polys


def subtract_intervals(ivs, cut):
    out = []
    c0, c1 = cut
    for a, b in ivs:
        if c1 <= a or c0 >= b:
            out.append((a, b))
            continue
        if c0 > a:
            out.append((a, c0))
        if c1 < b:
            out.append((c1, b))
    return out


def merge_intervals(ivs):
    ivs = sorted(ivs)
    out = []
    for a, b in ivs:
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class CameraModel:
    # SIYI A8 mini: 81 deg horizontal FOV (spec). Vertical FOV depends on the
    # stream aspect ratio -- 51 deg assumes a 16:9 stream. CALIBRATE THIS.
    hfov_deg: float = 81.0
    vfov_deg: float = 51.0
    img_w: int = 1280
    img_h: int = 720
    usable_frac: float = 0.85   # ignore the outer image edge (distortion, roll)

    def footprint(self, alt):
        """(across, along) ground footprint in metres for a nadir camera."""
        return (2 * alt * math.tan(math.radians(self.hfov_deg / 2)),
                2 * alt * math.tan(math.radians(self.vfov_deg / 2)))

    def gsd_cm(self, alt):
        return 100 * self.footprint(alt)[0] / self.img_w


@dataclass
class SearchParams:
    alt: float = 10.0               # search altitude AGL (report: ~10 m)
    fence_buffer: float = 3.0       # stay this far inside the organiser fence
    redzone_buffer: float = 3.0     # keep-out distance around a red zone
    overlap: float = 0.25           # sidelap between adjacent swaths
    qr_size: float = 0.5            # metres -- CONFIRM WITH RULEBOOK
    edge_margin: float = 1.0        # camera must see this far past the fence
    route_margin: float = 0.4       # detours run this much outside the buffer
    speed: float = 2.0              # sweep ground speed, m/s
    turn_penalty_s: float = 2.0     # settle time at each corner
    min_segment: float = 0.5        # drop sweep pieces shorter than this


@dataclass
class Waypoint:
    xy: np.ndarray                  # ENU metres
    kind: str                       # 'SWEEP_START' | 'SWEEP_END' | 'TRANSIT'
    lane: int = -1
    alt: float = 10.0
    yaw_deg: float = 0.0            # NED yaw (0 = North, clockwise)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class SearchPlanner:
    def __init__(self, fence_enu, params: SearchParams = SearchParams(),
                 cam: CameraModel = CameraModel()):
        fence = ccw(np.asarray(fence_enu, float))
        if not is_convex(fence):
            raise ValueError("geofence must be convex; split it into convex parts")
        self.p, self.cam = params, cam
        self.fence = fence

        # Lane direction = longest fence edge
        e = np.roll(fence, -1, 0) - fence
        i = int(np.argmax(np.linalg.norm(e, axis=1)))
        self.theta = math.atan2(e[i, 1], e[i, 0])
        c, s = math.cos(self.theta), math.sin(self.theta)
        self._R = np.array([[c, s], [-s, c]])         # ENU -> lane
        self.origin = fence[i].copy()
        self.fence_l = self.to_lane(fence)
        self.safe_l = inset_convex(self.fence_l, params.fence_buffer)

        across, along = cam.footprint(params.alt)
        self.half_across = (across * cam.usable_frac - params.qr_size) / 2
        self.half_along = (along * cam.usable_frac - params.qr_size) / 2
        self.lane_ys = self._lane_positions()
        self.warnings: list[str] = []

        self.redzones_l: list[np.ndarray] = []        # raw, lane frame
        self.swept: dict[int, list] = {k: [] for k in range(len(self.lane_ys))}
        self.unreachable: list = []
        self.lane_dir: dict[int, int] = {}
        self.lane_order: list[int] = []
        self.wps: list[Waypoint] = []
        self.idx = 0
        self.last_zone_id = -1

    # -- frames -------------------------------------------------------------
    def to_lane(self, xy):
        return (np.asarray(xy, float) - self.origin) @ self._R.T

    def to_enu(self, xy_l):
        return np.asarray(xy_l, float) @ self._R + self.origin

    @property
    def yaw_deg(self):
        """NED yaw that points the nose (and image top) along +lane x."""
        return (90.0 - math.degrees(self.theta)) % 360.0

    # -- lane layout ----------------------------------------------------------
    def _lane_positions(self):
        ymin, ymax = self.fence_l[:, 1].min(), self.fence_l[:, 1].max()
        W = ymax - ymin
        b, h, m = self.p.fence_buffer, self.half_across, self.p.edge_margin
        inset = max(b, min(h - m, W / 2))
        if inset > h:
            print(f"WARNING: fence buffer {b} m > half swath {h:.1f} m; "
                  f"a {inset - h:.1f} m strip along the fence is not seen")
        y0, y1 = ymin + inset, ymax - inset
        spacing = 2 * h * (1 - self.p.overlap)
        n = 1 if y1 - y0 < 1e-6 else math.ceil((y1 - y0) / spacing) + 1
        return np.linspace(y0, y1, n) if n > 1 else np.array([(y0 + y1) / 2])

    def lane_spacing(self):
        return float(np.diff(self.lane_ys)[0]) if len(self.lane_ys) > 1 else 0.0

    # -- obstacles ------------------------------------------------------------
    def _keepout(self, extra=0.0):
        return [buffer_convex(z, self.p.redzone_buffer + extra) for z in self.redzones_l]

    def _threat(self, ko, pos_enu=None):
        """'NOW' if the active leg enters keep-out ko, 'LATER' if a later leg
        does, None if the remaining plan is clear."""
        if self.idx >= len(self.wps):
            return None
        pts = [self.to_lane(w.xy) for w in self.wps[self.idx:]]
        here = self.to_lane(pos_enu) if pos_enu is not None else \
            self.to_lane(self.wps[max(self.idx - 1, 0)].xy)
        if point_inside(here, ko):
            return "LATER"          # already inside (zone grew around us): replan = escape
        if segment_hits(here, pts[0], ko):
            return "NOW"
        if any(segment_hits(a, b, ko) for a, b in zip(pts, pts[1:])):
            return "LATER"
        return None

    def set_red_zones(self, polys_enu, pos_enu=None) -> Optional[str]:
        """Replace the red-zone set with the current map estimate
        (RedZoneMap.zones()). Returns
          'NOW'   -> the leg being flown now enters a keep-out: hold, then replan()
          'LATER' -> a later leg is affected, or space was freed: replan(), no stop
          None    -> plan still valid."""
        old_area = sum(poly_area(ccw(z)) for z in self.redzones_l if len(z) >= 3)
        self.redzones_l = [convex_hull(self.to_lane(p)) for p in polys_enu if len(p) >= 3]
        self.redzones_l = [z for z in self.redzones_l if len(z) >= 3]
        worst = None
        for z in self.redzones_l:
            t = self._threat(buffer_convex(z, self.p.redzone_buffer), pos_enu)
            if t == "NOW":
                return "NOW"
            worst = worst or t
        new_area = sum(poly_area(ccw(z)) for z in self.redzones_l)
        if worst is None and new_area < 0.7 * old_area:
            worst = "LATER"          # zone turned out smaller: re-plan into freed space
        return worst

    def add_red_zone(self, poly_enu, pos_enu=None) -> Optional[str]:
        """Add one known zone (e.g. from the entry pre-scan)."""
        return self.set_red_zones([self.to_enu(z) for z in self.redzones_l] + [poly_enu], pos_enu)

    # -- lane segments ---------------------------------------------------------
    def _lane_segments(self, k):
        y = self.lane_ys[k]
        r = clip_line(np.array([0.0, y]), np.array([1.0, 0.0]), self.safe_l)
        if r is None:
            return []
        # pull lane ends in, as long as the camera still sees past the fence
        rf = clip_line(np.array([0.0, y]), np.array([1.0, 0.0]), self.fence_l)
        x0 = max(r[0], rf[0] + self.half_along - self.p.edge_margin)
        x1 = min(r[1], rf[1] - self.half_along + self.p.edge_margin)
        if x1 <= x0:
            x0 = x1 = (r[0] + r[1]) / 2
        ivs = [(x0, x1)]
        for ko in self._keepout():
            c = clip_line(np.array([0.0, y]), np.array([1.0, 0.0]), ko)
            if c:
                ivs = subtract_intervals(ivs, c)
        for c in self.swept[k]:
            ivs = subtract_intervals(ivs, c)
        return [iv for iv in ivs if iv[1] - iv[0] >= self.p.min_segment]

    # -- routing around keep-out areas -------------------------------------------
    def _exit_point(self, a):
        """If a is inside any keep-out: the nearest point that is outside all
        keep-outs, inside the safe area, and reachable in a straight line
        without crossing a red zone itself. None if a is not trapped (or no
        such point exists)."""
        kos = self._keepout()
        if not any(point_inside(a, k) for k in kos):
            return None
        raw = [buffer_convex(z, 0.05) for z in self.redzones_l]
        best = None
        for km in self._keepout(self.p.route_margin):
            for p, q in zip(km, np.roll(km, -1, 0)):
                t = np.clip(np.dot(a - p, q - p) / np.dot(q - p, q - p), 0, 1)
                for c in (p + t * (q - p), p):
                    if not point_inside(c, self.safe_l, -1e-6) or \
                            any(point_inside(c, k) for k in kos) or \
                            any(segment_hits(a, c, r) for r in raw):
                        continue
                    d = float(np.linalg.norm(c - a))
                    if best is None or d < best[0]:
                        best = (d, c)
        return None if best is None else best[1]

    def _route(self, a, b):
        """Shortest collision-free polyline a->b (lane frame) inside the safe
        area (visibility graph over keep-out corners + Dijkstra). If a is
        already inside a keep-out (zone found late, drift), first leave it by
        the shortest way out, then route normally."""
        if any(point_inside(a, k) for k in self._keepout()):
            e = self._exit_point(a)
            rest = None if e is None else self._route(e, b)
            return None if rest is None else [a] + rest
        coll = [buffer_convex(z, self.p.redzone_buffer - 0.01) for z in self.redzones_l]

        def blocked(u, v):
            return any(segment_hits(u, v, c) for c in coll)

        if not blocked(a, b):
            return [a, b]
        nodes = [a, b]
        for k in self._keepout(self.p.route_margin):
            for v in k:
                if point_inside(v, self.safe_l, -1e-6) and \
                        not any(point_inside(v, c) for c in coll):
                    nodes.append(v)
        n = len(nodes)
        dist = [math.inf] * n
        prev = [-1] * n
        dist[0] = 0.0
        pq = [(0.0, 0)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == 1:
                break
            if d > dist[u]:
                continue
            for v in range(n):
                if v == u or blocked(nodes[u], nodes[v]):
                    continue
                nd = d + float(np.linalg.norm(nodes[v] - nodes[u]))
                if nd < dist[v] - 1e-9:
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        if math.isinf(dist[1]):
            return None
        path, u = [], 1
        while u != -1:
            path.append(nodes[u])
            u = prev[u]
        return path[::-1]

    # -- planning ---------------------------------------------------------------
    def _build(self, start_l, order, dirs):
        wps, length, turns, skipped = [], 0.0, 0, []
        cur = start_l
        for k in order:
            segs = self._lane_segments(k)
            if dirs[k] < 0:
                segs = [(b, a) for a, b in reversed(segs)]
            for xa, xb in segs:
                pa = np.array([xa, self.lane_ys[k]])
                pb = np.array([xb, self.lane_ys[k]])
                route = self._route(cur, pa)
                if route is None:
                    skipped.append((k, xa, xb))
                    continue
                for q in route[1:-1]:
                    wps.append(("TRANSIT", q, k))
                length += sum(np.linalg.norm(q2 - q1) for q1, q2 in zip(route, route[1:]))
                turns += len(route) - 1
                wps.append(("SWEEP_START", pa, k))
                wps.append(("SWEEP_END", pb, k))
                length += abs(xb - xa)
                turns += 1
                cur = pb
        return wps, length, turns, skipped

    def plan(self, start_enu, end_enu=None):
        """Initial plan. Tries the 4 corner starts and keeps the cheapest
        (distance from start, sweep, and optionally back towards end_enu,
        e.g. the corridor re-entry point)."""
        s = self.to_lane(start_enu)
        best = None
        n = len(self.lane_ys)
        for order in (list(range(n)), list(range(n))[::-1]):
            for d0 in (1, -1):
                dirs = {k: d0 * (1 if i % 2 == 0 else -1) for i, k in enumerate(order)}
                wps, L, T, skip = self._build(s, order, dirs)
                cost = L + self.p.speed * self.p.turn_penalty_s * T + 1000 * len(skip)
                if end_enu is not None and wps:
                    cost += 0.5 * np.linalg.norm(wps[-1][1] - self.to_lane(end_enu))
                if best is None or cost < best[0]:
                    best = (cost, order, dirs, wps, skip)
        _, self.lane_order, self.lane_dir, wps, self.unreachable = best
        self._set_wps(wps)
        return self.wps

    def _set_wps(self, raw):
        self.wps = [Waypoint(self.to_enu(p), kind, k, self.p.alt, self.yaw_deg)
                    for kind, p, k in raw]
        self.idx = 0

    def replan(self, pos_enu):
        """Re-plan the remaining sweep from the current position, keeping
        everything already swept. Use after add_red_zone()==True, or after a
        QR-verification excursion (this is the 'rejoin saved zigzag line')."""
        cur_lane = self.wps[min(self.idx, len(self.wps) - 1)].lane if self.wps else self.lane_order[0]
        if cur_lane < 0:
            cur_lane = self.lane_order[0]
        i = self.lane_order.index(cur_lane)
        order = self.lane_order[i:] + self.lane_order[:i]   # earlier leftovers last
        wps, _, _, self.unreachable = self._build(self.to_lane(pos_enu), order, self.lane_dir)
        self._set_wps(wps)
        return self.wps

    # -- execution helpers --------------------------------------------------------
    def report_position(self, pos_enu, accept_radius=0.3):
        """Call at ~5-10 Hz with the EKF position. Records swept progress and
        advances the active waypoint. Returns the active Waypoint or None.
        Keep accept_radius small and let the copter STOP at each waypoint
        (GUIDED position targets): a large radius cuts corners into the
        red-zone buffer."""
        if self.idx >= len(self.wps):
            return None
        tgt = self.wps[self.idx]
        p = self.to_lane(pos_enu)
        if tgt.kind == "SWEEP_END" and self.idx > 0:
            start = self.to_lane(self.wps[self.idx - 1].xy)
            x0, x1 = sorted((start[0], p[0]))
            x1 = min(x1, max(start[0], self.to_lane(tgt.xy)[0]))
            x0 = max(x0, min(start[0], self.to_lane(tgt.xy)[0]))
            if x1 > x0:
                self.swept[tgt.lane] = merge_intervals(self.swept[tgt.lane] + [(x0, x1)])
        if np.linalg.norm(p - self.to_lane(tgt.xy)) <= accept_radius:
            self.idx += 1
        return self.wps[self.idx] if self.idx < len(self.wps) else None

    def done(self):
        return self.idx >= len(self.wps)

    # -- analysis -------------------------------------------------------------------
    def stats(self):
        pts = [w.xy for w in self.wps]
        L = sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
        return {"lanes": len(self.lane_ys), "spacing_m": round(self.lane_spacing(), 2),
                "path_m": round(float(L), 1),
                "time_s": round(float(L) / self.p.speed + self.p.turn_penalty_s * len(pts), 1),
                "waypoints": len(pts), "unreachable_segments": len(self.unreachable)}

    def coverage(self, path_enu=None, res=0.25):
        """Fraction of the fence area (excluding red zones themselves) in which
        a QR of size qr_size would have been fully inside the usable image
        at least once. Footprint is axis-aligned in the lane frame (fixed yaw)."""
        pts = self.to_lane(path_enu if path_enu is not None else [w.xy for w in self.wps])
        xmin, ymin = self.fence_l.min(0)
        xmax, ymax = self.fence_l.max(0)
        xs = np.arange(xmin + res / 2, xmax, res)
        ys = np.arange(ymin + res / 2, ymax, res)
        X, Y = np.meshgrid(xs, ys)
        P = np.stack([X.ravel(), Y.ravel()], 1)
        inside = _inside_many(P, self.fence_l)
        for z in self.redzones_l:
            inside &= ~_inside_many(P, z)
        seen = np.zeros(len(P), bool)
        for a, b in zip(pts, pts[1:]):
            n = max(2, int(np.linalg.norm(b - a) / res) + 1)
            for t in np.linspace(0, 1, n):
                c = a + t * (b - a)
                seen |= (np.abs(P[:, 0] - c[0]) <= self.half_along) & \
                        (np.abs(P[:, 1] - c[1]) <= self.half_across)
        cov = float((seen & inside).sum() / inside.sum())
        return cov, self.to_enu(P[inside & ~seen])


def _inside_many(P, poly):
    poly = ccw(poly)
    a, e = poly, np.roll(poly, -1, 0) - poly
    c = e[None, :, 0] * (P[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (P[:, None, 0] - a[None, :, 0])
    return np.all(c >= 0, axis=1)


# ---------------------------------------------------------------------------
# Image -> ground projection
# ---------------------------------------------------------------------------
def pixel_to_ground(u, v, cam: CameraModel, drone_enu, alt_agl, yaw_deg, gimbal_pitch_deg=-90.0):
    """Project pixel (u,v) onto flat ground. yaw_deg: camera yaw in NED
    (0 = North, clockwise). gimbal_pitch_deg: -90 = straight down.
    Undistort (u,v) with your OpenCV calibration first. Returns ENU (x,y)."""
    fx = (cam.img_w / 2) / math.tan(math.radians(cam.hfov_deg / 2))
    fy = (cam.img_h / 2) / math.tan(math.radians(cam.vfov_deg / 2))
    xn, yn = (u - cam.img_w / 2) / fx, (v - cam.img_h / 2) / fy
    th, ps = math.radians(gimbal_pitch_deg), math.radians(yaw_deg)
    f = np.array([math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th)])
    r = np.array([-math.sin(ps), math.cos(ps), 0.0])
    dn = np.cross(f, r)
    ray = f + xn * r + yn * dn                      # NED
    if ray[2] <= 1e-6:
        return None                                  # above the horizon
    t = alt_agl / ray[2]
    n, e = t * ray[0], t * ray[1]
    return np.array([drone_enu[0] + e, drone_enu[1] + n])


def bbox_to_ground(box, cam, drone_enu, alt_agl, yaw_deg, gimbal_pitch_deg=-90.0):
    """Project a bounding box (x1,y1,x2,y2) to a ground polygon (4x2 ENU)."""
    x1, y1, x2, y2 = map(float, box)
    pts = [pixel_to_ground(u, v, cam, drone_enu, alt_agl, yaw_deg, gimbal_pitch_deg)
           for u, v in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
    return None if any(p is None for p in pts) else np.array(pts)


def image_footprint(cam, drone_enu, alt_agl, yaw_deg, gimbal_pitch_deg=-90.0, border_px=4):
    """Ground polygon actually looked at in this frame (for RedZoneMap)."""
    b = border_px
    return bbox_to_ground((b, b, cam.img_w - b, cam.img_h - b), cam, drone_enu,
                          alt_agl, yaw_deg, gimbal_pitch_deg)


# ---------------------------------------------------------------------------
# Detection trackers (validated detections -> mission decisions)
# ---------------------------------------------------------------------------
def accept_red_box(box, conf, min_conf=0.5, min_area_px=400, max_aspect=8.0):
    """Per-frame pixel checks from the report (confidence, area, aspect)."""
    w, h = box[2] - box[0], box[3] - box[1]
    if conf < min_conf or w <= 0 or h <= 0 or w * h < min_area_px:
        return False
    return max(w / h, h / w) <= max_aspect


class RedZoneMap:
    """Ground occupancy grid for red zones: unknown / free / red.

    Every frame: cells inside the image footprint get 'seen' += 1, cells inside
    an accepted red box get 'red' += 1. A cell is RED when it was red in
    >= confirm frames and in >= ratio of the frames that saw it -- this is the
    'confirmation across consecutive frames' check, done on the ground, so it
    works while the drone moves.

    A red cluster that touches never-seen ground (it was cut off by the image
    edge) may continue there, so up to extend_m of unknown ground straight
    across that edge is counted in. As the camera looks
    at them they become free and the estimate shrinks to the true zone. The
    estimate therefore only changes when new ground is observed, which keeps
    the planner's detours from flip-flopping."""

    def __init__(self, fence_enu, res=0.3, margin=6.0, confirm=3, ratio=0.6, extend_m=3.0,
                 merge_dist=2.0):
        f = np.asarray(fence_enu, float)
        self.x0, self.y0 = f.min(0) - margin
        x1, y1 = f.max(0) + margin
        self.res = res
        self.nx = int(math.ceil((x1 - self.x0) / res))
        self.ny = int(math.ceil((y1 - self.y0) / res))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        self.P = np.stack([X.ravel(), Y.ravel()], 1)
        self.seen = np.zeros(self.ny * self.nx, np.int32)
        self.red = np.zeros(self.ny * self.nx, np.int32)
        self.confirm, self.ratio = confirm, ratio
        self.r_ext = int(round(extend_m / res))
        self.merge_dist = merge_dist    # zones closer than this become one
        self._sig = []

    def _mask(self, poly):
        lo, hi = poly.min(0), poly.max(0)
        box = np.all((self.P >= lo) & (self.P <= hi), axis=1)
        m = np.zeros(len(self.P), bool)
        m[box] = _inside_many(self.P[box], poly)
        return m

    def integrate(self, footprint_enu, red_polys_enu):
        """footprint_enu: image_footprint(); red_polys_enu: bbox_to_ground() of
        the boxes that passed accept_red_box(). Returns True when the zone
        estimate changed enough to hand to the planner (set_red_zones)."""
        if footprint_enu is None:
            return False
        self.seen[self._mask(ccw(footprint_enu))] += 1
        for p in red_polys_enu:
            if p is not None:
                self.red[self._mask(ccw(p))] += 1
        sig = [(round(poly_area(ccw(z)), 1), z.mean(0)) for z in self.zones()]
        changed = len(sig) != len(self._sig) or any(
            abs(a - b) > 0.25 * max(b, 1.0) or np.linalg.norm(c - d) > 1.0
            for (a, c), (b, d) in zip(sorted(sig, key=lambda s: s[1][0]),
                                      sorted(self._sig, key=lambda s: s[1][0])))
        if changed:
            self._sig = sig
        return changed

    def zones(self):
        """Current red zones as a list of convex ENU polygons."""
        R = ((self.red >= self.confirm) &
             (self.red >= self.ratio * np.maximum(self.seen, 1))).reshape(self.ny, self.nx)
        if not R.any():
            return []
        U = (self.seen == 0).reshape(self.ny, self.nx)
        lab = np.full(R.shape, -1)
        out = []
        for j0, i0 in zip(*np.nonzero(R)):
            if lab[j0, i0] >= 0:
                continue
            k = len(out)
            stack, cells = [(j0, i0)], []
            lab[j0, i0] = k
            while stack:
                j, i = stack.pop()
                cells.append((j, i))
                for dj in (-1, 0, 1):
                    for di in (-1, 0, 1):
                        jj, ii = j + dj, i + di
                        if 0 <= jj < self.ny and 0 <= ii < self.nx and R[jj, ii] and lab[jj, ii] < 0:
                            lab[jj, ii] = k
                            stack.append((jj, ii))
            cells = np.array(cells)
            pts = [cells]
            r = self.r_ext
            for j, i in cells:          # red cells bordering unknown ground:
                for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    jj, ii = j + dj, i + di
                    if not (0 <= jj < self.ny and 0 <= ii < self.nx) or not U[jj, ii]:
                        continue
                    # ...the zone may continue straight across that edge
                    for s_ in range(1, r + 1):
                        jj, ii = j + dj * s_, i + di * s_
                        if not (0 <= jj < self.ny and 0 <= ii < self.nx) or not U[jj, ii]:
                            break
                        pts.append(np.array([[jj, ii]]))
            ji = np.unique(np.vstack(pts), axis=0)
            c = np.stack([self.x0 + (ji[:, 1] + 0.5) * self.res, self.y0 + (ji[:, 0] + 0.5) * self.res], 1)
            h = self.res / 2
            corners = np.vstack([c + [sx * h, sy * h] for sx in (-1, 1) for sy in (-1, 1)])
            out.append(convex_hull(corners))
        return merge_close(out, self.merge_dist)


@dataclass
class QRCandidate:
    xy: np.ndarray
    scores: list
    n: int = 1
    status: str = "SEEN"       # SEEN | VERIFYING | REJECTED | CONFIRMED


class QRCandidateTracker:
    """Clusters QR detections on the ground and accumulates match scores
    against the reference QR captured at take-off. One physical QR code ->
    one candidate, however many frames see it."""

    def __init__(self, assoc_dist=1.5, accept_score=0.8, accept_hits=3):
        self.assoc_dist, self.accept_score, self.accept_hits = assoc_dist, accept_score, accept_hits
        self.cands: list[QRCandidate] = []

    def update(self, ground_xy, score):
        for c in self.cands:
            if np.linalg.norm(c.xy - ground_xy) < self.assoc_dist:
                c.xy = (c.xy * c.n + ground_xy) / (c.n + 1)   # running mean
                c.n += 1
                c.scores.append(score)
                return c
        c = QRCandidate(np.asarray(ground_xy, float), [score])
        self.cands.append(c)
        return c

    def go_verify(self):
        """A candidate strong enough to interrupt the sweep, or None."""
        good = [c for c in self.cands if c.status == "SEEN" and c.n >= self.accept_hits
                and np.median(c.scores[-10:]) >= self.accept_score]
        return max(good, key=lambda c: np.median(c.scores[-10:]), default=None)

    def ranked(self):
        """Fallback after a full sweep with no confident match."""
        return sorted((c for c in self.cands if c.status == "SEEN"),
                      key=lambda c: -np.median(c.scores[-10:]))
