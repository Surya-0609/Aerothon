"""
redzone.py -- red (restricted) zones: geometry, keep-out areas, and the
detour router that takes the drone around them.
 
A red zone here is a square of `size_ft` red area plus a `border_ft` white
border on every side. The drone must stay REDZONE_SAFETY_MARGIN_M away from
the OUTER edge (red + border). That grown shape is the "keep-out".
 
Routing: shortest path from A to B that does not enter any keep-out and,
except for its first/last leg, stays inside the shrunk fence. Built as a
visibility graph over the keep-out corners (pushed out a little further by
REDZONE_DETOUR_EXTRA_M) + Dijkstra. This gives the "zone on the left ->
go right, fence in the way -> go the other side" behaviour automatically.
"""
from __future__ import annotations
 
import heapq
import math
from dataclasses import dataclass
 
import numpy as np
 
from geo_utils import (FT, clip_line, dist_to_polygon, grow_round, nearest_point_on_boundary,
                       point_inside, segment_crosses, square)
 
 
@dataclass
class RedZone:
    name: str
    center: np.ndarray        # local x/y (m)
    size_m: float             # red square side
    border_m: float           # white border width
    rotation_deg: float = 0.0
 
    @property
    def red(self):
        return square(self.center, self.size_m, self.rotation_deg)
 
    @property
    def outer(self):
        """Red + border: the area that must never be entered."""
        return square(self.center, self.size_m + 2 * self.border_m, self.rotation_deg)
 
 
def zones_from_config(cfg_zones, geo, field=None):
    """Red zones from config. Each zone gives its centre either as x/y in
    the field frame (x North, y West, metres) or as lat/lon."""
    out = []
    for z in cfg_zones:
        if "x" in z:
            if field is None:
                raise ValueError("red zone given in x/y but FENCE_INPUT is not 'LOCAL'")
            c = field.to_enu(z["x"], z["y"])
        else:
            c = geo.to_xy(z["lat"], z["lon"])
        out.append(RedZone(z.get("name", f"RZ{len(out) + 1}"), c,
                           z["size_ft"] * FT, z.get("border_ft", 0.0) * FT,
                           z.get("rotation_deg", 0.0)))
    return out
 
 
class KeepOut:
    """All keep-out areas + routing around them."""
 
    def __init__(self, zones, margin, detour_extra, safe_area):
        self.zones = zones
        self.margin = margin
        self.safe = safe_area                                   # shrunk fence
        self.keepouts = [grow_round(z.outer, margin) for z in zones]
        self._coll = [grow_round(z.outer, margin - 0.01) for z in zones]   # tiny tolerance
        # detour corners: an octagon around each keep-out (few, smooth waypoints)
        self._nodes = [grow_round(z.outer, margin + detour_extra, n=8) for z in zones]
 
    # ---------------------------------------------------------- queries
    def segment_ok(self, a, b):
        return not any(segment_crosses(a, b, c) for c in self._coll)
 
    def line_intervals(self, p0, d):
        """Parameter intervals of the line p0 + t*d to cut out of a lane: the
        detour octagon, so a cut lane ends right where its detour begins."""
        out = []
        for k in self._nodes:
            r = clip_line(p0, d, k)
            if r is not None:
                out.append(r)
        return out
 
    def clearance(self, p):
        """Distance from p to the nearest zone's outer edge (inf if no zones)."""
        return min((dist_to_polygon(p, z.outer) for z in self.zones), default=math.inf)
 
    def path_clearance(self, pts, step=0.25):
        best = math.inf
        for a, b in zip(pts, pts[1:]):
            n = max(2, int(np.linalg.norm(b - a) / step) + 1)
            for t in np.linspace(0, 1, n):
                best = min(best, self.clearance(a + t * (b - a)))
        return best
 
    def inside_keepout(self, p):
        return any(point_inside(p, k, 1e-6) for k in self.keepouts)
 
    # ---------------------------------------------------------- routing
    def route(self, a, b):
        """List of points a -> ... -> b avoiding keep-outs, or None.
        Intermediate points are detour corners, all inside the safe area."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.inside_keepout(a):                      # start inside: leave first
            e = self._exit(a)
            if e is None:
                return None
            rest = self.route(e, b)
            return None if rest is None else [a] + rest
        if self.segment_ok(a, b):
            return [a, b]
        nodes = [a, b]
        for poly in self._nodes:
            for v in poly:
                if point_inside(v, self.safe, -1e-6) and not any(point_inside(v, c) for c in self._coll):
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
                if v == u or not self.segment_ok(nodes[u], nodes[v]):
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
 
    def _exit(self, a):
        """Nearest point just outside all keep-outs, inside the safe area."""
        best = None
        for poly in self._nodes:
            for c in [nearest_point_on_boundary(a, poly)] + list(poly):
                if point_inside(c, self.safe, -1e-6) and not self.inside_keepout(c):
                    d = float(np.linalg.norm(c - a))
                    if best is None or d < best[0]:
                        best = (d, c)
        return None if best is None else best[1]
 