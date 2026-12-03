"""
path_planner.py -- zigzag (lawnmower) path over the delivery area, with
red-zone avoidance, from HOME and back to a safe exit before RTL.
 
    python path_planner.py          -> prints the plan, writes output/:
        plan.png                  picture: fence, red zone, keep-out, path
        waypoints.csv             the waypoint list
        mission_auto.waypoints    Mission Planner mission (PLAN > Load File)
        fence_and_redzone.waypoints  Mission Planner GEOFENCE file
                                  (fence = inclusion, red zone = exclusion)
        fence.poly / redzone.poly / keepout.poly   polygons for MP display
 
How the path is built
  1. FENCE corners -> local metres around HOME; shrink by FENCE_BUFFER_M.
  2. Lanes parallel to the longest fence edge; spacing from the camera
     footprint at SEARCH_ALT_M so a whole QR is seen everywhere.
  3. Every lane is cut where it enters a red-zone keep-out (zone + border +
     REDZONE_SAFETY_MARGIN_M); the pieces are joined by the shortest detour
     around the keep-out that stays inside the shrunk fence.
  4. Of the 4 possible start corners, the cheapest overall is used
     (HOME -> start, sweep, end -> exit).
  5. After the last lane: safe route to the exit point (edge of the area
     nearest HOME), then RTL.
  6. Heading is fixed along the lanes for the whole sweep.
"""
from __future__ import annotations
 
import csv
import math
import os
from dataclasses import dataclass, field
 
import numpy as np
 
import config as C
from geo_utils import (FieldFrame, LocalFrame, ccw, clip_line, inset, is_convex, nearest_point_on_boundary,
                       points_inside)
from redzone import KeepOut, zones_from_config
 
HERE = os.path.dirname(os.path.abspath(__file__))
 
 
@dataclass
class Waypoint:
    n: int
    kind: str          # LANE_START | LANE_END | DETOUR | EXIT
    lane: int          # 1.. for lane points, 0 otherwise
    x: float
    y: float
    lat: float
    lon: float
    alt: float
    speed: float       # speed to use on the leg ARRIVING at this waypoint
 
 
@dataclass
class Plan:
    waypoints: list
    home_xy: np.ndarray
    yaw_deg: float
    lanes: list                       # (offset, start, end) in lane frame
    spacing: float
    skipped: list = field(default_factory=list)
 
 
class PathPlanner:
    def __init__(self, cfg=C):
        self.c = cfg
        self.geo = LocalFrame(cfg.HOME_LAT, cfg.HOME_LON)
        self.home = np.zeros(2)
        mode = getattr(cfg, "FENCE_INPUT", "LATLON").upper()
        if mode == "LOCAL":
            self.field = FieldFrame(cfg.HOME_LAT, cfg.HOME_LON, cfg.HOME_LOCAL_M)
            fence = ccw([self.field.to_enu(x, y) for x, y in cfg.FENCE_LOCAL_M])
        elif mode == "LATLON":
            self.field = None
            fence = ccw([self.geo.to_xy(lat, lon) for lat, lon in cfg.FENCE])
        else:
            raise ValueError("FENCE_INPUT must be 'LOCAL' or 'LATLON'")
        if len(fence) < 3 or not is_convex(fence):
            raise ValueError("FENCE must have >= 3 corners, in order, convex shape")
        self.fence = fence
        self.safe = inset(fence, cfg.FENCE_BUFFER_M)
        self.zones = zones_from_config(cfg.RED_ZONES, self.geo, self.field)
        self.keep = KeepOut(self.zones, cfg.REDZONE_SAFETY_MARGIN_M,
                            cfg.REDZONE_DETOUR_EXTRA_M, self.safe)
 
        # lane direction = longest fence edge
        e = np.roll(fence, -1, 0) - fence
        i = int(np.argmax(np.linalg.norm(e, axis=1)))
        th = math.atan2(e[i, 1], e[i, 0])
        self.u = np.array([math.cos(th), math.sin(th)])     # along lanes
        self.v = np.array([-self.u[1], self.u[0]])          # across lanes
        self.o = fence[i].copy()
        self.yaw_deg = (90.0 - math.degrees(th)) % 360.0
 
        a = 2 * cfg.SEARCH_ALT_M * math.tan(math.radians(cfg.CAMERA_HFOV_DEG / 2))
        l = 2 * cfg.SEARCH_ALT_M * math.tan(math.radians(cfg.CAMERA_VFOV_DEG / 2))
        self.footprint = (a, l)
        self.half_across = (a * cfg.CAMERA_USABLE_FRACTION - cfg.QR_SIZE_M) / 2
        self.half_along = (l * cfg.CAMERA_USABLE_FRACTION - cfg.QR_SIZE_M) / 2
        if self.half_across <= 0 or self.half_along <= 0:
            raise ValueError("QR_SIZE_M too large for the camera view at SEARCH_ALT_M")
 
    # --------------------------------------------------------- lane frame
    def _uv(self, xy):
        d = np.asarray(xy, float) - self.o
        return np.array([d @ self.u, d @ self.v])
 
    def _xy(self, s, t):
        return self.o + s * self.u + t * self.v
 
    # --------------------------------------------------------- lanes
    def lanes(self):
        """[(t, s0, s1)]: lane at offset t across, from s0 to s1 along."""
        c = self.c
        fv = np.array([self._uv(p)[1] for p in self.fence])
        tmin, tmax = fv.min(), fv.max()
        inset_t = max(c.FENCE_BUFFER_M, min(self.half_across - c.EDGE_MARGIN_M, (tmax - tmin) / 2))
        t0, t1 = tmin + inset_t, tmax - inset_t
        max_sp = 2 * self.half_across * (1 - c.LANE_OVERLAP)
        n = 1 if t1 - t0 < 1e-6 else math.ceil((t1 - t0) / max_sp - 1e-9) + 1
        ts = np.linspace(t0, t1, n) if n > 1 else np.array([(t0 + t1) / 2])
        out = []
        for t in ts:
            p0 = self._xy(0, t)
            r = clip_line(p0, self.u, self.safe)
            rf = clip_line(p0, self.u, self.fence)
            if r is None:
                continue
            s0 = max(r[0], rf[0] + self.half_along - c.EDGE_MARGIN_M)
            s1 = min(r[1], rf[1] - self.half_along + c.EDGE_MARGIN_M)
            if s1 < s0:
                s0 = s1 = (r[0] + r[1]) / 2
            out.append((float(t), float(s0), float(s1)))
        self.spacing = float(np.diff(ts)[0]) if len(ts) > 1 else 0.0
        self.edge_gap = max(0.0, inset_t - self.half_across)
        return out
 
    def _segments(self, lane):
        """Pieces of a lane outside every keep-out, as (s_from, s_to)."""
        t, s0, s1 = lane
        ivs = [(s0, s1)]
        for r0, r1 in self.keep.line_intervals(self._xy(0, t), self.u):
            nxt = []
            for a, b in ivs:
                if r1 <= a or r0 >= b:
                    nxt.append((a, b))
                    continue
                if r0 > a:
                    nxt.append((a, r0))
                if r1 < b:
                    nxt.append((r1, b))
            ivs = nxt
        return [iv for iv in ivs if iv[1] - iv[0] >= 0.5]
 
    def exit_point(self):
        """Point inside the safe area nearest HOME, outside any keep-out."""
        p = nearest_point_on_boundary(self.home, self.safe)
        if self.keep.inside_keepout(p):
            p = self.keep._exit(p)
        return p
 
    # --------------------------------------------------------- planning
    def _build(self, lanes, order, first_dir):
        c = self.c
        pts = []        # (kind, xy, lane_no, speed)
        cur = self.home.copy()
        skipped = []
        total = 0.0
        for k, li in enumerate(order):
            t, s0, s1 = lanes[li]
            d = first_dir if k % 2 == 0 else -first_dir
            segs = self._segments(lanes[li])
            if d < 0:
                segs = [(b, a) for a, b in reversed(segs)]
            for sa, sb in segs:
                pa, pb = self._xy(sa, t), self._xy(sb, t)
                route = self.keep.route(cur, pa)
                if route is None:
                    skipped.append((li + 1, sa, sb))
                    continue
                for q in route[1:-1]:
                    pts.append(("DETOUR", q, 0, c.TRANSIT_SPEED_MS))
                first_leg = not pts
                pts.append(("LANE_START", pa, li + 1,
                            c.TRANSIT_SPEED_MS if (first_leg or len(route) > 2 or
                                                   np.linalg.norm(pa - cur) > 1.5 * self.spacing + 1)
                            else c.SEARCH_SPEED_MS))
                pts.append(("LANE_END", pb, li + 1, c.SEARCH_SPEED_MS))
                total += sum(np.linalg.norm(q2 - q1) for q1, q2 in zip(route, route[1:]))
                total += float(np.linalg.norm(pb - pa))
                cur = pb
        if c.RETURN_VIA_SAFE_EXIT and pts:
            ex = self.exit_point()
            route = self.keep.route(cur, ex)
            if route is not None:
                for q in route[1:-1]:
                    pts.append(("DETOUR", q, 0, c.TRANSIT_SPEED_MS))
                pts.append(("EXIT", ex, 0, c.TRANSIT_SPEED_MS))
                total += sum(np.linalg.norm(q2 - q1) for q1, q2 in zip(route, route[1:]))
                cur = ex
        total += float(np.linalg.norm(cur - self.home))          # RTL leg
        return pts, total, skipped
 
    def plan(self) -> Plan:
        lanes = self.lanes()
        n = len(lanes)
        best = None
        for order in (list(range(n)), list(range(n))[::-1]):
            for fd in (1, -1):
                pts, total, skipped = self._build(lanes, order, fd)
                cost = round(total * 2) / 2 + 1000 * len(skipped)
                if best is None or cost < best[0]:
                    best = (cost, pts, skipped)
        _, pts, skipped = best
        wps = []
        for i, (kind, xy, lane, speed) in enumerate(pts):
            lat, lon = self.geo.to_latlon(*xy)
            wps.append(Waypoint(i + 1, kind, lane, float(xy[0]), float(xy[1]), lat, lon,
                                self.c.SEARCH_ALT_M, speed))
        return Plan(wps, self.home, self.yaw_deg, lanes, self.spacing, skipped)
 
    # --------------------------------------------------------- checks
    def check(self, plan: Plan):
        """Independent checks on the finished plan. Returns (ok, lines)."""
        pts = [self.home] + [np.array([w.x, w.y]) for w in plan.waypoints]
        if plan.waypoints:
            pts.append(self.home)                           # RTL leg
        lines, ok = [], True
        clr = self.keep.path_clearance(pts)
        need = self.c.REDZONE_SAFETY_MARGIN_M - 0.02
        if clr < need:
            ok = False
        lines.append(f"Closest approach to a red zone (incl. border): "
                     f"{'n/a' if math.isinf(clr) else f'{clr:.2f} m'} "
                     f"(threshold {self.c.REDZONE_SAFETY_MARGIN_M} m) -> "
                     f"{'OK' if clr >= need else 'FAIL'}")
        inner = [np.array([w.x, w.y]) for w in plan.waypoints]
        outside = [w.n for w, p in zip(plan.waypoints, inner)
                   if not points_inside(p[None], self.safe)[0]]
        if outside:
            ok = False
        lines.append("All waypoints inside the fence (minus buffer): " +
                     ("OK" if not outside else f"FAIL, waypoints {outside}"))
        if plan.skipped:
            ok = False
            lines.append(f"FAIL: lane pieces that could not be reached: {plan.skipped}")
        cov, _ = self.coverage(plan)
        lines.append(f"Area seen by the camera (whole QR in view): {cov:.1%}")
        return ok, lines
 
    def coverage(self, plan: Plan, res=0.25):
        p = [self._uv(np.array([w.x, w.y])) for w in plan.waypoints if w.kind != "EXIT"]
        fu = np.array([self._uv(q) for q in self.fence])
        lo, hi = fu.min(0), fu.max(0)
        U, V = np.meshgrid(np.arange(lo[0] + res / 2, hi[0], res),
                           np.arange(lo[1] + res / 2, hi[1], res))
        P = np.stack([U.ravel(), V.ravel()], 1)
        P = P[points_inside(P, ccw(fu))]
        seen = np.zeros(len(P), bool)
        for a, b in zip(p, p[1:]):
            for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / res) + 1)):
                q = a + t * (b - a)
                seen |= (np.abs(P[:, 0] - q[0]) <= self.half_along) & \
                        (np.abs(P[:, 1] - q[1]) <= self.half_across)
        unseen = np.array([self._xy(s, t) for s, t in P[~seen]]) if (~seen).any() else np.zeros((0, 2))
        return float(seen.mean()), unseen
 
    def fence_latlon(self):
        return [self.geo.to_latlon(*q) for q in self.fence]
 
    def view(self, pts):
        """ENU points -> the frame used for plots/printing: your field frame
        (x North, y West) in LOCAL mode, else East/North of HOME."""
        p = np.asarray(pts, float).reshape(-1, 2)
        return self.field.view(p) if self.field else p
 
    def flight_time(self, plan: Plan):
        """Rough estimate: legs at their speed + hold/settle at each waypoint
        + climb (RTL leg at transit speed)."""
        c = self.c
        t, cur = c.TAKEOFF_ALT_M / 1.5, self.home
        for w in plan.waypoints:
            p = np.array([w.x, w.y])
            t += float(np.linalg.norm(p - cur)) / w.speed + c.WP_HOLD_S + 2.0
            cur = p
        return t + float(np.linalg.norm(cur - self.home)) / c.TRANSIT_SPEED_MS + 15.0
 
    def length(self, plan: Plan):
        pts = [self.home] + [np.array([w.x, w.y]) for w in plan.waypoints] + [self.home]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))
 
 
# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------
def out_path(name, cfg=C):
    d = os.path.join(HERE, cfg.OUTPUT_DIR)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)
 
 
def save_csv(plan: Plan, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "kind", "lane", "lat", "lon", "alt_m", "speed_ms", "x_east_m", "y_north_m"])
        for p in plan.waypoints:
            w.writerow([p.n, p.kind, p.lane, f"{p.lat:.8f}", f"{p.lon:.8f}", p.alt, p.speed,
                        f"{p.x:.2f}", f"{p.y:.2f}"])
 
 
def _wpl_row(i, cur, frame, cmd, p1=0, p2=0, p3=0, p4=0, lat=0.0, lon=0.0, alt=0.0):
    return (f"{i}\t{cur}\t{frame}\t{cmd}\t{p1:g}\t{p2:g}\t{p3:g}\t{p4:g}\t"
            f"{lat:.8f}\t{lon:.8f}\t{alt:g}\t1\n")
 
 
def save_mission(plan: Plan, path, cfg=C):
    """Mission Planner / QGC WPL 110 mission: TAKEOFF, fixed yaw, the path
    with a speed change wherever the speed changes, RTL. For AUTO mode in
    SITL set WP_YAW_BEHAVIOR = 0 so the fixed heading holds."""
    rows = [_wpl_row(0, 1, 0, 16, lat=cfg.HOME_LAT, lon=cfg.HOME_LON)]
    rows.append(_wpl_row(len(rows), 0, 3, 22, alt=cfg.TAKEOFF_ALT_M))             # TAKEOFF
    rows.append(_wpl_row(len(rows), 0, 3, 115, plan.yaw_deg, 30, 0, 0))            # CONDITION_YAW
    speed = None
    for w in plan.waypoints:
        if w.speed != speed:
            rows.append(_wpl_row(len(rows), 0, 3, 178, 1, w.speed, -1, 0))         # DO_CHANGE_SPEED
            speed = w.speed
        rows.append(_wpl_row(len(rows), 0, 3, 16, cfg.WP_HOLD_S, cfg.WP_ACCEPT_RADIUS_M, 0, 0,
                             w.lat, w.lon, w.alt))                                 # WAYPOINT
    rows.append(_wpl_row(len(rows), 0, 3, 20))                                     # RTL
    with open(path, "w") as f:
        f.write("QGC WPL 110\n")
        f.writelines(rows)
 
 
def save_fence(planner: PathPlanner, path, cfg=C):
    """ArduPilot fence items: fence polygon = INCLUSION (5001), each red zone
    (incl. border) = EXCLUSION (5002). Mission Planner: PLAN, switch the
    dropdown from Mission to Fence, Load File. NOTE: HOME is outside the
    inclusion polygon, so do not ENABLE this fence before take-off."""
    rows = [_wpl_row(0, 1, 0, 16, lat=cfg.HOME_LAT, lon=cfg.HOME_LON)]
    polys = [(5001, planner.fence_latlon())]
    for z in planner.zones:
        polys.append((5002, [planner.geo.to_latlon(*p) for p in z.outer]))
    for cmd, poly in polys:
        for lat, lon in poly:
            rows.append(_wpl_row(len(rows), 0, 3, cmd, len(poly), 0, 0, 0, lat, lon, 0))
    with open(path, "w") as f:
        f.write("QGC WPL 110\n")
        f.writelines(rows)
 
 
def save_poly(latlon, path, title):
    with open(path, "w") as f:
        f.write(f"#{title}\n")
        for lat, lon in list(latlon) + [latlon[0]]:
            f.write(f"{lat:.8f} {lon:.8f}\n")
 
 
def plot(planner: PathPlanner, plan: Plan, path, track_xy=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
 
    c = planner.c
    V = planner.view
    cov, unseen = planner.coverage(plan)
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.add_patch(Polygon(V(planner.fence), closed=True, fc="#e8f2e4", ec="#2e7d32", lw=2.2,
                         label="geofence"))
    ax.add_patch(Polygon(V(planner.safe), closed=True, fill=False, ec="#2e7d32", lw=1, ls=":",
                         label=f"fence - {c.FENCE_BUFFER_M:g} m buffer"))
    for k, (t, s0, s1) in enumerate(plan.lanes):
        strip = np.array([planner._xy(s0 - planner.half_along, t - planner.half_across),
                          planner._xy(s1 + planner.half_along, t - planner.half_across),
                          planner._xy(s1 + planner.half_along, t + planner.half_across),
                          planner._xy(s0 - planner.half_along, t + planner.half_across)])
        ax.add_patch(Polygon(V(strip), closed=True, fc="#1e88e5", alpha=0.08, ec="none",
                             label="camera strip (whole QR in view)" if k == 0 else None))
    if len(unseen):
        u = V(unseen)
        ax.scatter(u[:, 0], u[:, 1], s=1.5, c="#ff9800", zorder=2, label="not seen")
    for i, (z, k) in enumerate(zip(planner.zones, planner.keep.keepouts)):
        ax.add_patch(Polygon(V(k), closed=True, fc="#e53935", alpha=0.08, ec="#e53935", lw=1.2,
                             ls="--", zorder=3,
                             label=f"keep-out ({c.REDZONE_SAFETY_MARGIN_M:g} m margin)" if i == 0 else None))
        ax.add_patch(Polygon(V(z.outer), closed=True, fc="white", ec="#555", lw=0.8, zorder=4,
                             label="red zone white border" if i == 0 else None))
        ax.add_patch(Polygon(V(z.red), closed=True, fc="#e53935", ec="none", zorder=5,
                             label="red zone" if i == 0 else None))
        ax.annotate(z.name, V(z.center)[0], xytext=(0, -22), textcoords="offset points",
                    ha="center", fontsize=9, color="#b71c1c", zorder=6)
    pts = V(np.array([planner.home] + [[w.x, w.y] for w in plan.waypoints]))
    h = pts[0]
    ax.plot(pts[:, 0], pts[:, 1], color="#0d47a1", lw=2, zorder=6, label="planned path")
    ax.plot([pts[-1, 0], h[0]], [pts[-1, 1], h[1]], color="#6a1b9a", lw=1.6, ls="--", zorder=6,
            label="RTL (straight home)")
    for a_, b_ in zip(pts, pts[1:]):
        m, d = (a_ + b_) / 2, np.linalg.norm(b_ - a_)
        if d > 2:
            ax.annotate("", xy=m + (b_ - a_) / d * 0.6, xytext=m - (b_ - a_) / d * 0.6,
                        arrowprops=dict(arrowstyle="-|>", color="#0d47a1", lw=1.4), zorder=7)
    colors = {"LANE_START": "#0d47a1", "LANE_END": "#0d47a1", "DETOUR": "#c62828", "EXIT": "#6a1b9a"}
    for w, q in zip(plan.waypoints, pts[1:]):
        ax.plot(q[0], q[1], "o", color=colors[w.kind], ms=6, zorder=8)
        ax.annotate(str(w.n) + (" EXIT" if w.kind == "EXIT" else ""), q,
                    xytext=(5, -13) if w.kind == "EXIT" else (5, 5), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=colors[w.kind], zorder=8)
    ax.plot(h[0], h[1], "H", color="#1565c0", ms=14, zorder=8, label="HOME (take-off / RTL)")
    if track_xy is not None and len(track_xy):
        tr = V(track_xy)
        ax.plot(tr[:, 0], tr[:, 1], color="#d81b60", lw=1.1, zorder=7, label="flown track (log)")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.05)
    ax.grid(alpha=0.25)
    if planner.field:
        ax.set_xlabel("x = North (m)")
        ax.set_ylabel("y = West (m)")
    else:
        ax.set_xlabel("East of HOME (m)")
        ax.set_ylabel("North of HOME (m)")
    L = planner.length(plan)
    ax.set_title(f"Zigzag with red-zone avoidance, {c.SEARCH_ALT_M:g} m AGL, "
                 f"{len(plan.lanes)} lanes @ {plan.spacing:.1f} m, heading {plan.yaw_deg:.0f} deg\n"
                 f"total {L:.0f} m incl. take-off leg and RTL, coverage {cov:.1%}", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
 
 
def make_all(cfg=C, track_xy=None, quiet=False):
    planner = PathPlanner(cfg)
    plan = planner.plan()
    ok, checks = planner.check(plan)
    if not quiet:
        a, l = planner.footprint
        print(f"Camera view at {cfg.SEARCH_ALT_M:g} m: {a:.1f} m x {l:.1f} m; "
              f"QR fully visible in {2 * planner.half_across:.1f} x {2 * planner.half_along:.1f} m")
        hx, hy = planner.view(planner.home)[0]
        print(f"HOME {cfg.HOME_LAT:.8f}, {cfg.HOME_LON:.8f}" +
              (f"  = x {hx:.1f} m N, y {hy:.1f} m W in the field frame" if planner.field else ""))
        print("Fence corners (lat, lon):  " +
              "  ".join(f"({la:.8f}, {lo:.8f})" for la, lo in planner.fence_latlon()))
        print(f"Lanes: {len(plan.lanes)} @ {plan.spacing:.2f} m, heading fixed at {plan.yaw_deg:.0f} deg")
        for z in planner.zones:
            cx, cy = planner.view(z.center)[0]
            where = (f"x={cx:.1f} m N, y={cy:.1f} m W" if planner.field
                     else f"{cx:.1f} m E, {cy:.1f} m N of home")
            print(f"Red zone {z.name}: {z.size_m:.2f} m red + {z.border_m:.2f} m border = "
                  f"{z.size_m + 2 * z.border_m:.2f} m square at {where}")
        if planner.edge_gap > 0:
            print(f"WARNING: a {planner.edge_gap:.1f} m strip along the fence is never seen")
        ax_names = ("x N(m)", "y W(m)") if planner.field else ("E(m)", "N(m)")
        print(f"\n  n  kind        lane  speed  lat           lon          {ax_names[0]:>7s} {ax_names[1]:>7s}")
        for w in plan.waypoints:
            vx, vy = planner.view([w.x, w.y])[0]
            print(f"{w.n:3d}  {w.kind:10s}  {w.lane:3d}  {w.speed:4.1f}   {w.lat:.8f}  {w.lon:.8f}"
                  f"  {vx:6.1f}  {vy:6.1f}")
        print(f"  then {cfg.END_ACTION}\n")
        L = planner.length(plan)
        print(f"Path length incl. take-off leg and RTL: {L:.0f} m, "
              f"flight time about {planner.flight_time(plan) / 60:.1f} min")
        for line in checks:
            print("  " + line)
        print("PLAN CHECK:", "PASSED" if ok else "FAILED -- do not fly")
    plot(planner, plan, out_path("plan.png", cfg), track_xy)
    save_csv(plan, out_path("waypoints.csv", cfg))
    save_mission(plan, out_path("mission_auto.waypoints", cfg), cfg)
    save_fence(planner, out_path("fence_and_redzone.waypoints", cfg), cfg)
    save_poly(planner.fence_latlon(), out_path("fence.poly", cfg), "delivery area fence")
    for z, k in zip(planner.zones, planner.keep.keepouts):
        save_poly([planner.geo.to_latlon(*p) for p in z.outer], out_path(f"redzone_{z.name}.poly", cfg),
                  f"red zone {z.name} incl. border")
        save_poly([planner.geo.to_latlon(*p) for p in k], out_path(f"keepout_{z.name}.poly", cfg),
                  f"keep-out {z.name}")
    if not quiet:
        print(f"Files written to {os.path.join(HERE, cfg.OUTPUT_DIR)}")
    return planner, plan, ok
 
 
if __name__ == "__main__":
    import sys
    track = None
    if len(sys.argv) > 1:                     # python path_planner.py output/flight_log.csv
        planner = PathPlanner(C)
        with open(sys.argv[1]) as f:
            track = np.array([planner.geo.to_xy(float(r["lat"]), float(r["lon"]))
                              for r in csv.DictReader(f)])
    make_all(C, track)