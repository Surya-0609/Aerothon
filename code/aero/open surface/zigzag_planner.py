"""
Zigzag (lawnmower) path for the AeroTHON 2026 delivery area -- planning only.
Team VaanYukthi. No red zones and no QR logic yet: this file only answers
"where does the drone fly to see the whole 40 x 30 m area?".

Run it
------
    python zigzag_planner.py                          # demo field, saves outputs
    python zigzag_planner.py --fence fence.txt        # organiser geofence
    python zigzag_planner.py --fence fence.txt --entry 11.0701,76.9399
    python zigzag_planner.py --log flight_log.csv     # overlay a flown track
    python zigzag_planner.py --origin=-35.36326,149.16523   (use = for negative lat)
                                  # demo field moved next to the SITL drone

fence.txt: one "lat,lon" (or "lat lon", Mission Planner .poly style) per
line, corners in order around the area, lines starting with # ignored.

Outputs (next to this script)
-----------------------------
    zigzag_plot.png          picture of the plan with the camera coverage
    zigzag_waypoints.csv     waypoint list (lat, lon, alt, local x/y)
    zigzag_mission.waypoints Mission Planner file, to look at the shape on
                             the map or fly it in SITL (AUTO mode)

How the path is built
---------------------
1. Fence corners (lat/lon) -> local metres (x East, y North).
2. Lanes run parallel to the LONGEST fence edge (fewer turns).
3. Lane spacing comes from the camera footprint at search altitude:
   A8 mini 81 deg HFOV, 51 deg VFOV (16:9 stream, calibrate!), only the
   central 85 % of the frame is trusted, and a 1 m QR must fit fully inside.
4. The drone stays `fence_buffer` metres inside the fence; outer lanes are
   pulled in further only while the camera still sees past the fence.
5. Heading is fixed for the whole sweep (nose along the lanes); every other
   lane is flown backwards. The nadir camera does not care, and there are no
   180 deg yaw turns.
6. The start corner is the one nearest the corridor exit (entry point).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass

import numpy as np

EARTH_R = 6378137.0
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Settings -- change these, not the code
# ---------------------------------------------------------------------------
@dataclass
class Settings:
    alt: float = 10.0            # search altitude AGL, m (report: ~10 m)
    speed: float = 2.0           # ground speed along the lanes, m/s
    fence_buffer: float = 3.0    # never closer than this to the fence, m
    qr_size: float = 1.0         # QR side length, m (from the rules)
    hfov_deg: float = 81.0       # A8 mini horizontal FOV
    vfov_deg: float = 51.0       # assumes 16:9 stream -- CALIBRATE
    usable_frac: float = 0.85    # trust only the central part of the image
    overlap: float = 0.25        # sidelap between neighbouring lanes
    edge_margin: float = 1.0     # camera must see this far past the fence, m
    stop_time: float = 2.0       # settle time at each waypoint, s (estimate)

    def footprint(self):
        """Ground area seen by the nadir camera: (across lanes, along lanes)."""
        return (2 * self.alt * math.tan(math.radians(self.hfov_deg / 2)),
                2 * self.alt * math.tan(math.radians(self.vfov_deg / 2)))

    def usable_half(self):
        """Half-size of the strip in which a whole QR is seen, (across, along)."""
        a, l = self.footprint()
        return ((a * self.usable_frac - self.qr_size) / 2,
                (l * self.usable_frac - self.qr_size) / 2)


# ---------------------------------------------------------------------------
# lat/lon <-> local metres
# ---------------------------------------------------------------------------
class LocalFrame:
    """Flat-earth conversion around (lat0, lon0); error < 1 cm over 100 m."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.k = math.cos(math.radians(lat0))

    def to_xy(self, lat, lon):
        return np.array([math.radians(lon - self.lon0) * EARTH_R * self.k,
                         math.radians(lat - self.lat0) * EARTH_R])

    def to_latlon(self, x, y):
        return (self.lat0 + math.degrees(y / EARTH_R),
                self.lon0 + math.degrees(x / (EARTH_R * self.k)))


# ---------------------------------------------------------------------------
# Small polygon helpers (convex fence)
# ---------------------------------------------------------------------------
def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ccw(p):
    p = np.asarray(p, float)
    return p if _area(p) > 0 else p[::-1].copy()


def _is_convex(p):
    d1 = np.roll(p, -1, 0) - p
    d2 = np.roll(d1, -1, 0)
    return bool(np.all(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] >= -1e-9))


def _inset(p, d):
    """Shrink a convex CCW polygon by d metres."""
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
        s = ((p2 - p1)[0] * t2[1] - (p2 - p1)[1] * t2[0]) / den
        out.append(p1 + s * t1)
    out = np.array(out)
    if _area(out) <= 0 or not _is_convex(out):
        raise ValueError(f"fence buffer {d} m is too big for this fence")
    return out


def _clip_x(y, poly):
    """x-range of the horizontal line at height y inside a convex polygon."""
    xs = []
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 - y) * (y2 - y) <= 0 and y1 != y2:
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return (min(xs), max(xs)) if xs else None


def _inside(P, poly):
    a, e = poly, np.roll(poly, -1, 0) - poly
    c = e[None, :, 0] * (P[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (P[:, None, 0] - a[None, :, 0])
    return np.all(c >= -1e-9, axis=1)


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------
class ZigzagPlan:
    """Builds the zigzag for a convex fence given as [(lat, lon), ...]."""

    def __init__(self, fence_latlon, entry_latlon=None, s: Settings = Settings()):
        self.s = s
        fence_latlon = [tuple(map(float, c)) for c in fence_latlon]
        if len(fence_latlon) < 3:
            raise ValueError("need at least 3 fence corners")
        self.geo = LocalFrame(*fence_latlon[0])
        fence = _ccw([self.geo.to_xy(*c) for c in fence_latlon])
        if not _is_convex(fence):
            raise ValueError("fence must be convex (corners in order around the area)")
        self.fence = fence

        # lane frame: u along the longest edge, v across it
        e = np.roll(fence, -1, 0) - fence
        i = int(np.argmax(np.linalg.norm(e, axis=1)))
        self.theta = math.atan2(e[i, 1], e[i, 0])
        self.u = np.array([math.cos(self.theta), math.sin(self.theta)])
        self.v = np.array([-self.u[1], self.u[0]])
        self.o = fence[i].copy()
        self.fence_l = self._to_l(fence)
        self.safe_l = _inset(self.fence_l, s.fence_buffer)

        self.entry = (self.geo.to_xy(*entry_latlon) if entry_latlon is not None
                      else fence.mean(0))
        self.half_across, self.half_along = s.usable_half()
        if self.half_across <= 0 or self.half_along <= 0:
            raise ValueError("QR too big for the camera footprint at this altitude")
        self._lanes()
        self._order()

    # local <-> lane frame
    def _to_l(self, xy):
        d = np.asarray(xy, float) - self.o
        return np.stack([d @ self.u, d @ self.v], -1)

    def _from_l(self, uv):
        uv = np.asarray(uv, float)
        return self.o + uv[..., :1] * self.u + uv[..., 1:2] * self.v

    @property
    def yaw_deg(self):
        """Heading for the whole sweep (0 = North, 90 = East)."""
        return (90.0 - math.degrees(self.theta)) % 360.0

    def _lanes(self):
        s = self.s
        vmin, vmax = self.fence_l[:, 1].min(), self.fence_l[:, 1].max()
        width = vmax - vmin
        inset = max(s.fence_buffer, min(self.half_across - s.edge_margin, width / 2))
        self.edge_gap = max(0.0, inset - self.half_across)   # strip never seen
        v0, v1 = vmin + inset, vmax - inset
        max_spacing = 2 * self.half_across * (1 - s.overlap)
        n = 1 if v1 - v0 < 1e-6 else math.ceil((v1 - v0) / max_spacing - 1e-9) + 1
        vs = np.linspace(v0, v1, n) if n > 1 else np.array([(v0 + v1) / 2])
        self.lanes = []
        for v in vs:
            r = _clip_x(v, self.safe_l)
            rf = _clip_x(v, self.fence_l)
            if r is None:
                continue
            # pull lane ends in while the camera still sees past the fence
            a = max(r[0], rf[0] + self.half_along - s.edge_margin)
            b = min(r[1], rf[1] - self.half_along + s.edge_margin)
            if b < a:
                a = b = (r[0] + r[1]) / 2
            self.lanes.append((v, a, b))
        self.spacing = float(np.diff(vs)[0]) if len(vs) > 1 else 0.0

    def _order(self):
        """Try the 4 possible corner starts, keep the one nearest the entry."""
        best = None
        n = len(self.lanes)
        for idx in (list(range(n)), list(range(n))[::-1]):
            for first_dir in (1, -1):
                pts = []
                for k, i in enumerate(idx):
                    v, a, b = self.lanes[i]
                    d = first_dir if k % 2 == 0 else -first_dir
                    seg = [(a, v), (b, v)] if d > 0 else [(b, v), (a, v)]
                    pts += [(i, seg[0], "LANE_START"), (i, seg[1], "LANE_END")]
                start = self._from_l(np.array(pts[0][1]))
                # rounded so near-ties always resolve the same way (plan == replot)
                cost = round(float(np.linalg.norm(start - self.entry)) * 2) / 2
                if best is None or cost < best[0]:
                    best = (cost, pts)
        self.waypoints = []           # dicts: n, kind, lane, x, y, lat, lon, alt
        for n_, (lane, uv, kind) in enumerate(best[1]):
            x, y = self._from_l(np.array(uv))
            lat, lon = self.geo.to_latlon(x, y)
            self.waypoints.append(dict(n=n_ + 1, kind=kind, lane=lane + 1, x=x, y=y,
                                       lat=lat, lon=lon, alt=self.s.alt))

    # ---------------------------------------------------------------- results
    def path_xy(self):
        return np.array([[w["x"], w["y"]] for w in self.waypoints])

    def length(self, from_entry=False):
        p = self.path_xy()
        if from_entry:
            p = np.vstack([self.entry, p])
        return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

    def time_s(self):
        return self.length() / self.s.speed + self.s.stop_time * len(self.waypoints)

    def coverage(self, track_xy=None, res=0.25):
        """Share of the fenced area where a whole QR is seen at least once,
        and the unseen points. Uses the planned path unless a track is given."""
        p = self._to_l(self.path_xy() if track_xy is None else track_xy)
        lo, hi = self.fence_l.min(0), self.fence_l.max(0)
        U, V = np.meshgrid(np.arange(lo[0] + res / 2, hi[0], res),
                           np.arange(lo[1] + res / 2, hi[1], res))
        P = np.stack([U.ravel(), V.ravel()], 1)
        P = P[_inside(P, _ccw(self.fence_l))]
        seen = np.zeros(len(P), bool)
        for a, b in zip(p, p[1:]):
            for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / res) + 1)):
                c = a + t * (b - a)
                seen |= (np.abs(P[:, 0] - c[0]) <= self.half_along) & \
                        (np.abs(P[:, 1] - c[1]) <= self.half_across)
        return float(seen.mean()), self._from_l(P[~seen])

    def summary(self):
        a, l = self.s.footprint()
        lines = [
            f"Field: {np.ptp(self.fence_l[:, 0]):.1f} m along x {np.ptp(self.fence_l[:, 1]):.1f} m across",
            f"Camera footprint at {self.s.alt:.0f} m: {a:.1f} m across x {l:.1f} m along "
            f"(QR fully visible in {2 * self.half_across:.1f} x {2 * self.half_along:.1f} m)",
            f"QR size on image: about {self.s.qr_size / (a / 1280):.0f} px wide at 1280 px stream",
            f"Lanes: {len(self.lanes)}, spacing {self.spacing:.2f} m, heading {self.yaw_deg:.1f} deg (fixed)",
            f"Path: {self.length():.1f} m (+{self.length(True) - self.length():.1f} m from entry), "
            f"about {self.time_s():.0f} s at {self.s.speed} m/s",
        ]
        if self.edge_gap > 0:
            lines.append(f"WARNING: a {self.edge_gap:.1f} m strip along the fence is never seen")
        return "\n".join(lines)

    # ---------------------------------------------------------------- files
    def save_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["n", "kind", "lane", "lat", "lon", "alt_rel_m", "x_east_m", "y_north_m",
                        "yaw_deg"])
            for p in self.waypoints:
                w.writerow([p["n"], p["kind"], p["lane"], f"{p['lat']:.8f}", f"{p['lon']:.8f}",
                            p["alt"], f"{p['x']:.2f}", f"{p['y']:.2f}", f"{self.yaw_deg:.1f}"])

    def save_mission_planner(self, path, home_latlon=None):
        """QGC WPL 110 file: takeoff, speed, fixed yaw, zigzag, RTL.
        For the fixed yaw to hold in AUTO set WP_YAW_BEHAVIOR = 0 in SITL."""
        hlat, hlon = home_latlon if home_latlon else self.geo.to_latlon(*self.entry)
        # (Mission Planner ignores row 0 on upload: home is wherever the drone is)
        rows = [(0, 1, 0, 16, 0, 0, 0, 0, hlat, hlon, 0)]
        rows.append((1, 0, 3, 22, 0, 0, 0, 0, 0, 0, self.s.alt))               # TAKEOFF
        rows.append((2, 0, 3, 178, 1, self.s.speed, -1, 0, 0, 0, 0))           # DO_CHANGE_SPEED
        rows.append((3, 0, 3, 115, self.yaw_deg, 30, 0, 0, 0, 0, 0))           # CONDITION_YAW abs
        for p in self.waypoints:                                              # WAYPOINT, 1 s hold
            rows.append((len(rows), 0, 3, 16, 1, 0.5, 0, 0, p["lat"], p["lon"], p["alt"]))
        rows.append((len(rows), 0, 3, 20, 0, 0, 0, 0, 0, 0, 0))                # RTL
        with open(path, "w") as f:
            f.write("QGC WPL 110\n")
            for r in rows:
                f.write("\t".join(str(r[i]) for i in range(3)) + "\t" + str(r[3]) + "\t" +
                        "\t".join(f"{v:.8f}" if i >= 8 and i <= 9 else f"{v:g}"
                                  for i, v in enumerate(r[4:], start=4)) + "\t1\n")

    def plot(self, path, track_xy=None, corridor_return_xy=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon

        cov, unseen = self.coverage(track_xy)
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.add_patch(Polygon(self.fence, closed=True, fc="#e8f2e4", ec="#2e7d32", lw=2.2,
                             label="geofence"))
        ax.add_patch(Polygon(self._from_l(self.safe_l), closed=True, fill=False, ec="#2e7d32",
                             lw=1, ls=":", label=f"{self.s.fence_buffer:.0f} m inside fence"))
        for k, (v, a, b) in enumerate(self.lanes):     # usable camera strip per lane
            strip = np.array([[a - self.half_along, v - self.half_across],
                              [b + self.half_along, v - self.half_across],
                              [b + self.half_along, v + self.half_across],
                              [a - self.half_along, v + self.half_across]])
            ax.add_patch(Polygon(self._from_l(strip), closed=True, fc="#1e88e5", alpha=0.10,
                                 ec="#1e88e5", lw=0.6, ls="--",
                                 label="camera strip (whole QR visible)" if k == 0 else None))
        if len(unseen):
            ax.scatter(unseen[:, 0], unseen[:, 1], s=2, c="#ff9800", label="never seen", zorder=2)
        p = self.path_xy()
        ax.plot(*np.vstack([self.entry, p[0]]).T, color="#6a1b9a", lw=1.5, ls="--", zorder=3)
        ax.plot(p[:, 0], p[:, 1], color="#0d47a1", lw=2.2, zorder=4, label="planned zigzag")
        for a, b in zip(p, p[1:]):
            m = (a + b) / 2
            ax.annotate("", xy=m + (b - a) * 0.04, xytext=m - (b - a) * 0.04,
                        arrowprops=dict(arrowstyle="-|>", color="#0d47a1", lw=1.5), zorder=5)
        for w in self.waypoints:
            ax.annotate(str(w["n"]), (w["x"], w["y"]), xytext=(6, 6), textcoords="offset points",
                        fontsize=10, fontweight="bold", color="#0d47a1", zorder=6)
            ax.plot(w["x"], w["y"], "o", color="#0d47a1", ms=6, zorder=6)
        ax.plot(*self.entry, "^", color="#6a1b9a", ms=11, zorder=6, label="entry (corridor exit)")
        if corridor_return_xy is not None:
            ax.plot(*corridor_return_xy, "v", color="#e65100", ms=11, zorder=6,
                    label="corridor return")
        if track_xy is not None:
            ax.plot(track_xy[:, 0], track_xy[:, 1], color="#d81b60", lw=1.2, zorder=5,
                    label="flown track (log)")
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.margins(0.06)
        ax.grid(alpha=0.25)
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        what = "flown" if track_xy is not None else "planned"
        ax.set_title(f"Zigzag search, {self.s.alt:.0f} m AGL, {len(self.lanes)} lanes @ "
                     f"{self.spacing:.1f} m, {self.length():.0f} m, ~{self.time_s():.0f} s "
                     f"at {self.s.speed} m/s, nose fixed at {self.yaw_deg:.0f} deg\n{what} coverage {cov:.1%} "
                     f"(area where a whole {self.s.qr_size:g} m QR is in view at least once)",
                     fontsize=11)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return cov


# ---------------------------------------------------------------------------
# Demo field = the competition diagram (40 m E-W x 30 m N-S, corridor on the
# west side). Placeholder location -- replace with the organiser geofence.
# ---------------------------------------------------------------------------
DEMO_ORIGIN = (11.07000, 76.94000)


def demo_field(entry_latlon=None):
    """Field from the diagram. With entry_latlon the whole layout is moved so
    that the corridor exit sits exactly there (e.g. the SITL drone position)."""
    if entry_latlon is None:
        g = LocalFrame(*DEMO_ORIGIN)
    else:
        g0 = LocalFrame(*entry_latlon)
        g = LocalFrame(*g0.to_latlon(1.0, -19.0))   # field corner relative to the exit
    corners = [g.to_latlon(x, y) for x, y in ((0, 0), (40, 0), (40, 30), (0, 30))]
    entry = g.to_latlon(-1.0, 19.0)      # green corridor exits on the west edge
    ret = g.to_latlon(-1.0, 11.0)        # orange return corridor
    return corners, entry, ret


def read_fence(path):
    pts = []
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            a, b = line.replace(",", " ").split()[:2]
            pts.append((float(a), float(b)))
    if len(pts) > 3 and pts[0] == pts[-1]:
        pts = pts[:-1]                 # closed polygon files repeat the first point
    return pts


def read_log(path, geo):
    xy = []
    with open(path) as f:
        for row in csv.DictReader(f):
            xy.append(geo.to_xy(float(row["lat"]), float(row["lon"])))
    return np.array(xy)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fence", help="fence file (lat,lon per line)")
    ap.add_argument("--entry", help="corridor exit 'lat,lon' (where the sweep should start)")
    ap.add_argument("--alt", type=float, default=Settings.alt)
    ap.add_argument("--speed", type=float, default=Settings.speed)
    ap.add_argument("--buffer", type=float, default=Settings.fence_buffer)
    ap.add_argument("--qr", type=float, default=Settings.qr_size)
    ap.add_argument("--log", help="flight_log.csv from fly_zigzag.py to overlay")
    ap.add_argument("--origin", help="'lat,lon' where the corridor exit is: moves the demo "
                                     "field there (use the SITL drone position)")
    a = ap.parse_args()

    ret_latlon = None
    if a.log and not a.entry:                      # entry = where the logged flight began
        with open(a.log) as f:
            r = next(csv.DictReader(f))
        a.entry = f"{r['lat']},{r['lon']}"
    if a.fence:
        fence = read_fence(a.fence)
        entry = tuple(map(float, a.entry.split(","))) if a.entry else None
    else:
        origin = tuple(map(float, a.origin.split(","))) if a.origin else None
        fence, entry, ret_latlon = demo_field(origin)
        if a.entry:
            entry = tuple(map(float, a.entry.split(",")))
    s = Settings(alt=a.alt, speed=a.speed, fence_buffer=a.buffer, qr_size=a.qr)
    plan = ZigzagPlan(fence, entry, s)
    print(plan.summary())
    print("\n n  kind        lane   lat           lon           x(m)    y(m)")
    for w in plan.waypoints:
        print(f"{w['n']:2d}  {w['kind']:10s}  {w['lane']:3d}  {w['lat']:.8f}  {w['lon']:.8f}"
              f"  {w['x']:6.2f}  {w['y']:6.2f}")

    track = read_log(a.log, plan.geo) if a.log else None
    ret_xy = plan.geo.to_xy(*ret_latlon) if ret_latlon else None
    cov = plan.plot(os.path.join(HERE, "zigzag_plot.png"), track, ret_xy)
    plan.save_csv(os.path.join(HERE, "zigzag_waypoints.csv"))
    plan.save_mission_planner(os.path.join(HERE, "zigzag_mission.waypoints"))
    print(f"\n{'Flown' if a.log else 'Planned'} coverage: {cov:.1%}")
    print("Saved zigzag_plot.png, zigzag_waypoints.csv, zigzag_mission.waypoints")


if __name__ == "__main__":
    main()
