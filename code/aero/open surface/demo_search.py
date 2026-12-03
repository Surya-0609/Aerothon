"""
Offline simulation of the delivery-zone search (no hardware needed).

  python3 demo_search.py            -> prints stats, writes search_scenarios.png

Scenarios
  A  empty 40x30 m area
  B  red zones known before the sweep (from the entry pre-scan)
  C  same red zones hidden; found by the camera during the sweep, validated
     over several frames, then the remaining path is re-planned (reactive)
The geofence is deliberately rotated 25 deg and given as lat/lon, exactly the
way the organisers will hand it over.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from search_planner import (CameraModel, LocalFrame, RedZoneMap, SearchParams,
                            SearchPlanner, ccw, convex_hull, poly_area)

# ---------------------------------------------------------------------------
# Test field: 40 x 30 m rectangle, rotated, as lat/lon (placeholder location)
# ---------------------------------------------------------------------------
LAT0, LON0 = 11.0700, 76.9400
geo = LocalFrame(LAT0, LON0)
rot = math.radians(25)
R = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
rect = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], float) @ R.T + [5, 5]
FENCE_LATLON = geo.to_geo(rect)                       # what management gives
CORRIDOR_EXIT = (np.array([-4.0, 15.0]) @ R.T + [5, 5])   # just outside short side

# Red zones (true ground truth, field frame before rotation)
ZONES_FIELD = [
    np.array([[17, 11], [23, 11], [23, 17], [17, 17]], float),        # centre
    np.array([[30, 24], [36, 24], [36, 30], [30, 30]], float),        # on the fence edge
]
ZONES = [z @ R.T + [5, 5] for z in ZONES_FIELD]


def make_planner(params=SearchParams()):
    fence_enu = geo.to_enu(FENCE_LATLON[:, 0], FENCE_LATLON[:, 1])
    return SearchPlanner(fence_enu, params, CameraModel())


# ---------------------------------------------------------------------------
# Sutherland-Hodgman clip (what part of a zone is inside the camera footprint)
# ---------------------------------------------------------------------------
def clip_poly(subject, clipper):
    clipper = ccw(clipper)
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        s = inp[-1]
        for e in inp:
            if side(e) >= 0:
                if side(s) < 0:
                    out.append(_isect(s, e, a, b))
                out.append(e)
            elif side(s) >= 0:
                out.append(_isect(s, e, a, b))
            s = e
    return np.array(out)


def _isect(p1, p2, a, b):
    d1, d2 = p2 - p1, b - a
    t = ((a[0] - p1[0]) * d2[1] - (a[1] - p1[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
    return p1 + t * d1


def footprint_enu(pl, pos):
    across, along = pl.cam.footprint(pl.p.alt)   # full image, not the usable part
    c = pl.to_lane(pos)
    r = np.array([[-along / 2, -across / 2], [along / 2, -across / 2],
                  [along / 2, across / 2], [-along / 2, across / 2]]) + c
    return pl.to_enu(r)


def dist_point_poly(p, poly):
    from search_planner import point_inside
    if point_inside(p, poly):
        return 0.0
    d = math.inf
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
        d = min(d, np.linalg.norm(p - (a + t * (b - a))))
    return d


# ---------------------------------------------------------------------------
# Closed-loop simulation with detection latency and braking
# ---------------------------------------------------------------------------
def observe(zone, fp):
    """Visible part of a zone in this frame (what bbox_to_ground reports)."""
    seen = clip_poly(list(zone), fp)
    if len(seen) < 3 or poly_area(ccw(seen)) < 0.3:
        return None
    return seen


def simulate(pl, start, hidden_zones, fps=10, latency=0.4, decel=1.5, gps_noise=0.0, seed=0):
    """Point-mass flight at constant speed. Red-zone results reach the planner
    `latency` s after the frame (video link + YOLO + validation). If the leg
    being flown is threatened, the copter brakes along its heading (worst
    case: it keeps going for the full stopping distance) before re-planning."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    pos = np.array(start, float)
    track = [pos.copy()]
    zmap = RedZoneMap(pl.fence)
    pending = []
    t, replans, stops, min_clear = 0.0, 0, 0, math.inf
    pl.report_position(pos)
    heading = np.zeros(2)
    bias = np.zeros(2)
    frame = 0
    while not pl.done() and t < 600:
        fp = footprint_enu(pl, pos)
        # `pos` is where the EKF thinks the drone is; the real drone is at
        # pos - off. off = slowly drifting GPS bias (std gps_noise, ~20 s
        # correlation) + per-frame jitter. A constant bias cancels (the zone is
        # mapped with the same bias the drone flies with); drift does not.
        bias = 0.995 * bias + math.sqrt(1 - 0.995 ** 2) * rng.normal(0, gps_noise, 2)
        off = bias + rng.normal(0, 0.1, 2)
        true_fp = footprint_enu(pl, pos - off)
        reds = [s + off for s in (observe(z, true_fp) for z in hidden_zones) if s is not None]
        frame += 1
        if zmap.integrate(fp, reds):
            pending.append((t + latency, zmap.zones()))
        for item in [p for p in pending if p[0] <= t]:
            pending.remove(item)
            threat = pl.set_red_zones(item[1], pos)
            if threat == "NOW":
                stops += 1
                stop = pl.p.speed ** 2 / (2 * decel)
                while stop > 0:
                    step = min(pl.p.speed * dt, stop)
                    pos = pos + heading * step
                    track.append(pos.copy())
                    pl.report_position(pos)
                    stop -= step
            if threat:
                pl.replan(pos)
                replans += 1
        tgt = pl.report_position(pos)
        if tgt is None:
            break
        d = tgt.xy - pos
        n = np.linalg.norm(d)
        step = pl.p.speed * dt
        heading = d / n if n > 1e-9 else heading
        pos = tgt.xy.copy() if n <= step else pos + heading * step
        track.append(pos.copy())
        for z in hidden_zones:
            min_clear = min(min_clear, dist_point_poly(pos - off, z))
        t += dt
    return np.array(track), replans, min_clear, t, stops


# ---------------------------------------------------------------------------
def draw(ax, pl, path, zones_known, title, cov_missing):
    f = np.vstack([pl.fence, pl.fence[:1]])
    ax.fill(f[:, 0], f[:, 1], color="#eef3ee", zorder=0)
    ax.plot(f[:, 0], f[:, 1], color="#2e7d32", lw=2, label="organiser geofence")
    s = pl.to_enu(pl.safe_l)
    s = np.vstack([s, s[:1]])
    ax.plot(s[:, 0], s[:, 1], color="#2e7d32", lw=1, ls=":", label="planner limit (inset)")
    for z in zones_known:
        zz = np.vstack([z, z[:1]])
        ax.fill(zz[:, 0], zz[:, 1], color="#e53935", alpha=0.75, zorder=2)
    for z in pl.redzones_l:
        from search_planner import buffer_convex
        b = pl.to_enu(buffer_convex(z, pl.p.redzone_buffer))
        b = np.vstack([b, b[:1]])
        ax.plot(b[:, 0], b[:, 1], color="#e53935", lw=1, ls="--", zorder=2)
    if len(cov_missing):
        ax.scatter(cov_missing[:, 0], cov_missing[:, 1], s=1, color="#ff9800", zorder=1,
                   label="not seen")
    ax.plot(path[:, 0], path[:, 1], color="#1565c0", lw=1.6, zorder=3, label="flown path")
    ax.plot(*path[0], "o", color="#1565c0", ms=6, zorder=4)
    ax.plot(*path[-1], "s", color="#1565c0", ms=6, zorder=4)
    ax.plot(*CORRIDOR_EXIT, "^", color="#6a1b9a", ms=9, zorder=4, label="corridor exit")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")


def main():
    results = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))

    # A: empty field
    pl = make_planner()
    pl.plan(CORRIDOR_EXIT, end_enu=CORRIDOR_EXIT)
    st = pl.stats()
    path, _, _, tA, _ = simulate(pl, CORRIDOR_EXIT, [])
    cov, miss = pl.coverage(path)
    results.append(("A empty", st, cov, None, 0))
    draw(axes[0], pl, path, [],
         f"A. Empty area: {st['lanes']} lanes @ {st['spacing_m']} m, path {st['path_m']} m,\n"
         f"~{st['time_s']} s at {pl.p.speed} m/s, coverage {cov:.1%}", miss)

    # B: zones known up front (pre-scan)
    pl = make_planner()
    for z in ZONES:
        pl.add_red_zone(z)
    pl.plan(CORRIDOR_EXIT, end_enu=CORRIDOR_EXIT)
    st = pl.stats()
    path, _, clr, tB, _ = simulate(pl, CORRIDOR_EXIT, [])
    clr = min(dist_point_poly(p, z) for p in path for z in ZONES)
    cov, miss = pl.coverage(path)
    results.append(("B pre-scanned", st, cov, clr, 0))
    draw(axes[1], pl, path, ZONES,
         f"B. Red zones known from entry pre-scan: path {st['path_m']} m, ~{st['time_s']} s,\n"
         f"coverage {cov:.1%} (outside red zones), min clearance {clr:.1f} m", miss)

    # C: zones discovered in flight
    pl = make_planner()
    pl.plan(CORRIDOR_EXIT, end_enu=CORRIDOR_EXIT)
    path, replans, clr, tC, stops = simulate(pl, CORRIDOR_EXIT, ZONES, gps_noise=0.3, seed=1)
    cov, miss = pl.coverage(path)
    L = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    results.append(("C reactive", {"path_m": round(L, 1), "time_s": round(tC, 1), "stops": stops,
                    "unreachable": len(pl.unreachable)}, cov, clr, replans))
    draw(axes[2], pl, path, ZONES,
         f"C. Red zones found in flight ({replans} re-plans, {stops} stops, 0.4 s latency):\n"
         f"path {L:.1f} m, {tC:.0f} s, coverage {cov:.1%}, min clearance {clr:.1f} m", miss)

    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    seen = dict(zip(l + l2, h + h2))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Delivery-zone zigzag search, 40 x 30 m, 10 m AGL, fixed yaw, "
                 "fence buffer 3 m, red-zone buffer 3 m", fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig("search_scenarios.png", dpi=130)

    for name, st, cov, clr, rp in results:
        print(f"{name:14s} {st}  coverage={cov:.3f}  clearance={clr}  replans={rp}")


if __name__ == "__main__":
    main()
