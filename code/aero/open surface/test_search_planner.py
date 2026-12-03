"""Unit checks for search_planner.py  ->  python3 test_search_planner.py"""
import math

import numpy as np

from search_planner import (CameraModel, LocalFrame, RedZoneMap, SearchParams, SearchPlanner,
                            accept_red_box, bbox_to_ground, buffer_convex, clip_line,
                            image_footprint, inset_convex, merge_close, pixel_to_ground,
                            point_inside, segment_hits)

cam = CameraModel()


def close(a, b, tol=1e-6):
    assert np.allclose(a, b, atol=tol), (a, b)


# --- geo round trip
g = LocalFrame(11.07, 76.94)
xy = g.to_enu([11.0703], [76.9404])[0]
close(g.to_geo(xy), [11.0703, 76.9404], 1e-9)
close(np.linalg.norm(g.to_enu([11.0709], [76.94])[0]), 0.0009 * math.pi / 180 * 6378137, 1e-3)

# --- convex helpers
sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
close(inset_convex(sq, 2).min(0), [2, 2])
close(inset_convex(sq, 2).max(0), [8, 8])
assert clip_line(np.array([-5.0, 5]), np.array([1.0, 0]), sq) == (5.0, 15.0)
assert segment_hits(np.array([-1.0, 5]), np.array([11.0, 5]), sq)
assert not segment_hits(np.array([-1.0, 11]), np.array([11.0, 11]), sq)
assert not segment_hits(np.array([0.0, 10]), np.array([10.0, 10]), inset_convex(buffer_convex(sq, 0), 0.01))
b = buffer_convex(sq, 3)
assert point_inside(np.array([-2.9, 5]), b) and not point_inside(np.array([-3.1, 5]), b)
assert len(merge_close([sq, sq + [11, 0]], 2.0)) == 1          # 1 m gap -> merged
assert len(merge_close([sq, sq + [14, 0]], 2.0)) == 2          # 4 m gap -> separate

# --- georeferencing (nadir, yaw 0 = image top points North)
c = pixel_to_ground(cam.img_w / 2, cam.img_h / 2, cam, (3, 4), 10, 0)
close(c, [3, 4])
across, along = cam.footprint(10)
tl = pixel_to_ground(0, 0, cam, (0, 0), 10, 0)
close(tl, [-across / 2, along / 2])                       # top-left = West-North
tr = pixel_to_ground(cam.img_w, 0, cam, (0, 0), 10, 90)   # yaw East: top -> East, right -> South
close(tr, [along / 2, -across / 2])
fwd = pixel_to_ground(cam.img_w / 2, cam.img_h / 2, cam, (0, 0), 10, 0, gimbal_pitch_deg=-45)
close(fwd, [0, 10])                                       # 45 deg down looks 10 m ahead
assert pixel_to_ground(cam.img_w / 2, 0, cam, (0, 0), 10, 0, gimbal_pitch_deg=0) is None

# --- planner footprint convention == georeferencing convention
fence = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], float)
pl = SearchPlanner(fence)
assert abs(pl.yaw_deg - 90) < 1e-9                        # lanes run East -> nose East
fp = image_footprint(cam, (20, 15), 10, pl.yaw_deg, border_px=0)
ext = fp.max(0) - fp.min(0)
close(ext, [along, across], 1e-6)                         # long image axis across lanes

# --- lane layout for the 40 x 30 m field
assert len(pl.lane_ys) == 3, pl.lane_ys
assert pl.lane_ys.min() >= 3 - 1e-9 and pl.lane_ys.max() <= 27 + 1e-9
pl.plan((-4, 15))
assert pl.stats()["unreachable_segments"] == 0
cov, _ = pl.coverage()
assert cov > 0.999, cov

# --- red zone splitting a lane: detour stays outside keep-out and inside fence
pl = SearchPlanner(fence)
z = np.array([[18, 12], [24, 12], [24, 18], [18, 18]], float)
pl.add_red_zone(z)
wps = pl.plan((-4, 15))
pts = [w.xy for w in wps]
ko = inset_convex(buffer_convex(z, pl.p.redzone_buffer), 0.01)
assert not any(segment_hits(a, c, ko) for a, c in zip(pts, pts[1:]))
assert all(point_inside(p, pl.to_enu(pl.safe_l), -1e-6) for p in pts)

# --- zone against the fence: bypass must take the open side
pl = SearchPlanner(fence)
z = np.array([[18, 24], [24, 24], [24, 30], [18, 30]], float)   # touches North fence
pl.add_red_zone(z)
pts = [w.xy for w in pl.plan((-4, 15))]
ko = inset_convex(buffer_convex(z, pl.p.redzone_buffer), 0.01)
assert not any(segment_hits(a, c, ko) for a, c in zip(pts, pts[1:]))

# --- resume after interruption keeps swept progress
pl = SearchPlanner(fence)
pl.plan((-4, 15))
p = pl.wps[0].xy.copy()
while pl.wps[pl.idx].kind != "SWEEP_END":
    pl.report_position(pl.wps[pl.idx].xy)
start = pl.wps[pl.idx - 1].xy
end = pl.wps[pl.idx].xy
mid = start + 0.5 * (end - start)
for f in np.linspace(0, 0.5, 20):
    pl.report_position(start + f * (end - start))
lane = pl.wps[pl.idx].lane
pl.replan(mid + np.array([0, 6]))          # e.g. went off to verify a QR candidate
first_sweep = next(w for w in pl.wps if w.kind == "SWEEP_START")
close(first_sweep.xy, mid, 0.3)            # resumes where it left the lane

# --- red-zone map: multi-frame confirmation, extension across cut edge, shrink
m = RedZoneMap(fence)
zone = np.array([[20, 20], [24, 20], [24, 24], [20, 24]], float)
fp1 = np.array([[10, 10], [22, 10], [22, 30], [10, 30]], float)   # sees zone x 20..22 only
seen = np.array([[20, 20], [22, 20], [22, 24], [20, 24]], float)
m.integrate(fp1, [seen]); m.integrate(fp1, [seen])
assert m.zones() == []                                  # 2 frames: not yet confirmed
m.integrate(fp1, [seen])
zz = m.zones()
assert len(zz) == 1 and zz[0][:, 0].max() > 24.5        # extended across the cut edge
fp2 = np.array([[15, 10], [30, 10], [30, 30], [15, 30]], float)
for _ in range(3):
    m.integrate(fp2, [zone])
zz = m.zones()
assert len(zz) == 1 and 23.9 <= zz[0][:, 0].max() <= 24.6, zz[0]   # shrinks to the truth
m2 = RedZoneMap(fence)
for k in range(10):                                      # flickering false positive
    m2.integrate(fp1, [seen] if k % 4 == 0 else [])
assert m2.zones() == []

assert accept_red_box((0, 0, 40, 40), 0.9) and not accept_red_box((0, 0, 400, 10), 0.9)
assert not accept_red_box((0, 0, 10, 10), 0.9)
print("all checks passed")
