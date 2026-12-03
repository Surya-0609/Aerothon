"""
path_planner.py  --  the search pattern, computed in metres first.

  python path_planner.py                 # plan, print, check, write output/ files
  python path_planner.py --known-zones   # also plan around config.KNOWN_RED_ZONES (dry-run / sim only)
  python path_planner.py --track output/flight_log.csv   # overlay a flown track on plan.png

Steps
 1. Fence (LOCAL or LATLON) -> LOCAL metres. Inset it by FENCE_BUFFER_M (the planner's soft fence).
 2. Long axis = long side of the fence's minimum-area rectangle. Start edge = short side nearest HOME.
    u = into the field across the start edge, lanes run along u. Start corner = LEFT corner as seen
    standing on the start edge facing u; lanes step to the right (L->R) by the camera-derived spacing.
 3. Boustrophedon order, yaw held constant (= heading of u) for the whole search, so the image
    width is always across-track and the body "right" is the sweep direction.
 4. After the last lane: safe exit point on the inset edge nearest HOME (route and RTL line clear of
    every keep-out), then RTL.
plan_from() re-plans the REST of the mission from any saved path state around the zones in the map;
the avoidance state machine calls it after every bypass and whenever the zone map changes.
"""
import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass, field as dfield

import numpy as np

import geo_utils as G
from camera import Camera

KINDS_SEARCH = ("lane", "bypass_shift", "bypass_parallel", "bypass_return")


class PlanError(RuntimeError):
    pass


# =====================================================================================
# Data
# =====================================================================================
@dataclass
class Lane:
    idx: int
    c: float          # lateral position along the sweep vector w (m from the planning origin)
    s0: float         # along-u interval inside the inset fence
    s1: float


@dataclass
class Resume:
    """Saved path state: continue lane `lane` from field-s `s` in direction `d` (+1 along u).
    s None -> start the lane at whichever end is nearest. lane == n_lanes -> only the exit is left.
    fresh -> treat s like a lane start (a zone covering it moves the start, no bypass)."""
    lane: int
    s: float = None
    d: int = 1
    fresh: bool = True


@dataclass
class Leg:
    kind: str                 # transit, lane, bypass_shift, bypass_parallel, bypass_return, connector, backout, exit
    pts: np.ndarray           # polyline, LOCAL metres
    speed: float
    lane: int = None
    resume_here: Resume = None    # rest of the plan from the START of this leg
    resume_after: Resume = None   # rest of the plan after this leg
    note: str = ""

    @property
    def length(self):
        return G.polyline_length(self.pts)


@dataclass
class Bypass:
    kind: str                 # detour | detour_end | truncate_end | start_blocked | nofit
    side: int = 0             # +1 = toward body-right (vy > 0), -1 = toward body-left (vy < 0)
    c_off: float = 0.0        # lateral offset of the parallel line (m, along body-right) from the lane
    s_enter: float = 0.0      # field-s where the shift starts
    s_exit: float = 0.0       # field-s where the shift back happens (beyond the keep-out)
    s_stop: float = 0.0       # field-s to stop at on the lane (truncate / nofit)
    s_resume: float = 0.0     # start_blocked: new lane start
    obstacle: np.ndarray = None
    zone_offset: float = 0.0  # zone centre lateral offset from the lane (m, + = right of image)
    position: str = ""        # LEFT / CENTRE / RIGHT (zone position in the image)
    reason: str = ""


# =====================================================================================
# Field + lanes
# =====================================================================================
class Field:
    def __init__(self, cfg, camera=None):
        self.cfg = cfg
        self.frame = G.FieldFrame(cfg.HOME_LAT, cfg.HOME_LON, cfg.HOME_LOCAL_M, cfg.FIELD_X_HEADING_DEG)
        if cfg.FENCE_INPUT == "LOCAL":
            fence = np.array(cfg.FENCE_LOCAL_M, float)
        else:
            fence = self.frame.latlon_to_local(np.array(cfg.FENCE, float))
        fence = G.remove_duplicate_points(fence)
        if len(fence) < 3 or G.area(fence) < 1.0:
            raise PlanError("fence has (almost) no area -- check the corners")
        if not G.is_convex(fence):
            raise PlanError("fence must be convex (corners in order around the field, no dents)")
        self.fence_input_order = fence
        self.fence = G.ensure_ccw(fence)
        self.inset = G.inset_convex(self.fence, cfg.FENCE_BUFFER_M)
        if len(self.inset) < 3:
            raise PlanError(f"FENCE_BUFFER_M = {cfg.FENCE_BUFFER_M} m leaves nothing of the field")
        self.bypass_region = G.inset_convex(self.fence, cfg.BYPASS_FENCE_BUFFER_M)
        self.home = np.array(cfg.HOME_LOCAL_M, float)
        self.cam = camera or Camera.load(cfg.CALIBRATION_DIR)
        self._axes()
        self._lanes()

    def _axes(self):
        cfg = self.cfg
        ang, (la, lb), rect = G.min_area_rect(self.fence)
        e = np.array([math.cos(ang), math.sin(ang)])
        long_dir = e if la >= lb else G.left_of(e)
        self.long_len, self.short_len = max(la, lb), min(la, lb)
        cen = G.centroid(self.fence)
        c1 = self.fence_input_order[0]                 # FENCE point 1, as typed
        if cfg.START_EDGE == "point1":
            # lanes run along the long side, starting on the short edge that touches point 1
            u = long_dir if (cen - c1) @ long_dir > 0 else -long_dir
            self.start_edge_desc = "short edge at FENCE point 1"
        elif cfg.START_EDGE == "auto":
            # the two short sides of the rectangle; pick the one nearest HOME
            cands = [long_dir, -long_dir]          # u candidates (into the field)
            def edge_mid(u):
                ext = (self.fence - cen) @ u
                return cen + ext.min() * u          # middle of the side we enter across
            u = min(cands, key=lambda uu: np.linalg.norm(edge_mid(uu) - self.home))
            self.start_edge_desc = "auto (short edge nearest HOME)"
        else:
            i = int(cfg.START_EDGE)
            a, b = self.fence_input_order[i], self.fence_input_order[(i + 1) % len(self.fence_input_order)]
            t = G.unit(b - a)
            u = G.left_of(t) if G.point_in_convex(self.fence, (a + b) / 2 + 0.01 * G.left_of(t)) else G.right_of(t)
            self.start_edge_desc = f"fence edge {i}"
        self.u = G.unit(u)
        self.rb = G.right_of(self.u)                         # body right (yaw = heading of u)
        if cfg.START_EDGE == "point1":                       # sweep away from point 1 -> lane 1 is beside it
            self.sweep = "L->R" if (cen - c1) @ self.rb > 0 else "R->L"
            self.start_corner = "point 1 (" + ("LEFT" if self.sweep == "L->R" else "RIGHT") + ")"
        else:
            self.sweep, self.start_corner = cfg.SWEEP_DIRECTION, cfg.START_CORNER
        self.w = self.rb if self.sweep == "L->R" else -self.rb   # sweep vector
        s_all = self.fence @ self.u
        c_all = self.fence @ self.w
        self.origin = self.u * s_all.min() + self.w * c_all.min()   # start corner of the fence bbox
        self.yaw_deg = self.frame.heading_deg(self.u)

    def sc(self, p):
        q = np.asarray(p, float) - self.origin
        return np.stack([q @ self.u, q @ self.w], axis=-1)

    def pt(self, s, c):
        return self.origin + s * self.u + c * self.w

    def _lanes(self):
        cfg = self.cfg
        self.max_spacing, self.eff_across, self.eff_along = self.cam.lane_spacing(
            cfg.SEARCH_ALT_M, cfg.CAMERA_USABLE_FRACTION, cfg.QR_SIZE_M, cfg.LANE_OVERLAP)
        if self.max_spacing <= 0.5:
            raise PlanError("camera footprint too small at SEARCH_ALT_M for this QR size")
        region = self.fence if cfg.COVERAGE_REGION == "FENCE" else self.inset
        cr = (region - self.origin) @ self.w
        ci = (self.inset - self.origin) @ self.w
        R0, R1, I0, I1 = cr.min(), cr.max(), ci.min(), ci.max()
        half = self.eff_across / 2.0
        c_first, c_last = max(I0, R0 + half), min(I1, R1 - half)
        if c_last <= c_first + 1e-6:
            cs = [float(np.clip((R0 + R1) / 2, I0, I1))]
        else:
            n = int(math.ceil((c_last - c_first) / self.max_spacing - 1e-9)) + 1
            forced = int(getattr(cfg, "LANE_COUNT", 0) or 0)     # 0 = as few as the camera allows
            if forced:
                if forced < n:
                    raise PlanError(f"LANE_COUNT {forced}: the camera needs at least {n} lanes at SEARCH_ALT_M")
                n = forced
            cs = list(np.linspace(c_first, c_last, n))
        self.lane_spacing = (cs[1] - cs[0]) if len(cs) > 1 else 0.0
        self.lanes = []
        for i, c in enumerate(cs):
            p = self.origin + c * self.w
            r = G.clip_line_convex(p, self.u, self.inset)
            if r is None or r[1] - r[0] < 0.5:
                raise PlanError(f"lane {i + 1} (c = {c:.2f} m) falls outside the inset fence")
            self.lanes.append(Lane(i, float(c), float(r[0]), float(r[1])))

    # ---- lane helpers ------------------------------------------------------------------
    def lane_pt(self, i, s):
        return self.pt(s, self.lanes[i].c)

    def lane_start_s(self, i, d):
        L = self.lanes[i]
        return L.s0 if d > 0 else L.s1

    def lane_end_s(self, i, d):
        L = self.lanes[i]
        return L.s1 if d > 0 else L.s0

    def lane_frame(self, i, d):
        """Leg frame of lane i flown in direction d: s_leg = d * s_field, lateral = body right."""
        return G.LegFrame(self.origin + self.lanes[i].c * self.w, d * self.u, self.rb)

    def in_inset(self, p, tol=0.05):
        return bool(G.point_in_convex(self.inset, p, tol=tol))

    def in_bypass(self, p, tol=0.05):
        """Inside the region a red-zone bypass line may use (fence minus BYPASS_FENCE_BUFFER_M)."""
        return bool(G.point_in_convex(self.bypass_region, p, tol=tol))

    def region_with(self, *pts):
        """Routing region: the inset fence, grown (convex hull) to include points outside it
        (HOME, or a drone slightly outside the inset)."""
        extra = [np.asarray(p, float) for p in pts if p is not None and not self.in_inset(p, tol=0.0)]
        return self.inset if not extra else G.convex_hull(np.vstack([self.inset] + extra))


# =====================================================================================
# Bypass geometry (shared by the live state machine and the pre-planner)
# =====================================================================================
def side_preference(zone_offset, band, sweep):
    """Flowchart step 4. zone_offset = lateral offset of the zone centre from the lane (m,
    + = right of the image). Returns (position, preferred side: +1 right / -1 left)."""
    if zone_offset > band:
        return "RIGHT", -1                 # zone on the right -> LEFT bypass (vy < 0)
    if zone_offset < -band:
        return "LEFT", +1                  # zone on the left -> RIGHT bypass (vy > 0)
    return "CENTRE", (-1 if sweep == "L->R" else +1)


def _first_hit(fld, i, d, s_from_f, keepouts):
    """Keep-outs crossing lane i ahead of s_from (field s), merged when they overlap."""
    L = fld.lanes[i]
    s_end = fld.lane_end_s(i, d)
    a, b = fld.lane_pt(i, s_from_f), fld.lane_pt(i, s_end)
    if np.linalg.norm(b - a) < 1e-6:
        return None
    hits = []
    for k in keepouts:
        r = G.clip_segment_convex(a, b, k)
        # also catch a keep-out that already contains the start point
        if r is None and not G.point_in_convex(k, a, tol=-1e-6):
            continue
        t0 = 0.0 if r is None else r[0]
        hits.append((t0, k))
    if not hits:
        return None
    hits.sort(key=lambda h: h[0])
    return hits


def lane_bypass(fld, i, d, s_from_f, keepouts, fresh, cfg):
    """Decide how lane i (direction d) gets past the first keep-out ahead of s_from.
    All distances in metres from the zone polygon; fence check = inset polygon."""
    hits = _first_hit(fld, i, d, s_from_f, keepouts)
    if hits is None:
        return None
    LF = fld.lane_frame(i, d)
    s_from = d * s_from_f
    s_end = d * fld.lane_end_s(i, d)
    ex, cl = cfg.DETOUR_EXTRA_M, max(cfg.DETOUR_EXTRA_M, cfg.CLEAR_EXTRA_M)
    group = [hits[0][1]]
    for _ in range(6):
        O = G.convex_hull(np.vstack(group))
        Osc = LF.to_sc(O)
        # where the obstacle crosses the lane line (c = 0)
        line_r = G.clip_line_convex(LF.to_local(0.0, 0.0), LF.d, O)
        if line_r is None:
            line_r = (Osc[:, 0].min(), Osc[:, 0].max())
        ls0, ls1 = line_r
        zone_off = float(G.centroid(Osc)[1])
        pos, pref = side_preference(zone_off, cfg.AVOID_CENTRE_BAND_M, fld.sweep)
        # lane start inside the keep-out (zone at the lane start / at the turn)
        if fresh and ls0 - ex <= s_from + 1e-6:
            s_res = ls1 + cl
            return Bypass("start_blocked", s_resume=d * s_res, obstacle=O, zone_offset=zone_off, position=pos,
                          s_stop=d * s_from,
                          reason=f"zone covers the lane start; lane starts {s_res - s_from:.1f} m later")
        # zone covers the lane end -> nothing to come back to: either finish the lane on the
        # detour line (if it fits) or end the lane at the keep-out
        to_end = ls1 + cl >= s_end - 0.3
        options = []
        for side in (pref, -pref):
            c_off = (Osc[:, 1].max() + ex) if side > 0 else (Osc[:, 1].min() - ex)
            lo, hi = sorted((0.0, c_off))
            strip = G.clip_polygon_halfplane(Osc, np.array([0.0, 1.0]), lo)
            strip = G.clip_polygon_halfplane(strip, np.array([0.0, -1.0]), -hi) if len(strip) else strip
            if len(strip) == 0:
                strip = Osc
            s_in = strip[:, 0].min() - ex
            s_out = s_end if to_end else strip[:, 0].max() + cl
            p_in, p_out = LF.to_local(s_in, c_off), LF.to_local(s_out, c_off)
            fits = fld.in_bypass(p_in) and fld.in_bypass(p_out) and (to_end or s_out < s_end) and s_in < s_out
            options.append((side, c_off, s_in, s_out, fits, p_in, p_out))
        chosen = next((o for o in options if o[4]), None)
        if chosen is None:
            if to_end:
                return Bypass("truncate_end", s_stop=d * max(s_from, ls0 - ex), obstacle=O, zone_offset=zone_off,
                              position=pos, reason="zone covers the lane end; lane ends at the keep-out")
            return Bypass("nofit", s_stop=d * max(s_from, ls0 - ex), obstacle=O, zone_offset=zone_off, position=pos,
                          reason="neither side fits inside the fence; lane part skipped")
        side, c_off, s_in, s_out, _, p_in, p_out = chosen
        detour = np.array([LF.to_local(s_in, 0.0), p_in, p_out] + ([] if to_end else [LF.to_local(s_out, 0.0)]))
        extra = [k for k in keepouts if not any(k is g for g in group) and G.dist_polyline_polygon(detour, k) <= 1e-6]
        if not extra:
            switched = side != pref
            why = (f"zone {pos} of image -> {'RIGHT' if side > 0 else 'LEFT'} bypass"
                   + (" to the lane end" if to_end else "")
                   + (" (preferred side crosses the fence, switched)" if switched else ""))
            return Bypass("detour_end" if to_end else "detour", side=side, c_off=c_off, s_enter=d * s_in,
                          s_exit=d * s_out, obstacle=O, zone_offset=zone_off, position=pos, reason=why)
        group += extra
    return Bypass("nofit", s_stop=d * s_from, obstacle=O, reason="could not separate the keep-outs")


# =====================================================================================
# Planning the rest of the mission from a saved state
# =====================================================================================
@dataclass
class PlanResult:
    legs: list
    notes: list = dfield(default_factory=list)
    blocked: list = dfield(default_factory=list)     # (lane, s_from, s_to, reason)
    exit_pt: np.ndarray = None


def _lane_leg(fld, i, d, sa, sb, cfg, note=""):
    return Leg("lane", np.array([fld.lane_pt(i, sa), fld.lane_pt(i, sb)]), cfg.SEARCH_SPEED_MS, lane=i,
               resume_here=Resume(i, sa, d, fresh=False), resume_after=Resume(i, sb, d, fresh=False), note=note)


def plan_from(fld, pos, resume, keepouts, cfg, first_kind="connector"):
    """Legs from `pos` to the RTL point, continuing the search from `resume`."""
    res = PlanResult([])
    cur = np.asarray(pos, float)
    n = len(fld.lanes)
    i = resume.lane
    s, d, fresh = resume.s, resume.d, resume.fresh
    conn_kind = first_kind
    while i < n:
        if s is None:
            p0, p1 = fld.lane_pt(i, fld.lanes[i].s0), fld.lane_pt(i, fld.lanes[i].s1)
            d = 1 if np.linalg.norm(cur - p0) <= np.linalg.norm(cur - p1) else -1
            s, fresh = fld.lane_start_s(i, d), True
        s_end = fld.lane_end_s(i, d)
        lane_legs, backout_to = [], None
        for _ in range(20):
            if d * (s_end - s) < 0.05:
                break
            b = lane_bypass(fld, i, d, s, keepouts, fresh, cfg)
            if b is None:
                lane_legs.append(_lane_leg(fld, i, d, s, s_end, cfg))
                break
            res.notes.append(f"lane {i + 1}: {b.reason}")
            if b.kind == "start_blocked":
                if d * (s_end - b.s_resume) < 0.5:
                    res.blocked.append((i, s, s_end, "whole lane inside the keep-out"))
                    s = s_end
                    break
                res.blocked.append((i, s, b.s_resume, "lane start inside the keep-out (approached around it)"))
                s = b.s_resume
                continue
            s_to = b.s_enter if b.kind in ("detour", "detour_end") else b.s_stop
            if d * (s_to - s) > 0.05:
                lane_legs.append(_lane_leg(fld, i, d, s, s_to, cfg))
            if b.kind == "detour":
                LF = fld.lane_frame(i, d)
                sin, sout = d * b.s_enter, d * b.s_exit
                p_a, p_b = LF.to_local(sin, 0.0), LF.to_local(sin, b.c_off)
                p_c, p_d = LF.to_local(sout, b.c_off), LF.to_local(sout, 0.0)
                r_after = Resume(i, b.s_exit, d, fresh=True)
                lane_legs += [
                    Leg("bypass_shift", np.array([p_a, p_b]), cfg.AVOID_VY_MS, i, r_after, r_after, b.reason),
                    Leg("bypass_parallel", np.array([p_b, p_c]), cfg.DETOUR_SPEED_MS, i, r_after, r_after, b.reason),
                    Leg("bypass_return", np.array([p_c, p_d]), cfg.AVOID_VY_MS, i, r_after,
                        Resume(i, b.s_exit, d, fresh=False), b.reason),
                ]
                s, fresh = b.s_exit, False
                continue
            if b.kind == "detour_end":
                LF = fld.lane_frame(i, d)
                sin, sout = d * b.s_enter, d * b.s_exit
                p_a, p_b, p_c = LF.to_local(sin, 0.0), LF.to_local(sin, b.c_off), LF.to_local(sout, b.c_off)
                r_next = Resume(i + 1, None)
                lane_legs += [
                    Leg("bypass_shift", np.array([p_a, p_b]), cfg.AVOID_VY_MS, i, r_next, r_next, b.reason),
                    Leg("bypass_parallel", np.array([p_b, p_c]), cfg.DETOUR_SPEED_MS, i, r_next, r_next, b.reason),
                ]
                res.blocked.append((i, b.s_enter, s_end, "lane end inside the keep-out (flown on the detour line)"))
                s = s_end
                break
            if b.kind == "truncate_end":
                res.blocked.append((i, b.s_stop, s_end, "lane end inside the keep-out (lane ends there)"))
                s = s_end
                break
            if b.kind == "nofit":
                res.blocked.append((i, b.s_stop, s_end, b.reason))
                backout_to = fld.lane_start_s(i, d)
                break
        if not lane_legs and backout_to is not None and d * (backout_to - fld.sc(cur)[0]) < -0.5:
            back = np.array([cur, fld.lane_pt(i, backout_to)])
            nxt = Resume(i + 1, None)
            res.legs.append(Leg("backout", back, cfg.TRANSIT_SPEED_MS, i, nxt, nxt,
                                "neither side fits: back out along the lane"))
            cur = back[-1]
        if lane_legs:
            target = lane_legs[0].pts[0]
            route = _route(fld, cur, target, keepouts, cfg)
            if route is None:
                res.blocked.append((i, s, s_end, "lane unreachable"))
                res.notes.append(f"lane {i + 1}: unreachable around the keep-out, skipped")
            else:
                if len(route) > 1 and G.polyline_length(route) > 0.05:
                    r0 = lane_legs[0].resume_here
                    rk = Resume(r0.lane, r0.s, r0.d, fresh=True) if lane_legs[0].kind == "lane" else r0
                    res.legs.append(Leg(conn_kind, route, cfg.TRANSIT_SPEED_MS, i, rk, rk))
                res.legs += lane_legs
                cur = lane_legs[-1].pts[-1]
                if backout_to is not None:
                    back = np.array([cur, fld.lane_pt(i, backout_to)])
                    nxt = Resume(i + 1, None)
                    res.legs.append(Leg("backout", back, cfg.TRANSIT_SPEED_MS, i, nxt, nxt,
                                        "neither side fits: back out along the lane"))
                    cur = back[-1]
        conn_kind = "connector"
        i, s, fresh = i + 1, None, True
    # exit + RTL
    ex = choose_exit(fld, cur, keepouts, cfg)
    if ex is None:
        raise PlanError("no safe exit point / RTL line clear of the red zone")
    exit_pt, route = ex
    res.exit_pt = exit_pt
    if route is not None and G.polyline_length(route) > 0.05:
        rk = Resume(n)
        res.legs.append(Leg("exit", route, cfg.RETURN_SPEED_MS, None, rk, rk, "to the safe exit point"))
    return res


def _route(fld, a, b, keepouts, cfg):
    if all(G.clip_segment_convex(a, b, k) is None for k in keepouts):
        return np.array([a, b])
    return G.route_around(a, b, fld.region_with(a, b), keepouts, clearance=cfg.DETOUR_EXTRA_M)


def rtl_line_clear(fld, p, keepouts):
    return all(G.clip_segment_convex(p, fld.home, k) is None for k in keepouts)


def choose_exit(fld, cur, keepouts, cfg):
    """Exit point on the inset edge nearest HOME whose route and RTL line are clear."""
    if not cfg.RETURN_VIA_SAFE_EXIT and rtl_line_clear(fld, cur, keepouts):
        return cur, None
    pts = G.sample_polyline(np.vstack([fld.inset, fld.inset[:1]]), 0.5)
    order = np.argsort(np.linalg.norm(pts - fld.home, axis=1))
    for k in order:
        p = pts[k]
        if any(G.signed_distance_convex(ko, p) < cfg.DETOUR_EXTRA_M for ko in keepouts):
            continue
        if not rtl_line_clear(fld, p, keepouts):
            continue
        route = _route(fld, cur, p, keepouts, cfg)
        if route is not None:
            return p, route
    return None


def initial_plan(fld, cfg, keepouts=()):
    """HOME -> lane 1 start (transit) -> lanes -> exit. Takeoff/climb happen at HOME before this."""
    r = plan_from(fld, fld.home, Resume(0, fld.lane_start_s(0, 1), 1, True), list(keepouts), cfg, first_kind="transit")
    return r


# =====================================================================================
# Coverage
# =====================================================================================
def qr_test_points(fld, outers=(), step=0.5):
    region = fld.fence if fld.cfg.COVERAGE_REGION == "FENCE" else fld.inset
    lo, hi = region.min(axis=0), region.max(axis=0)
    xs, ys = np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step)
    P = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    P = P[G.point_in_convex(region, P)]
    for o in outers:
        P = P[~G.point_in_convex(o, P)]
    return P


def coverage_from_rects(fld, samples, cfg, alt=None, points=None):
    """Planned coverage: samples (N,2) on the path with yaw = fld.yaw. A QR centre is covered if it
    is inside the usable footprint shrunk by half a QR."""
    alt = alt or cfg.SEARCH_ALT_M
    P = qr_test_points(fld) if points is None else points
    _, eff_across, eff_along = fld.cam.lane_spacing(alt, cfg.CAMERA_USABLE_FRACTION, cfg.QR_SIZE_M, 0.0)
    covered = np.zeros(len(P), bool)
    for q in samples:
        dlt = P - q
        a = np.abs(dlt @ fld.u)
        c = np.abs(dlt @ fld.rb)
        covered |= (a <= eff_along / 2) & (c <= eff_across / 2)
    return covered, P


def coverage_from_footprints(footprints, points, shrink):
    covered = np.zeros(len(points), bool)
    for fp in footprints:
        if fp is None:
            continue
        poly = G.inset_convex(fp, shrink)
        if len(poly) < 3:
            continue
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        sel = np.all((points >= lo) & (points <= hi), axis=1) & ~covered
        if sel.any():
            idx = np.where(sel)[0]
            covered[idx[G.point_in_convex(poly, points[idx])]] = True
    return covered


# =====================================================================================
# Summary, checks, files
# =====================================================================================
def legs_polyline(legs):
    pts = []
    for L in legs:
        for p in L.pts:
            if not pts or np.linalg.norm(p - pts[-1]) > 1e-6:
                pts.append(p)
    return np.array(pts)


def check_plan(fld, res, cfg, keepouts=(), verbose=True):
    """Fail loudly: lane outside the inset fence, path inside a keep-out, coverage too low."""
    problems = []
    for L in res.legs:
        if L.kind in KINDS_SEARCH + ("connector", "backout", "exit"):
            inside = fld.in_bypass if L.kind.startswith("bypass") else fld.in_inset
            for p in L.pts:
                if not inside(p, tol=0.05):
                    problems.append(f"{L.kind} point ({p[0]:.2f}, {p[1]:.2f}) is outside the allowed fence inset")
        for k in keepouts:
            if any(G.clip_segment_convex(L.pts[j], L.pts[j + 1], k) is not None for j in range(len(L.pts) - 1)):
                problems.append(f"{L.kind} leg enters a red-zone keep-out")
    budget, seen, stop = stop_budget(fld, cfg)
    if budget < 0:
        problems.append(f"stopping budget {budget:+.2f} m: at SEARCH_ALT_M = {cfg.SEARCH_ALT_M} m the camera sees a "
                        f"zone only {seen:.2f} m ahead, less than border + REDZONE_SAFETY_MARGIN_M + stopping "
                        f"distance -> fly higher (>= {min_safe_alt(fld, cfg):.1f} m at {cfg.SEARCH_SPEED_MS} m/s) "
                        f"or slower")
    samples = G.sample_polyline(legs_polyline([L for L in res.legs if L.kind != "transit"]), 0.5)
    covered, P = coverage_from_rects(fld, samples, cfg)
    pct = 100.0 * covered.mean()
    if pct < cfg.COVERAGE_MIN_PCT and not res.blocked:
        problems.append(f"coverage {pct:.1f} % < COVERAGE_MIN_PCT {cfg.COVERAGE_MIN_PCT} %")
    return problems, pct


def stop_budget(fld, cfg):
    """How much room is left when a zone first appears at the top edge of the image."""
    _, along = fld.cam.footprint_m(cfg.SEARCH_ALT_M)
    v = cfg.SEARCH_SPEED_MS
    react = cfg.CONFIRM_FRAMES / cfg.DETECT_FPS_EXPECTED + cfg.VIDEO_LATENCY_S + 1.0 / cfg.CONTROL_RATE_HZ + 0.2
    first_seen = along / 2 - 0.5      # 0.5 m of a 45-deg corner must be visible to confirm
    stop = v * react + v * v / (2 * cfg.FC_DECEL_MS2)
    return first_seen - cfg.RED_BORDER_M - cfg.REDZONE_SAFETY_MARGIN_M - stop, first_seen, stop


def min_safe_alt(fld, cfg):
    """Lowest SEARCH_ALT_M with a positive stopping budget at the configured speed."""
    v = cfg.SEARCH_SPEED_MS
    react = cfg.CONFIRM_FRAMES / cfg.DETECT_FPS_EXPECTED + cfg.VIDEO_LATENCY_S + 1.0 / cfg.CONTROL_RATE_HZ + 0.2
    need = cfg.RED_BORDER_M + cfg.REDZONE_SAFETY_MARGIN_M + v * react + v * v / (2 * cfg.FC_DECEL_MS2) + 0.5
    return 2.0 * need * fld.cam.fy / fld.cam.h


def summary(fld, res, cfg):
    total = sum(L.length for L in res.legs)
    t = sum(L.length / L.speed for L in res.legs) + 3.0 * len(res.legs)
    climb = abs(cfg.SEARCH_ALT_M - cfg.TAKEOFF_ALT_M) / cfg.CLIMB_RATE_MS + cfg.TAKEOFF_ALT_M / 1.0
    return total, t + climb


def print_plan(fld, res, cfg, pct, problems):
    total, t = summary(fld, res, cfg)
    across, along = fld.cam.footprint_m(cfg.SEARCH_ALT_M)
    print("=" * 78)
    print(f"SkyScan plan  (camera: {fld.cam.source})")
    print(f"  fence {fld.long_len:.1f} x {fld.short_len:.1f} m, inset {cfg.FENCE_BUFFER_M} m, "
          f"start edge {fld.start_edge_desc}, start corner {fld.start_corner}, sweep {fld.sweep}")
    print(f"  lanes along u = ({fld.u[0]:+.2f}, {fld.u[1]:+.2f}) LOCAL, yaw held at {fld.yaw_deg:.1f} deg")
    print(f"  footprint at {cfg.SEARCH_ALT_M} m: {across:.2f} m across x {along:.2f} m along; usable-QR "
          f"{fld.eff_across:.2f} x {fld.eff_along:.2f} m; max spacing {fld.max_spacing:.2f} m")
    print(f"  {len(fld.lanes)} lanes, spacing {fld.lane_spacing:.2f} m: "
          + ", ".join(f"L{l.idx + 1} c={l.c:.2f} s={l.s0:.1f}..{l.s1:.1f}" for l in fld.lanes))
    budget, seen, stop = stop_budget(fld, cfg)
    print(f"  stopping budget: zone first confirmed ~{seen:.2f} m ahead, stop needs {stop:.2f} m, "
          f"margin left {budget:+.2f} m" + ("" if budget > 0 else "  <-- TOO SMALL: fly slower or higher"))
    print("-" * 78)
    print(f"  {'#':>3} {'kind':16} {'lane':>4} {'x_m':>8} {'y_m':>8} {'speed':>6}  note")
    k = 0
    for L in res.legs:
        for p in L.pts[1:]:
            k += 1
            print(f"  {k:3d} {L.kind:16} {'' if L.lane is None else L.lane + 1:>4} {p[0]:8.2f} {p[1]:8.2f} "
                  f"{L.speed:6.2f}  {L.note[:40]}")
    print(f"  then RTL straight from ({res.exit_pt[0]:.2f}, {res.exit_pt[1]:.2f}) to HOME ({fld.home[0]:.1f}, "
          f"{fld.home[1]:.1f}); RTL line checked clear of every keep-out")
    print("-" * 78)
    print(f"  total path {total:.1f} m, estimated time {t / 60:.1f} min (incl. take-off/climb), coverage {pct:.1f} %")
    for nte in res.notes:
        print(f"  NOTE  {nte}")
    for b in res.blocked:
        print(f"  BLOCKED lane {b[0] + 1}: s {b[1]:.1f} .. {b[2]:.1f} m ({b[3]})")
    if problems:
        print("PLAN CHECK: FAILED")
        for p in problems:
            print(f"  !! {p}")
    else:
        print("PLAN CHECK: PASSED")
    print("=" * 78)


def out_path(cfg, name):
    d = cfg.OUTPUT_DIR if os.path.isabs(cfg.OUTPUT_DIR) else os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.OUTPUT_DIR)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def write_files(fld, res, cfg, zones_outer=(), keepouts=(), prefix=""):
    frame = fld.frame
    # waypoints.csv
    with open(out_path(cfg, prefix + "waypoints.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "lane", "x_m", "y_m", "lat", "lon", "alt_m", "speed_ms", "yaw_deg", "note"])
        k = 0
        for L in res.legs:
            for p in L.pts[1:]:
                k += 1
                ll = frame.local_to_latlon(p)
                w.writerow([k, L.kind, "" if L.lane is None else L.lane + 1, f"{p[0]:.3f}", f"{p[1]:.3f}",
                            f"{ll[0]:.8f}", f"{ll[1]:.8f}", cfg.SEARCH_ALT_M, L.speed, f"{fld.yaw_deg:.1f}", L.note])
    # Mission Planner mission (QGC WPL 110) -- for viewing / backup; the script flies GUIDED
    rows = [(0, 1, 0, 16, 0, 0, 0, 0, cfg.HOME_LAT, cfg.HOME_LON, 0.0),
            (1, 0, 3, 22, 0, 0, 0, 0, 0, 0, cfg.TAKEOFF_ALT_M),
            (2, 0, 3, 178, 1, cfg.SEARCH_SPEED_MS, -1, 0, 0, 0, 0),
            (3, 0, 3, 115, fld.yaw_deg, 20, 0, 0, 0, 0, 0)]
    for L in res.legs:
        for p in L.pts[1:]:
            ll = frame.local_to_latlon(p)
            rows.append((len(rows), 0, 3, 16, 0, 0, 0, 0, ll[0], ll[1], cfg.SEARCH_ALT_M))
    rows.append((len(rows), 0, 3, 20, 0, 0, 0, 0, 0, 0, 0))
    with open(out_path(cfg, prefix + "mission.waypoints"), "w") as f:
        f.write("QGC WPL 110\n")
        for r in rows:
            f.write("\t".join([str(r[0]), str(r[1]), str(r[2]), str(r[3])] + [f"{v:.8f}" for v in r[4:10]]
                              + [f"{r[10]:.6f}", "1"]) + "\n")
    def write_fence(name, polys):
        # Mission Planner reads line 0 of every .waypoints file as HOME (also for fences), so HOME goes
        # first and the fence vertices start at index 1 -- otherwise corner 1 silently disappears.
        with open(out_path(cfg, prefix + name), "w") as f:
            f.write("QGC WPL 110\n")
            f.write(f"0\t1\t0\t16\t0\t0\t0\t0\t{cfg.HOME_LAT:.8f}\t{cfg.HOME_LON:.8f}\t0\t1\n")
            k = 1
            for poly, cmd in polys:
                for p in poly:
                    ll = frame.local_to_latlon(p)
                    f.write(f"{k}\t0\t0\t{cmd}\t{len(poly)}\t0\t0\t0\t{ll[0]:.8f}\t{ll[1]:.8f}\t0\t1\n")
                    k += 1

    # field fence (inclusion polygon, corners F1..F4 in config order) + known keep-outs (exclusion polygons)
    write_fence("fence.waypoints", [(fld.fence_input_order, 5001)] + [(ko, 5002) for ko in keepouts])
    # ArduPilot backstop fence: one polygon around HOME + field (+5 m), so it does NOT breach at take-off
    back = G.expand_convex(G.convex_hull(np.vstack([fld.fence, fld.home[None, :]])), 5.0, arc_step_deg=45.0)
    write_fence("fence_backstop.waypoints", [(back, 5001)])
    with open(out_path(cfg, prefix + "fence_latlon.txt"), "w") as f:
        f.write("# fence corners: lat lon (LOCAL x y)\n")
        for p in fld.fence_input_order:
            ll = frame.local_to_latlon(p)
            f.write(f"{ll[0]:.8f} {ll[1]:.8f}   # ({p[0]:.2f}, {p[1]:.2f})\n")


def plot_plan(fld, res, cfg, fname, zones_outer=(), keepouts=(), track=None, title=None, true_zones=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 10))
    # plot with North up: LOCAL -> EN for display
    EN = fld.frame.local_to_en

    def poly(p, **kw):
        q = EN(np.vstack([p, p[:1]]))
        ax.plot(q[:, 0], q[:, 1], **kw)

    def fill(p, **kw):
        q = EN(p)
        ax.fill(q[:, 0], q[:, 1], **kw)

    poly(fld.fence, color="k", lw=2, label="fence")
    poly(fld.inset, color="k", lw=1, ls="--", label=f"inset {cfg.FENCE_BUFFER_M} m")
    poly(fld.bypass_region, color="gray", lw=0.8, ls=":", label=f"bypass limit {cfg.BYPASS_FENCE_BUFFER_M} m")
    for k, p in enumerate(fld.fence_input_order):
        q = EN(p)
        ax.annotate(f"F{k + 1}", q, fontsize=9, color="k", xytext=(4, 4), textcoords="offset points")
    for k in keepouts:
        fill(k, color="orange", alpha=0.25)
        poly(k, color="orange", lw=1)
    for z in zones_outer:
        fill(z, color="red", alpha=0.8)
    for z in true_zones:
        poly(z, color="darkred", lw=1.5, ls=":")
    colors = {"transit": "gray", "lane": "tab:blue", "bypass_shift": "tab:purple", "bypass_parallel": "tab:purple",
              "bypass_return": "tab:purple", "connector": "tab:cyan", "backout": "tab:brown", "exit": "tab:green"}
    seen = set()
    for L in res.legs:
        q = EN(L.pts)
        ax.plot(q[:, 0], q[:, 1], color=colors.get(L.kind, "k"), lw=2, label=None if L.kind in seen else L.kind)
        seen.add(L.kind)
        if L.length > 2:
            m = len(q) // 2 - (1 if len(q) % 2 == 0 else 0)
            a, b = q[m], q[m + 1]
            ax.annotate("", xy=a + 0.6 * (b - a), xytext=a + 0.4 * (b - a),
                        arrowprops=dict(arrowstyle="->", color=colors.get(L.kind, "k"), lw=2))
    h = EN(fld.home)
    ax.plot(*h, "k^", ms=10, label="HOME")
    if res.exit_pt is not None:
        e = EN(res.exit_pt)
        ax.plot(*e, "gs", ms=8, label="exit -> RTL")
        ax.plot([e[0], h[0]], [e[1], h[1]], "g:", lw=1)
    s0 = EN(fld.lane_pt(0, fld.lanes[0].s0))
    ax.plot(*s0, "bo", ms=8, label="lane 1 start")
    if track is not None and len(track):
        q = EN(track)
        ax.plot(q[:, 0], q[:, 1], color="m", lw=1, label="flown track")
    ax.set_aspect("equal")
    ax.set_xlabel("East of HOME (m)")
    ax.set_ylabel("North of HOME (m)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    ax.set_title(title or f"SkyScan plan: {len(fld.lanes)} lanes, {cfg.SEARCH_ALT_M} m AGL")
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


def known_zone_geometry(cfg):
    """Footprints (red + border) and keep-outs of config.KNOWN_RED_ZONES (sim / dry-run only)."""
    S = cfg.RED_ZONE_SIZE_M
    outers, keepouts, reds = [], [], []
    for z in cfg.KNOWN_RED_ZONES:
        sq = G.square_polygon((z["x"], z["y"]), S, math.radians(z.get("rotation_deg", 0.0)))
        reds.append(sq)
        outers.append(G.expand_convex(sq, cfg.RED_BORDER_M) if cfg.RED_BORDER_M > 0 else sq)
        keepouts.append(G.expand_convex(sq, cfg.RED_BORDER_M + cfg.REDZONE_SAFETY_MARGIN_M))
    return reds, outers, keepouts


def read_track(csv_path):
    xs = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                xs.append((float(row["x_m"]), float(row["y_m"])))
            except (KeyError, ValueError):
                pass
    return np.array(xs)


def main(argv=None):
    import config as cfg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--known-zones", action="store_true", help="plan around config.KNOWN_RED_ZONES (dry-run only)")
    ap.add_argument("--track", help="flight_log.csv to overlay on plan.png")
    args = ap.parse_args(argv)
    try:
        fld = Field(cfg)
        reds, outers, keepouts = known_zone_geometry(cfg) if args.known_zones else ([], [], [])
        res = initial_plan(fld, cfg, keepouts)
        problems, pct = check_plan(fld, res, cfg, keepouts)
    except PlanError as e:
        sys.exit(f"PLAN ERROR: {e}")
    print_plan(fld, res, cfg, pct, problems)
    write_files(fld, res, cfg, outers, keepouts)
    track = read_track(args.track) if args.track else None
    plot_plan(fld, res, cfg, out_path(cfg, "plan.png"), outers, keepouts, track=track)
    print(f"wrote {out_path(cfg, 'plan.png')}, waypoints.csv, mission.waypoints, fence.waypoints, fence_latlon.txt")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
