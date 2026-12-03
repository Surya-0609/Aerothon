"""
redzone.py  --  red-zone detector, known-size square fitting, persistent zone map, keep-out polygon.

Per frame (RedZoneDetector.detect):
  resize to PROCESS_WIDTH_PX -> undistort -> HSV threshold (#FF0000, two hue bands) -> morphology
  -> contours -> project every contour vertex to the ground (pose closest to the frame time)
  -> shape tests in ground metres -> fit a square of the KNOWN size to the visible part.
A blob touching the image edge is "partial": its unseen side is assumed to continue outside the
image, so even a corner sliver gives a full-size footprint.

ZoneMap: a candidate must be accepted in CONFIRM_FRAMES consecutive frames before it becomes a
zone. Confirmed zones never disappear: while only partial views exist the footprint is the convex
hull of every partial fit (it can only grow); once fully-visible views arrive it is refined to the
mean of those full fits. Keep-out = red square + white border + REDZONE_SAFETY_MARGIN_M (convex).
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

import geo_utils as G
from camera import Camera


@dataclass
class Detection:
    t: float
    visible: np.ndarray          # visible red polygon, LOCAL metres
    fit: np.ndarray              # fitted footprint of the red square (LOCAL), may be larger than the square if ambiguous
    center: np.ndarray
    area_m2: float
    partial: bool
    accepted: bool
    reason: str
    contour_px: np.ndarray = None   # for the debug overlay (undistorted pixels)
    chord_m: float = 0.0            # length of the blob along the image edge (partial blobs)


class RedZoneDetector:
    def __init__(self, cfg, camera_full, frame):
        self.cfg = cfg
        self.frame = frame
        self.cam_full = camera_full
        w = int(cfg.PROCESS_WIDTH_PX)
        h = int(round(camera_full.h * w / camera_full.w))
        self.cam = camera_full.scaled(w, h)
        self.S = cfg.RED_ZONE_SIZE_M
        self.fence = None
        self._kopen = np.ones((3, 3), np.uint8)
        self._kclose = np.ones((5, 5), np.uint8)

    def set_fence(self, fence_local):
        self.fence = G.ensure_ccw(fence_local)

    def set_camera_for(self, img):
        """Live stream at another resolution: rebuild the scaled camera (K scaled)."""
        h, w = img.shape[:2]
        aspect = self.cam_full.h / self.cam_full.w
        if abs(h / w - aspect) > 0.02:
            raise ValueError(f"stream {w}x{h} has a different aspect ratio than the calibration "
                             f"{self.cam_full.w}x{self.cam_full.h}; recalibrate for this mode")

    # ---------------------------------------------------------------------------------
    def red_mask(self, bgr_undist):
        hsv = cv2.cvtColor(bgr_undist, cv2.COLOR_BGR2HSV)
        m = None
        for lo, hi in self.cfg.RED_HSV_RANGES:
            mi = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            m = mi if m is None else cv2.bitwise_or(m, mi)
        ratio = getattr(self.cfg, "RED_MIN_RATIO", 1.0)
        if ratio > 1.0:
            # red must dominate: R >= ratio * max(G, B) -- removes skin, wood, orange that pass the hue band
            b, g, r = cv2.split(bgr_undist)
            gb = cv2.max(g, b).astype(np.float32) * ratio
            m = cv2.bitwise_and(m, ((r.astype(np.float32) >= gb) * 255).astype(np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kopen)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kclose)
        return m

    def detect(self, img_bgr, pose):
        """Returns (detections, undistorted image, mask, ground footprint polygon)."""
        self.set_camera_for(img_bgr)
        if img_bgr.shape[1] != self.cam.w:
            img_bgr = cv2.resize(img_bgr, (self.cam.w, self.cam.h), interpolation=cv2.INTER_AREA)
        und = self.cam.undistort(img_bgr)
        mask = self.red_mask(und)
        cfg = self.cfg
        footprint = self.cam.ground_footprint(pose, self.frame, cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_STABILIZED)
        dets = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 12:
                continue
            poly_px = cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).astype(float)
            if len(poly_px) < 3:
                continue
            d = self._analyse(poly_px, pose)
            if d is not None:
                dets.append(d)
        return dets, und, mask, footprint

    # ---------------------------------------------------------------------------------
    def _analyse(self, poly_px, pose):
        cfg, S = self.cfg, self.S
        border = self.cam.is_border(poly_px)
        g, ok = self.cam.pixels_to_ground(poly_px, pose, self.frame, cfg.GIMBAL_PITCH_DEG, cfg.GIMBAL_STABILIZED)
        if not ok.all():
            return None
        vis = G.ensure_ccw(g)
        border = border if G.signed_area(g) >= 0 else border[::-1]
        a = G.area(vis)
        hull = G.convex_hull(vis)
        if len(hull) < 3:
            return None
        solidity = a / max(G.area(hull), 1e-9)
        partial = bool(border.any())
        center_vis = G.centroid(vis)

        def mk(fit, accepted, reason):
            c = G.centroid(fit) if fit is not None and len(fit) >= 3 else center_vis
            return Detection(pose.t, vis, fit if fit is not None else hull, c, a, partial, accepted, reason, poly_px,
                             self._chord(vis, border))

        if a < cfg.REDZONE_MIN_PARTIAL_AREA_M2:
            return mk(None, False, f"tiny {a:.2f} m2")
        if self.fence is not None and not np.any(G.point_in_convex(self.fence, vis)) \
                and G.clip_segment_convex(vis[0], vis[len(vis) // 2], self.fence) is None \
                and not np.any(G.point_in_convex(vis, self.fence)):
            return mk(None, False, "outside fence")
        if solidity < cfg.REDZONE_MIN_SOLIDITY:
            return mk(None, False, f"solidity {solidity:.2f}")
        theta = self._orientation(vis, border)
        # visible extents in the square-aligned frame
        e1 = np.array([math.cos(theta), math.sin(theta)])
        e2 = G.left_of(e1)
        A, B = vis @ e1, vis @ e2
        ext_a, ext_b = A.max() - A.min(), B.max() - B.min()
        maxext = S * (1.0 + cfg.REDZONE_SIZE_TOL)
        if ext_a > maxext or ext_b > maxext:
            return mk(None, False, f"too big {ext_a:.1f}x{ext_b:.1f} m")
        if not partial:
            if not (cfg.REDZONE_MIN_FULL_AREA_M2 <= a <= cfg.REDZONE_MAX_AREA_M2):
                return mk(None, False, f"area {a:.2f} m2 not a {S:.2f} m square")
            asp = max(ext_a, ext_b) / max(min(ext_a, ext_b), 1e-6)
            if asp > cfg.REDZONE_MAX_ASPECT:
                return mk(None, False, f"aspect {asp:.2f}")
            ca, cb = (A.max() + A.min()) / 2, (B.max() + B.min()) / 2
            fit = G.square_polygon(ca * e1 + cb * e2, S, theta)
            return mk(fit, True, "full")
        # partial: the part along the image edge (chord) must be wide enough for a square corner
        asp = max(ext_a, ext_b) / max(min(ext_a, ext_b), 1e-6)
        nearly_full = a >= cfg.REDZONE_MIN_FULL_AREA_M2 and asp <= cfg.REDZONE_MAX_ASPECT
        if not nearly_full and not self._partial_shape_ok(vis, border):
            return mk(None, False, "partial: not a square corner/edge")
        fit = self._fit_partial(vis, border, e1, e2, A, B)
        return mk(fit, True, "partial")

    def _orientation(self, vis, border):
        """Square orientation (mod 90 deg) from the edges that are NOT on the image border,
        length-weighted mean of 4*angle. Falls back to the min-area rectangle."""
        n = len(vis)
        acc = 0j
        for i in range(n):
            if border[i] and border[(i + 1) % n]:
                continue
            e = vis[(i + 1) % n] - vis[i]
            L = float(np.hypot(*e))
            acc += L * np.exp(4j * math.atan2(e[1], e[0]))
        if abs(acc) < 0.2:
            ang, _, _ = G.min_area_rect(vis)
            return ang
        return (np.angle(acc) / 4.0) % (math.pi / 2)

    @staticmethod
    def _chord(vis, border):
        bpts = vis[border]
        if len(bpts) < 2:
            return 0.0
        c = bpts - bpts.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        return float((bpts @ vt[0]).max() - (bpts @ vt[0]).min())

    def _partial_shape_ok(self, vis, border):
        """A square seen through a straight image edge shows a chord along that edge at least
        2x as long as the depth it reaches into the image (exactly 2x for a 45 deg corner)."""
        bpts = vis[border]
        if len(bpts) < 2:
            return True
        # edge direction = principal direction of the border points
        c = bpts - bpts.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        t = vt[0]
        nrm = G.left_of(t)
        chord = float((bpts @ t).max() - (bpts @ t).min())
        depth = float((vis @ nrm).max() - (vis @ nrm).min())
        if chord < 0.05:            # vertex-only contact with the edge: treat as a full-ish blob
            return True
        return chord >= min(self.S * 0.9, 1.85 * depth) - 0.05

    def _fit_partial(self, vis, border, e1, e2, A, B):
        """Place a square of the known size so it contains the visible part and its unseen part
        lies beyond the image edge. A side is "real" when a non-border contour segment lies on it."""
        S = self.S
        n = len(vis)
        tol = 0.12
        real = {"a0": False, "a1": False, "b0": False, "b1": False}
        a0, a1, b0, b1 = A.min(), A.max(), B.min(), B.max()
        min_len = max(0.25, 0.3 * min(a1 - a0, b1 - b0))
        for i in range(n):
            j = (i + 1) % n
            if border[i] and border[j]:
                continue
            L = float(np.hypot(*(vis[j] - vis[i])))
            if L < min_len:
                continue
            for (k0, k1, coord, lo, hi) in (("a0", "a1", A, a0, a1), ("b0", "b1", B, b0, b1)):
                near_lo = abs(coord[i] - lo) < tol and abs(coord[j] - lo) < tol
                near_hi = abs(coord[i] - hi) < tol and abs(coord[j] - hi) < tol
                if near_lo and near_hi:
                    # thin sliver: the real edge is the side AWAY from the image-border vertices
                    if border.any():
                        mb = coord[border].mean()
                        near_lo, near_hi = (mb > (lo + hi) / 2), (mb <= (lo + hi) / 2)
                    else:
                        near_lo = near_hi = False
                real[k0] |= near_lo
                real[k1] |= near_hi

        def span(lo, hi, rlo, rhi):
            if hi - lo >= S * 0.9:
                m = (lo + hi) / 2
                return m - S / 2, m + S / 2
            if rlo and not rhi:
                return lo, lo + S
            if rhi and not rlo:
                return hi - S, hi
            return hi - S, lo + S          # ambiguous: union of both extreme placements (conservative)

        sa = span(a0, a1, real["a0"], real["a1"])
        sb = span(b0, b1, real["b0"], real["b1"])
        corners = [sa[0] * e1 + sb[0] * e2, sa[1] * e1 + sb[0] * e2, sa[1] * e1 + sb[1] * e2, sa[0] * e1 + sb[1] * e2]
        return G.ensure_ccw(np.array(corners))


# =====================================================================================
# Zone map
# =====================================================================================
@dataclass
class Zone:
    zid: int
    partial_fits: list = field(default_factory=list)
    full_fits: list = field(default_factory=list)     # (center, theta)
    first_t: float = 0.0
    last_seen_t: float = 0.0
    footprint: np.ndarray = None                       # red square estimate (LOCAL)
    version: int = 0


class ZoneMap:
    FULL_FITS_TO_REFINE = 2

    def __init__(self, cfg):
        self.cfg = cfg
        self.S = cfg.RED_ZONE_SIZE_M
        self.zones = []
        self.cands = []          # [fit_polys(list), count, last_frame_index, has_area]
        self.frame_idx = 0
        self._next = 1
        self.events = []

    # ---- geometry ----------------------------------------------------------------------
    def keepout_radius(self):
        return self.cfg.RED_BORDER_M + self.cfg.REDZONE_SAFETY_MARGIN_M

    def zone_outer(self, z):
        """Red + white border (what the drone must stay REDZONE_SAFETY_MARGIN_M away from)."""
        return G.expand_convex(z.footprint, self.cfg.RED_BORDER_M) if self.cfg.RED_BORDER_M > 0 else z.footprint

    def keepout(self, z):
        return G.expand_convex(z.footprint, self.keepout_radius())

    def keepouts(self):
        return [self.keepout(z) for z in self.zones]

    def outers(self):
        return [self.zone_outer(z) for z in self.zones]

    # ---- update --------------------------------------------------------------------------
    def _near(self, fit, poly):
        return G.dist_polyline_polygon(np.vstack([fit, fit[:1]]), poly) < 0.5 or \
            np.linalg.norm(G.centroid(fit) - G.centroid(poly)) < self.S

    def update(self, dets, t):
        """Feed one frame's detections. Returns a list of event strings ('' if nothing changed)."""
        self.frame_idx += 1
        ev = []
        acc = [d for d in dets if d.accepted]
        used = set()
        # 1) detections matching a confirmed zone refine it directly
        for k, d in enumerate(acc):
            for z in self.zones:
                if self._near(d.fit, z.footprint):
                    v0 = z.version
                    self._add_fit(z, d, t)
                    used.add(k)
                    if z.version != v0 and (not d.partial or len(z.partial_fits) in (2, 5, 10, 20, 50, 100)):
                        ev.append(f"zone {z.zid} refined ({d.reason}, {len(z.full_fits)} full / "
                                  f"{len(z.partial_fits)} partial views)")
                    break
        # 2) the rest feed candidates (consecutive frames)
        new_cands = []
        for k, d in enumerate(acc):
            if k in used:
                continue
            match = None
            for c in self.cands:
                if c["last"] == self.frame_idx - 1 and self._near(d.fit, c["fits"][-1]):
                    match = c
                    break
            if match is None:
                match = {"fits": [], "dets": [], "count": 0, "last": -1}
            match["fits"].append(d.fit)
            match["dets"].append(d)
            match["count"] += 1
            match["last"] = self.frame_idx
            new_cands.append(match)
        self.cands = [c for c in new_cands if c["last"] == self.frame_idx]
        # 3) promote
        keep = []
        for c in self.cands:
            last = c["dets"][-1]
            area_ok = (not last.partial) or (last.area_m2 >= self.cfg.REDZONE_PARTIAL_CONFIRM_AREA_M2
                                             and last.chord_m >= self.cfg.REDZONE_PARTIAL_CONFIRM_CHORD_M)
            if c["count"] >= self.cfg.CONFIRM_FRAMES and area_ok:
                z = Zone(self._next, first_t=t)
                self._next += 1
                good = [d for d in c["dets"] if not d.partial or d.area_m2 >= self.cfg.REDZONE_PARTIAL_CONFIRM_AREA_M2]
                for d in good:
                    self._add_fit(z, d, t)
                self.zones.append(z)
                ev.append(f"zone {z.zid} CONFIRMED after {c['count']} frames at "
                          f"({z.footprint.mean(axis=0)[0]:.1f}, {z.footprint.mean(axis=0)[1]:.1f})")
            else:
                keep.append(c)
        self.cands = keep
        self.events.extend((t, e) for e in ev)
        return ev

    def _add_fit(self, z, d, t):
        z.last_seen_t = t
        if d.partial:
            if d.area_m2 < self.cfg.REDZONE_PARTIAL_CONFIRM_AREA_M2 and z.partial_fits:
                return                      # tiny slivers say little; keep them out of the hull
            z.partial_fits.append(d.fit)
        else:
            ang, _, _ = G.min_area_rect(d.fit)
            z.full_fits.append((G.centroid(d.fit), ang % (math.pi / 2)))
        old = z.footprint
        if len(z.full_fits) >= self.FULL_FITS_TO_REFINE:
            cs = np.array([f[0] for f in z.full_fits])
            ang = np.angle(np.sum(np.exp(4j * np.array([f[1] for f in z.full_fits])))) / 4.0
            z.footprint = G.square_polygon(cs.mean(axis=0), self.S, ang)
        else:
            pts = list(z.partial_fits) + [G.square_polygon(c, self.S, a) for c, a in z.full_fits]
            z.footprint = G.convex_hull(np.vstack(pts))
        if old is None or not np.allclose(old.shape, z.footprint.shape) or not np.allclose(old, z.footprint, atol=0.05):
            z.version += 1

    def version(self):
        return sum(z.version for z in self.zones) + 1000 * len(self.zones)
