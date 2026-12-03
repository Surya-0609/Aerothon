"""
tag_matcher.py  --  SAE AeroTHON 2026, Team VaanYukthi
AprilTag target matcher with the SAME interface as qr_hybrid_matcher_fast.py (imported as HM), so run_mission.py
flies either one ("target" in config/mission_config.json, section qr).

The boards on the field are AprilTags (family 36h11, a different ID on every board: photos of 2026-10-30 read 200,
300, 400, 500). The tag nearest the picture centre at the reference point is read at take-off; "the same target" is
the board with the SAME ID. No pattern or SIFT matching: an ID is either equal or not.

    find_tags(gray, boxes)   every tag in the frame: the decoder on the whole frame, plus on each YOLO box it missed
                             (enlarged crop). A YOLO box with no readable tag is kept with id None.
    Registrar -> Reference   REG_SHOTS readings of one tag -> its ID (REG_AGREE of them must agree)
    Verifier                 the reference ID in VOTE_NEED of the last VOTE_WINDOW frames -> confirmed

Check on pictures (no YOLO):   python tag_matcher.py photo1.jpg photo2.jpg ...
"""
import os
import sys
from collections import Counter, deque

import cv2
import numpy as np

# =====================================================================
# CONFIGURATION
# =====================================================================
FAMILIES = {"36h11": cv2.aruco.DICT_APRILTAG_36h11, "36h10": cv2.aruco.DICT_APRILTAG_36h10,
            "25h9": cv2.aruco.DICT_APRILTAG_25h9, "16h5": cv2.aruco.DICT_APRILTAG_16h5}
CELLS = {"36h11": 8, "36h10": 8, "25h9": 7, "16h5": 6}     # cells edge to edge of the black square (data + border)

# whole frame, every pass: ONE threshold window and no small candidates. ~30 ms median on 1280x720 paving frames
# (benchmark 2026-10-30: the default 3..23 windows took ~75 ms and read exactly the same tags at 120 / 60 / 45 px)
FRAME_WIN = 9
FRAME_MIN_PERIM = 0.06      # tag perimeter / longest image side: 0.06 x 1280 = 77 px -> tags from ~19 px wide
BIG_SCALE = 0.25            # second whole-frame pass on this size: tags too big for FRAME_WIN (low altitude)...
BIG_MIN_PERIM = 0.15        # ...big ones only (0.15 x 320 = 48 px perimeter = tags from ~48 px full size): ~6 ms
# a YOLO box the whole-frame pass missed: padded crop, enlarged to at least BOX_MIN_PX, every threshold window
BOX_PAD = 0.25
BOX_MIN_PX = 200
BOX_MAX_PX = 400

# --- registration ---
REG_SHOTS = 5               # readings of the tag nearest the picture centre...
REG_AGREE = 4               # ...this many must give the same ID (otherwise start over)

# --- matching (names as in qr_hybrid_matcher_fast, used by the mission) ---
ACCEPT = 0.90               # "grid" is 1.0 for the reference ID, 0.0 for any other: anything in 0..1 separates them
MIN_FIXED = 0.80            # "fixed" is 1.0 when the ID was read, 0.0 for a box without a readable tag
VOTE_WINDOW, VOTE_NEED = 6, 4
MATCH_MAX_BOXES = 3

_family = "36h11"
_frame_det = _big_det = _box_det = _dict = None


def configure(family="36h11"):
    """Select the tag family (once, before the first frame)."""
    global _family, _frame_det, _big_det, _box_det, _dict
    if family not in FAMILIES:
        raise ValueError(f"tag family {family!r}: must be one of {list(FAMILIES)}")
    _family = family
    _dict = cv2.aruco.getPredefinedDictionary(FAMILIES[family])
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin = p.adaptiveThreshWinSizeMax = FRAME_WIN
    p.minMarkerPerimeterRate = FRAME_MIN_PERIM
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    _frame_det = cv2.aruco.ArucoDetector(_dict, p)
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin = p.adaptiveThreshWinSizeMax = FRAME_WIN
    p.minMarkerPerimeterRate = BIG_MIN_PERIM
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    _big_det = cv2.aruco.ArucoDetector(_dict, p)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    _box_det = cv2.aruco.ArucoDetector(_dict, p)


configure()


def family():
    return _family


# =====================================================================
# GEOMETRY (as qr_hybrid_matcher_fast: the PnP solver calls HM.order_corners)
# =====================================================================
def order_corners(pts):
    """Clockwise from the top-left on screen, at any heading (the square's 4 corners are symmetric for the pose)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0).astype(np.float32)


def quad_side(quad):
    q = order_corners(quad)
    return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))


def _inside(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


# =====================================================================
# DETECTION
# =====================================================================
def decode_frame(gray):
    """[(quad 4x2, id)] of every tag the whole-frame pass reads. The small threshold window misses BIG tags (a
    900 px close-up: its cells are wider than the window), so a quarter-size copy is decoded too (~6 ms)."""
    found, centres = [], np.zeros((0, 2), np.float32)
    for s in (1.0, BIG_SCALE):
        img = gray if s == 1.0 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        corners, ids, _ = (_frame_det if s == 1.0 else _big_det).detectMarkers(img)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            q = (c.reshape(4, 2) / s).astype(np.float32)
            m = q.mean(axis=0)
            if s != 1.0 and len(centres) and \
                    np.min(np.linalg.norm(centres - m, axis=1)) < 0.25 * np.ptp(q[:, 0]):
                continue                            # already read by the full-size pass
            found.append((q, int(i)))
            centres = np.vstack([centres, m])
    return found


def decode_box(gray, box):
    """The tag inside one YOLO box (padded, enlarged crop, every threshold window) -> (quad, id) or (None, None)."""
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    pad = BOX_PAD * max(x2 - x1, y2 - y1) + 4
    cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    cx2, cy2 = min(w, int(x2 + pad)), min(h, int(y2 + pad))
    crop = gray[cy1:cy2, cx1:cx2]
    if crop.shape[0] < 12 or crop.shape[1] < 12:
        return None, None
    big = max(crop.shape[:2])
    s = BOX_MIN_PX / big if big < BOX_MIN_PX else BOX_MAX_PX / big if big > BOX_MAX_PX else 1.0
    if s != 1.0:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    corners, ids, _ = _box_det.detectMarkers(crop)
    if ids is None:
        return None, None
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    best = None
    for c, i in zip(corners, ids.ravel()):
        q = c.reshape(4, 2) / s + np.float32([cx1, cy1])
        d = float(np.linalg.norm(q.mean(axis=0) - centre))
        if best is None or d < best[0]:
            best = (d, q.astype(np.float32), int(i))
    return best[1], best[2]


def find_tags(gray, boxes=()):
    """Every tag in the frame -> [dict(quad, id, box, src)]: the whole-frame pass first, then each YOLO box that holds
    none of those tags is decoded on its own. A box still without a tag is kept with id None and its box corners as
    quad (YOLO saw something: the mission may stop for a closer look; its pose height filters most false boxes)."""
    tags = [dict(quad=q, id=i, box=_quad_box(q), src="frame") for q, i in decode_frame(gray)]
    for b in boxes:
        b = np.asarray(b, float)
        if any(_inside(t["quad"].mean(axis=0), b) for t in tags):
            continue
        q, i = decode_box(gray, b)
        if q is not None:
            tags.append(dict(quad=q, id=i, box=b, src="box"))
        else:
            x1, y1, x2, y2 = b
            tags.append(dict(quad=np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), id=None, box=b, src="yolo"))
    return tags


def _quad_box(q):
    return np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], float)


def get_quad(gray, box):
    """As HM.get_quad: corners for one YOLO box -> (quad, source). source = 'id <n>' when a tag was read."""
    q, i = decode_box(gray, box)
    if q is not None:
        return q, f"id {i}"
    x1, y1, x2, y2 = [float(v) for v in box]
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), "box"


# =====================================================================
# REFERENCE / REGISTRATION
# =====================================================================
class Reference:
    """The target: one tag ID. n = cells edge to edge (the mission logs 'n x n' and checks px per cell with it)."""

    def __init__(self, tag_id, fam=None):
        self.id = int(tag_id)
        self.family = fam or _family
        self.n = CELLS[self.family]

    @property
    def label(self):
        return f"AprilTag {self.family} id {self.id}"

    def image(self, size=110):
        d = cv2.aruco.getPredefinedDictionary(FAMILIES[self.family])
        img = cv2.aruco.generateImageMarker(d, self.id, size - 2 * max(4, size // 10))
        return cv2.copyMakeBorder(img, *(4 * [max(4, size // 10)]), cv2.BORDER_CONSTANT, value=255)

    def save(self, path):
        np.savez(path, id=self.id, family=self.family)
        img = self.image(400)
        cv2.imwrite(os.path.splitext(path)[0] + ".png", img)
        return img

    @staticmethod
    def load(path):
        d = np.load(path)
        return Reference(int(d["id"]), str(d["family"]))


class Registrar:
    """REG_SHOTS readings of the tag; REG_AGREE of them with the same ID -> Reference (otherwise start over)."""

    def __init__(self):
        self.shots = []

    def progress(self):
        return len(self.shots)

    def add(self, gray, box, quad=None, tag_id=None):
        """tag_id: the ID already read by the caller (find_tags); otherwise the box is decoded here."""
        if tag_id is None:
            quad, tag_id = decode_box(gray, box)
        if tag_id is None:
            return None, "no tag ID readable"
        self.shots.append(int(tag_id))
        if len(self.shots) < REG_SHOTS:
            return None, f"id {tag_id}"
        tid, n = Counter(self.shots).most_common(1)[0]
        if n < REG_AGREE:
            msg = f"IDs disagree {self.shots} - starting over"
            self.shots = []
            return None, msg
        return Reference(tid), f"id {tid} ({n}/{len(self.shots)})"


# =====================================================================
# MATCHING
# =====================================================================
class Verifier:
    """Per frame: every tag scored 1.0 (reference ID) / 0.0 (other ID or not readable). Confirmed when the reference
    ID was seen in VOTE_NEED of the last VOTE_WINDOW frames (frames without it count as misses)."""

    def __init__(self, ref):
        self.ref = ref
        self.hist = deque(maxlen=VOTE_WINDOW)

    def update(self, gray, boxes, quads=None, ids=None):
        """quads / ids: from find_tags (one per box). Without ids each box is decoded here."""
        cands = []
        for i, b in enumerate(boxes):
            if ids is not None:
                quad, tid = (quads[i] if quads is not None else None), ids[i]
            else:
                quad, tid = decode_box(gray, b)
            if quad is None:
                continue
            same = tid is not None and self.ref is not None and tid == self.ref.id
            cands.append(dict(quad=np.asarray(quad, np.float32), box=np.asarray(b, float), i=i, id=tid,
                              grid=1.0 if same else 0.0, fixed=0.0 if tid is None else 1.0, side=quad_side(quad),
                              sift=None, vetoed=False, score=1.0 if same else 0.0))
        cands.sort(key=lambda r: r["grid"], reverse=True)
        ok = bool(cands) and cands[0]["grid"] >= ACCEPT
        self.hist.append(ok)
        confirmed = ok and sum(self.hist) >= VOTE_NEED
        res = {"confirmed": bool(confirmed), "frame_ok": ok, "cands": cands, "margin": 1.0 if ok else 0.0}
        if confirmed:
            cx, cy = cands[0]["quad"].mean(axis=0)
            h, w = gray.shape[:2]
            res["offset_norm"] = (float((cx - w / 2) / (w / 2)), float((cy - h / 2) / (h / 2)))
        return res


# =====================================================================
# CHECK ON PICTURES
# =====================================================================
def main():
    import time
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not paths:
        print(__doc__)
        return 1
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: cannot read")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        tags = find_tags(gray)
        ms = 1000 * (time.perf_counter() - t0)
        print(f"{os.path.basename(p)} {img.shape[1]}x{img.shape[0]} ({ms:.0f} ms): " +
              (", ".join(f"id {t['id']} {quad_side(t['quad']):.0f} px" for t in tags) or "no tag"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
