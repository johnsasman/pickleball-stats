"""Court map: where the court sits in the picture, from the four corners tapped on the setup screen.

Court coordinates are in feet, seen from the camera: x runs 0-20 from the near-left sideline to the near-right
one, y runs 0-44 from the near baseline (the one closest to the phone) to the far baseline. The net is at y=22
and the kitchen lines at y=15 and y=29.

Taps on a phone are a few pixels off, so `refine` snaps each side of the court onto the painted line nearby,
using a picture of the empty court (the median of frames spread through the video, which removes the players).
"""
from __future__ import annotations

import numpy as np

ORDER = ("NL", "NR", "FR", "FL")
COURT_PTS = {"NL": (0.0, 0.0), "NR": (20.0, 0.0), "FR": (20.0, 44.0), "FL": (0.0, 44.0)}
NET_Y, LENGTH, WIDTH = 22.0, 44.0, 20.0


def corners_px(court: dict | None, w: int, h: int) -> dict | None:
    """Setup corners (fractions of the picture, in the order near-left, near-right, far-right, far-left) in pixels."""
    pts = (court or {}).get("corners")
    if not pts or len(pts) != 4:
        return None
    try:
        return {k: (float(u) * w, float(v) * h) for k, (u, v) in zip(ORDER, pts)}
    except (TypeError, ValueError):
        return None


def homography(corners: dict) -> np.ndarray:
    """3x3 matrix taking picture pixels to court feet."""
    import cv2
    src = np.float32([corners[k] for k in ORDER])
    dst = np.float32([COURT_PTS[k] for k in ORDER])
    return cv2.getPerspectiveTransform(src, dst)


def to_court(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = H @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def to_image(H: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    p = np.linalg.inv(H) @ np.array([cx, cy, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def _snap_line(th: np.ndarray, p0, p1, half: float, n: int = 60, min_val: float = 12.0):
    """Best straight painted line near the segment p0-p1: (point, direction, points used) or None."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    if L < 20:
        return None
    d = (p1 - p0) / L
    nrm = np.array([-d[1], d[0]])
    offs = np.arange(-half, half + 0.5, 0.5)
    pts = []
    for s in np.linspace(0.08, 0.92, n):
        c = p0 + (p1 - p0) * s
        q = c[None, :] + offs[:, None] * nrm[None, :]
        xi, yi = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
        ok = (xi >= 0) & (xi < th.shape[1]) & (yi >= 0) & (yi < th.shape[0])
        if ok.sum() < len(offs) // 2:
            continue
        vals = np.full(len(offs), -1.0)
        vals[ok] = th[yi[ok], xi[ok]]
        k = int(np.argmax(vals))
        if vals[k] > min_val:
            pts.append(q[k])
    if len(pts) < n // 3:
        return None
    P = np.array(pts)
    for _ in range(3):  # drop points that sit on something else (a shoe, a shadow edge)
        m = P.mean(0)
        _, _, vt = np.linalg.svd(P - m)
        dirv = vt[0]
        nn = np.array([-dirv[1], dirv[0]])
        r = np.abs((P - m) @ nn)
        keep = r < max(1.5, np.percentile(r, 80))
        if keep.sum() < n // 3:
            break
        P = P[keep]
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m)
    if abs(float(vt[0] @ d)) < 0.97:  # snapped onto a line at a clearly different angle
        return None
    return m, vt[0], len(P)


def _intersect(a, b):
    (m1, d1, _), (m2, d2, _) = a, b
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, m2 - m1)
    return m1 + d1 * t[0]


def refine(background_bgr: np.ndarray, corners: dict, half: float | None = None) -> tuple[dict, dict]:
    """Snap the tapped corners onto the painted lines. Returns (corners, report).

    Each corner moves only if both lines through it were found, and never more than `half` pixels.
    """
    import cv2
    h = background_bgr.shape[0]
    half = half or max(12.0, 0.025 * h)
    g = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(0.02 * h)) | 1)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8)).astype(float)
    c = {kk: np.asarray(v, float) for kk, v in corners.items()}
    lines = {"near": ("NL", "NR"), "right": ("NR", "FR"), "far": ("FR", "FL"), "left": ("FL", "NL")}
    found = {name: _snap_line(th, c[a], c[b], half * (0.6 if name == "far" else 1.0)) for name, (a, b) in lines.items()}
    pairs = {"NL": ("near", "left"), "NR": ("near", "right"), "FR": ("far", "right"), "FL": ("far", "left")}
    out, moved = {}, {}
    for kk, (l1, l2) in pairs.items():
        p = None
        if found[l1] and found[l2]:
            p = _intersect(found[l1], found[l2])
        if p is not None and np.linalg.norm(p - c[kk]) <= half * 1.5:
            out[kk] = (float(p[0]), float(p[1]))
            moved[kk] = round(float(np.linalg.norm(p - c[kk])), 1)
        else:
            out[kk] = (float(c[kk][0]), float(c[kk][1]))
    report = {"linesFound": [n for n, v in found.items() if v], "moved": moved,
              "innerLines": round(inner_support(th, homography(out)), 2)}
    return out, report


def inner_support(th: np.ndarray, H: np.ndarray, tol: float = 4.0, min_val: float = 12.0) -> float:
    """Share of points on the near kitchen line, centre line and net-side halves that land on paint.

    Four corners can snap onto the wrong lines (a neighbouring court, the kitchen line); then the inner lines the
    map predicts fall on bare court. A real fit puts most of them on paint.
    """
    segs = [((0, 15), (20, 15)), ((10, 0), (10, 15)), ((0, 29), (20, 29)), ((10, 29), (10, 44))]
    hits = n = 0
    for (x0, y0), (x1, y1) in segs:
        for f in np.linspace(0.1, 0.9, 25):
            cx, cy = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
            px, py = to_image(H, cx, cy)
            xs = np.arange(int(px - tol), int(px + tol) + 1)
            ys = np.arange(int(py - tol), int(py + tol) + 1)
            if xs.min() < 0 or ys.min() < 0 or xs.max() >= th.shape[1] or ys.max() >= th.shape[0]:
                continue
            n += 1
            hits += th[ys.min():ys.max() + 1, xs.min():xs.max() + 1].max() > min_val
    return hits / n if n else 0.0


def place(H: np.ndarray, box, frame_h: int) -> dict:
    """Where a person stands on the court: {'x', 'y', 'cut'}.

    'cut' means the feet are below the bottom of the picture (a near player standing behind the baseline);
    the point then is where the bottom edge of the picture meets the court under them, a little in front of
    the real spot.
    """
    x0, y0, x1, y1 = [float(v) for v in box]
    cut = y1 >= frame_h * 0.985  # YOLO stops a few pixels short of the edge
    cx, cy = to_court(H, (x0 + x1) / 2, min(y1, frame_h - 1))
    return {"x": round(cx, 2), "y": round(cy, 2), "cut": bool(cut)}


def on_court(pos: dict, side_margin: float = 5.0, back_margin: float = 14.0) -> bool:
    return -side_margin <= pos["x"] <= WIDTH + side_margin and -back_margin <= pos["y"] <= LENGTH + back_margin
