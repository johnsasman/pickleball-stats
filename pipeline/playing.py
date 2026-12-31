"""Is the point still being played? Read from the ball's movement alone, with no sound (Dec 30 2026).

Soft exchanges at the net are often too quiet to hear, but the followed ball shows them: it keeps turning, crossing the
net and coming back at a rally's pace, where a dead ball bounces in place, rolls or is carried. inputs() describes that
movement ten times a second, from 2 s before to 1.5 s after each moment, and the check (models/playing_check.json,
trained by tools/train_playing.py on John's marked points) turns it into a chance that the point is still on.
"""
from __future__ import annotations

import numpy as np

from .serve import _load
from .track import scale

STEP = 0.1           # seconds between readings
AFTER = 1.5          # seconds of the ball needed after a moment to read it
WINDOWS = ((-120, -60), (-60, -24), (-24, 0), (0, 24), (24, 60), (60, 90))  # frames around the moment
SPANS = ((-60, 0), (0, 60), (-30, 30))
TURN = 2.5           # the ball turns when its speed changes this much (pixels a frame, for a foot at its height)
LEAN = 0.1           # how much the doubt goes to a point still on (0 to 1)


def inputs(path: dict, t0: float, H, times) -> np.ndarray:
    """One row per moment (video times) of what the followed ball does around it."""
    H, K = np.asarray(H, float), np.array(sorted(path))
    first, n = K[0], K[-1] - K[0] + 1
    at, i = np.array([path[k][:2] for k in K], float), np.arange(n)
    x, y = (np.interp(i, K - first, at[:, c]) for c in (0, 1))
    size = np.interp(i, K - first, scale(at[:, 1]))
    seen = np.zeros(n)
    seen[K - first] = [bool(path[k][2]) for k in K]
    smooth = lambda v: np.convolve(np.pad(v, 1, "edge"), np.ones(3) / 3, "valid")
    P = np.pad(np.c_[smooth(x), smooth(y)], ((6, 6), (0, 0)), "edge")
    before, after = (P[6:-6] - P[:-12]) / 6 / size[:, None], (P[12:] - P[6:-6]) / 6 / size[:, None]
    turn, speed = np.hypot(*(after - before).T), np.hypot(*after.T)
    turns, bounce, back = np.zeros(n), np.zeros(n), np.zeros(n)
    for j in range(12, n - 12):
        if turn[j] > TURN and turn[j] >= turn[j - 9:j + 10].max():
            (ax, ay), (bx, by) = before[j], after[j]
            turns[j] = 1
            bounce[j] = ay > 0.3 and by < 0.35 * ay and abs(bx - ax) < 0.6 * abs(ax) + 1.9
            back[j] = bx * ax < 0 and abs(bx - ax) > 2
    q = np.c_[x, y, np.ones(n)] @ H.T
    up = q[:, 2] * (H @ [960, 900, 1])[2] > 0  # False above the horizon
    cx = np.clip(q[:, 0] / q[:, 2], -20, 40)
    cy = np.clip(np.where(up, q[:, 1] / q[:, 2], 90), -15, 90)
    net = np.zeros(n)
    net[1:] = np.sign(cy[1:] - 22) != np.sign(cy[:-1] - 22)
    hit = turns - bounce
    sums = [np.r_[0, np.cumsum(v)] for v in (seen, speed > 4, speed < 1, turns, bounce, hit, back, net, cy > 24, cy < 20,
                                             speed, (cx < -2) | (cx > 22))]
    out = []
    for t in times:
        j = int(np.clip(int(round((t - t0) * 60, 3)) - first, 0, n - 1))
        row = [c[np.clip(j + b, 0, n)] - c[np.clip(j + a, 0, n)] for c in sums for a, b in WINDOWS]
        row += [cx[j], cy[j], y[j] / size[j]]
        for a, b in SPANS:
            z = slice(max(j + a, 0), max(j + b, 1))
            row += [np.ptp(x[z]) / 100, np.ptp(y[z]) / 100, cy[z].min(), cy[z].max(), cx[z].min(), cx[z].max()]
        for v in (hit, bounce, back, net):  # frames since the last one, and to the next
            a, b = np.flatnonzero(v[max(0, j - 180):j]), np.flatnonzero(v[j:j + 90])
            row += [min(j, 180) - a[-1] if len(a) else 200, b[0] if len(b) else 100]
        out.append(row)
    return np.array(out, float)


def load_model() -> dict | None:
    return _load("playing_check.json")


def alive(model: dict, path: dict, t0: float, H, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """(moments from a on, up to b or as far as the ball was followed; how surely the point is still on at each: 1 it
    is, -1 it is over)."""
    from .rallies import tree_model_proba
    ts = np.arange(a, min(b, t0 + max(path) / 60 - AFTER), STEP)
    if not len(ts):
        return ts, ts
    p = np.clip(tree_model_proba(model, inputs(path, t0, H, ts).tolist()), 0.02, 0.98)
    return ts, np.log(p / (1 - p)) / np.log(0.98 / 0.02)


def end(ts: np.ndarray, sure: np.ndarray) -> float | None:
    """The moment that best splits the readings into a point still on and one that is over."""
    return float(ts[0] + STEP * np.r_[0, np.cumsum(sure + LEAN)].argmax()) if len(ts) else None
