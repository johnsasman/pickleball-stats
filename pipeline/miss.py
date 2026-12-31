"""Where a missed shot went: into the net, short (it bounced before the net), wide left, wide right or long (Dec 31 2026).

Read from the followed ball after the rally's last hit (pipeline/ending.py calls read() on the same path). Two parts:
- A first bounce past the net that is clearly outside a line settles it: long or wide by where it came down.
- Otherwise a check learned from John's marked misses (models/miss_check.json, tools/train_miss.py). It is told, for
  every bounce on the hitter's side, whether the ball then kept going toward the net (it bounced short) or came back
  (the net had already stopped it).

John marked left and right as seen on the video, so the check works that way. The app stores them from the hitter's
point of view (his decision, Dec 31): the two are swapped for a hitter on the far side.
"""
from __future__ import annotations

import numpy as np

from .court import to_court
from .flight import bounces, scale
from .serve import _load
from .track import SOUND_LAG

PLACES = ("net", "short", "wide_left", "wide_right", "long")
NONE = -60.0               # a value that could not be read
OUT_FT, TOO_FAR = 0.5, 15  # a bounce this many feet outside a line is out; much farther is not the ball's first bounce
SPANS = ((0, 20), (20, 40), (40, 60), (60, 90), (90, 150))  # frames after the last hit


def _speed(k, uv, i, a, b):
    z = (k >= i + a) & (k <= i + b)
    return np.polyfit(k[z] - i, uv[z], 1)[0] * 60 if z.sum() >= 4 else None


def forward_bounces(D: dict, H, way: int) -> list[float]:
    """The down-to-up turns of the ball on the hitter's side of the net, and how far toward the net it got from each to
    the next one. D: {frame: (x, y, seen)}, frame 0 = the last hit; way: 1 for a near hitter, -1 for a far one."""
    if len(D) < 12:
        return [NONE] * 14
    k = np.array(sorted(D))
    uv = np.array([D[i][:2] for i in k], float)
    turns = []
    for i in k:
        if i < 2 or not D[i][2]:
            continue
        pre, post = ([D[j][1] for j in r if j in D] for r in (range(i - 6, i), range(i + 1, i + 7)))
        if len(pre) < 3 or len(post) < 3 or (turns and i - turns[-1][0] <= 5):
            continue
        v, s = D[i][1], max(float(scale(D[i][1])), 0.3)
        if v >= max(pre + post) - 0.01 and v - min(pre) > 2 * s and v - min(post) > 1.2 * s:
            a, b = _speed(k, uv, i, -7, -1), _speed(k, uv, i, 1, 7)
            if a is not None and b is not None:
                x, y = to_court(H, *D[i][:2])
                turns.append((i, x, (y - 22) * way, a / s, b / s))
    got = []
    for n, (i, x, y, a, b) in enumerate(turns[:-1]):
        # a bounce keeps its way sideways and comes up no faster than it went down; a hit does not
        if y < 1 and abs(b[0] - a[0]) < 0.7 * abs(a[0]) + 90 and -b[1] < 1.05 * a[1]:
            j, x2, y2 = turns[n + 1][:3]
            if j - i < 70 and y2 < 6:
                got.append((y2 - y, y, i / 60, abs(x2 - x), (j - i) / 60, -b[1] / max(a[1], 1)))
    on, back = [q for q in got if q[0] > 0.8], [q for q in got if q[0] <= 0]
    return [len(turns), len(got), len(on), len(back),
            *(max(on, key=lambda q: min(q[0], 9)) if on else (0, NONE, 9, NONE, NONE, NONE)),
            *(back[0][:3] if back else (0, NONE, 9)), sum(min(q[0], 6) for q in got)]


def read(path: dict, t0: float, H, last: float, near: bool) -> list[float] | None:
    """The check's inputs for a miss by the near or the far side, from the ball after the last hit (sound time)."""
    a, way = last - SOUND_LAG, 1 if near else -1
    at = lambda k: round((t0 + k / 60 - a) * 60)
    D = {at(k): path[k] for k in sorted(path) if at(k) >= -18}
    P = {i: v for i, v in D.items() if -1 <= i <= 150}
    if len(P) < 10:
        return None
    B = [(t - a, x, (y - 22) * way) for t, x, y in bounces(P, a, H) if t > a + 0.08]
    over, own = [b for b in B if b[2] > 0], [b for b in B if b[2] <= 0]
    k = np.array(sorted(P))
    uv = np.array([P[i][:2] for i in k], float)
    C = np.array([to_court(H, *q) for q in uv])
    X, Y = np.clip(C[:, 0], -20, 40), np.clip((C[:, 1] - 22) * way, -30, 45)
    row = [way, len(over), len(own), *(over[0] if over else (9, NONE, NONE)), *(own[0] if own else (9, NONE, NONE))]
    for lo, hi in SPANS:
        z = (k >= lo) & (k < hi)
        row += [np.median(X[z]), np.median(Y[z]), Y[z].max(), np.abs(np.diff(uv[z], axis=0)).sum() / z.sum() if z.sum() > 1 else NONE] if z.any() else [NONE] * 4
    row += [Y.max(), X.min(), X.max(), np.mean([bool(P[i][2]) for i in k]), Y[-1], *forward_bounces(D, H, way)]
    return [round(float(v), 2) for v in row]


def outside(row: list[float]) -> str | None:
    """Long or wide, when the first bounce came past the net and clearly outside a line."""
    t, x, y = row[3:6]
    if t >= 9 or row[6] < t:  # no bounce past the net, or one on the hitter's side first
        return None
    out = {"long": y - 22, "wide_left": -x, "wide_right": x - 20}
    k = max(out, key=out.get)
    return k if OUT_FT < out[k] < TOO_FAR else None


def inputs(row: list[float], fault: bool, own_last: bool, hits: int) -> list[float]:
    """The reading plus what the scoring decided: a serve fault, whether the last recorded hit is by the side that
    missed, and the rally's number of hits."""
    return [*row, float(fault), float(own_last), float(hits)]


def load_model() -> dict | None:
    return _load("miss_check.json")


def place(row: list[float] | None, fault: bool, own_last: bool, hits: int, model: dict | None) -> str | None:
    """Where the miss went, from the hitter's point of view, or None when the ball could not be read."""
    if not row or not model:
        return None
    k = outside(row)
    if not k:
        x, p = inputs(row, fault, own_last, hits), np.zeros(len(PLACES))
        for tree in model["trees"]:
            n = 0
            while tree[n][0] >= 0:
                n = tree[n][2] if x[tree[n][0]] <= tree[n][1] else tree[n][3]
            p += tree[n][4]
        k = PLACES[int(p.argmax())]
    return {"wide_left": "wide_right", "wide_right": "wide_left"}.get(k, k) if row[0] < 0 else k
