"""Follow one ball through a rally, including the frames where it can't be seen (Dec 28 2026).

The detector offers a few spots per frame, and its best one is often a ball on another court. follow() picks at most
one spot per frame so that the whole path makes sense: a ball keeps its speed and direction except at a sound, doesn't
sit still, and stays near our court. fill() then works out the frames in between, where the net or a player hides the
ball, from the path on both sides. On John's 115 tapped balls (moments around hits, 6 games) the detector's best spot
was right 85 times and this path 112 times (the sideline rule was added after looking at the misses, so expect a
little less on a new game).
"""
from __future__ import annotations

import math

import numpy as np

SPOTS = 2          # detector spots considered per frame
GAP = 45           # longest stretch bridged, in frames (0.75 s at 60 fps)
MISS = 0.35        # cost of a frame without a spot (halved, at most 20 frames' worth)
TURN, TURN_SOUND = 5.0, 1.5  # most a sharp turn can cost: anywhere, and at a sound
BEND = 2.5         # cost of bending more than gravity and jitter explain
SLOW_PX = 1.5      # a spot moving less than this per frame looks like something lying around
STILL = 2.0        # cost of a spot that something occupies for seconds
OUTSIDE = 1.0      # cost of being 10+ ft outside the sidelines (grows from 5 ft)
SOUND_LAG = 0.06   # a sound is heard this long after the picture shows it


def scale(y):
    """Rough picture size of a foot at this height, relative to the near side of the court."""
    return np.clip(0.25 + (y - 200) / 600, 0.25, 1.2)


def _outside(H, X):
    """Feet outside the court's sidelines at each spot's picture height (above the far line: at the far line)."""
    from .court import LENGTH, to_image
    L0, L1, R0, R1 = to_image(H, 0, 0), to_image(H, 0, LENGTH), to_image(H, 20, 0), to_image(H, 20, LENGTH)
    y = np.maximum(X[:, 1], max(L1[1], R1[1]))
    xl = L1[0] + (L0[0] - L1[0]) * (y - L1[1]) / (L0[1] - L1[1])
    xr = R1[0] + (R0[0] - R1[0]) * (y - R1[1]) / (R0[1] - R1[1])
    return np.maximum(np.maximum(xl - X[:, 0], X[:, 0] - xr), 0) / (np.maximum(xr - xl, 1) / 20)


def follow(frames: list[dict], H, sounds: list[float]) -> dict[int, tuple[float, float]]:
    """{frame number (from the first frame, 60 per second): (x, y)} of the ball's path. frames: the ball detector's
    [{'t', 'c': [[x, y, area, score], ...]}] sorted by time; sounds: sound times."""
    if not frames:
        return {}
    t0 = frames[0]["t"]
    F, X, S = [], [], []
    for f in frames:
        k = int(round((f["t"] - t0) * 60))
        for c in f["c"][:SPOTS]:
            F.append(k); X.append((c[0], c[1])); S.append(c[3])
    n = len(F)
    if n < 4:
        return {}
    F, X, S = np.array(F), np.array(X, float), np.array(S, float)
    dist = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1])
    apart = np.abs(F[:, None] - F[None, :]) / 60
    still = ((dist < 6) & (apart < 2.5) & (apart > 0.25)).sum(1) / 60.0
    w = (S - 0.45) * 2.0 + 0.4 - STILL * np.minimum(still, 1.0) - OUTSIDE * np.clip((_outside(H, X) - 5) / 5, 0, 1)
    snd = np.array([(s - SOUND_LAG - t0) * 60 for s in sounds])
    first = np.searchsorted(F, F, "left")
    size = np.maximum(scale(X[:, 1]), 0.25)
    # best[j][q]: best path whose last step is prev[j][q] -> j
    best, prev, back = [None] * n, [None] * n, [None] * n
    for j in range(n):
        pre = np.arange(np.searchsorted(F, F[j] - GAP), first[j])
        dt = (F[j] - F[pre]).astype(float)
        v = (X[j] - X[pre]) / dt[:, None]
        sp = np.hypot(v[:, 0], v[:, 1])
        ok = sp < 130 * np.maximum(size[pre], size[j]) + 5
        pre, dt, v, sp = pre[ok], dt[ok], v[ok], sp[ok]
        e = w[j] - MISS * np.minimum(dt - 1, 20) * 0.5 - np.clip(1 - sp / SLOW_PX, 0, 1)
        b, bk = np.empty(len(pre)), np.full(len(pre), -1)
        for q, i in enumerate(pre):
            b[q] = w[i] + e[q] - 3.0  # the path starts here
            ii = prev[i]
            if not len(ii):
                continue
            di = F[i] - F[ii]
            vi = (X[i] - X[ii]) / di[:, None]
            dv = np.hypot(vi[:, 0] - v[q, 0], vi[:, 1] - v[q, 1])
            allow = 1.5 / np.minimum(dt[q], di) + 0.9 * size[i] * (dt[q] + di) / 2
            near = len(snd) and np.abs(snd - F[i]).min() < 4.2 + dt[q]
            z = best[i] - np.minimum(BEND * np.maximum(0, dv / allow - 1), TURN_SOUND if near else TURN) + e[q]
            k = int(np.argmax(z))
            if z[k] > b[q]:
                b[q], bk[q] = z[k], k
        best[j], prev[j], back[j] = b, pre, bk
    ends = [(best[j].max(), j) for j in range(n) if len(best[j])]
    if not ends:
        return {}
    j = max(ends)[1]
    k, path = int(np.argmax(best[j])), []
    while True:
        path.append(j)
        i, k2 = prev[j][k], back[j][k]
        if k2 < 0:
            path.append(i)
            break
        j, k = i, k2
    return {int(F[j]): (float(X[j, 0]), float(X[j, 1])) for j in path}


def _curve(path, keys, q, step):
    """A smooth curve (x and y polynomials in frames from keys[q]) through the path just before or after a gap,
    stopping where the path turns."""
    fr = [keys[q]]
    while len(fr) < 9:
        nx = q + step * len(fr)
        if not 0 <= nx < len(keys) or abs(keys[nx] - fr[-1]) > 4:
            break
        fr.append(keys[nx])
    for n in range(len(fr), 0, -1):
        d = np.array(fr[:n], float) - fr[0]
        xy = np.array([path[f] for f in fr[:n]])
        deg = 2 if n >= 7 and np.ptp(d) >= 7 else 1 if n >= 2 else 0
        p = [np.polyfit(d, xy[:, c], deg) for c in (0, 1)]
        if n <= 2 or max(np.abs(np.polyval(p[c], d) - xy[:, c]).max() for c in (0, 1)) < 3:
            return p


def fill(path: dict, t0: float, sounds: list[float]) -> dict[int, tuple[float, float, bool]]:
    """{frame number: (x, y, seen)} for every frame from the path's first to its last. A gap follows the curves on
    both sides to where they meet (at a sound, if one falls in the gap)."""
    keys = sorted(path)
    out = {k: (*path[k], True) for k in keys}
    snd = [(s - SOUND_LAG - t0) * 60 for s in sounds]
    for q in range(len(keys) - 1):
        a, b = keys[q], keys[q + 1]
        n = b - a
        A, B = np.array(path[a]), np.array(path[b])
        if n < 2:
            continue
        if n <= 4:
            for f in range(a + 1, b):
                out[f] = (*(A + (B - A) * (f - a) / n), False)
            continue
        pa, pb = _curve(path, keys, q, -1), _curve(path, keys, q + 1, 1)
        s = np.arange(n + 1)
        fa = np.stack([np.polyval(p, s) for p in pa], -1)
        fb = np.stack([np.polyval(p, s - n) for p in pb], -1)
        d = np.hypot(*(fa - fb).T)
        at = [x - a for x in snd if a - 2 <= x <= b + 2]
        k = int(np.argmin(d + (np.min([np.abs(s - x) for x in at], 0) * 2.0 if at else 0)))
        mid = (fa[k] + fb[k]) / 2
        meet = d[k] <= 120 and np.hypot(*(mid - (A + B) / 2)) <= np.hypot(*(B - A)) + 60
        if not meet:
            mid = A + (B - A) * k / n
        for i in range(1, n):
            if i <= k:
                p = fa[i] + (mid - fa[k]) * i / max(k, 1) if meet else A + (mid - A) * i / max(k, 1)
            else:
                r = (n - i) / max(n - k, 1)
                p = fb[i] + (mid - fb[k]) * r if meet else B + (mid - B) * r
            out[a + i] = (float(p[0]), float(p[1]), False)
    return out


def ball_path(frames: list[dict], H, sounds: list[float], a: float, b: float) -> tuple[dict, float]:
    """(the ball's path from second a to b, time of its frame 0)."""
    w = [f for f in frames if a <= f["t"] <= b]
    if not w:
        return {}, a
    s = [x for x in sounds if a - 1 <= x <= b + 1]
    return fill(follow(w, H, s), w[0]["t"], s), w[0]["t"]
