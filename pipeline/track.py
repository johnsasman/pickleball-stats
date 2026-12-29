"""Follow one ball through a rally, including the frames where it can't be seen (Dec 28 2026).

The detector offers a few spots per frame, and its best one is often a ball on another court. follow() picks at most
one spot per frame so that the whole path makes sense: a ball keeps its speed and direction except at a sound, doesn't
sit still, and stays near our court. fill() then works out the frames in between, where the net or a player hides the
ball, from the path on both sides. On John's 115 tapped balls (moments around hits, 6 games) the detector's best spot
was right 85 times and this path 114 times (rules were added after looking at the misses, so expect less on a new game).
"""
from __future__ import annotations

import math

import numpy as np

SPOTS = 2          # detector spots considered per frame
GAP = 45           # longest stretch bridged, in frames (0.75 s at 60 fps)
MISS = 0.35        # cost of a frame without a spot (halved, at most 20 frames' worth)
TURN, TURN_SOUND = 5.0, 1.5  # most a sharp turn can cost: anywhere, and at a sound
BEND = 2.5         # cost of bending more than gravity and jitter explain
DRAG = 0.1         # share of its speed a ball may lose per frame (a hard hit slows fast in the picture as it flies away)
SPEEDUP = 0.03     # the same for gaining speed: only a swinging paddle does that
SLOW_PX = 1.5      # a spot moving less than this per frame looks like something lying around
STILL = 2.0        # cost of a spot that something occupies for seconds
ONE_ARC, ARC_SOUND = 8, 3  # px a single flight may miss the path by when it bridges a gap: anywhere, and at a sound...
REACH = 0.33       # ...with a wrist this close to it (player heights), when somebody may have hit it
PERSPECTIVE = 0.3  # how weakly a single flight is held towards no perspective
ISLAND = 40        # px (near side) a lone spot in a gap may sit off the joined-up path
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
    lo = np.searchsorted(F, F - GAP)
    K = int((first - lo).max())
    if K < 1:
        return {}
    # row j, column q: the step from spot lo[j] + q to spot j: the best path ending with it, and that step's speed
    best = np.full((n, K), -np.inf)
    back = np.full((n, K), -1)
    V, D = np.zeros((n, K, 2)), np.ones((n, K))
    SP = np.zeros((n, K))
    for j in range(n):
        m = first[j] - lo[j]
        if m < 1:
            continue
        pre = np.arange(lo[j], first[j])
        dt = (F[j] - F[pre]).astype(float)
        v = (X[j] - X[pre]) / dt[:, None]
        sp = np.hypot(v[:, 0], v[:, 1])
        e = w[j] - MISS * np.minimum(dt - 1, 20) * 0.5 - np.clip(1 - sp / SLOW_PX, 0, 1)
        dv = np.hypot(V[pre, :, 0] - v[:, :1], V[pre, :, 1] - v[:, 1:])
        h = (dt[:, None] + D[pre]) / 2
        allow = 1.5 / np.minimum(dt[:, None], D[pre]) + 0.9 * size[pre, None] * h + np.minimum(h, 3) * np.where(sp[:, None] < SP[pre], DRAG * SP[pre], SPEEDUP * sp[:, None])
        most = np.full(m, TURN)
        if len(snd):
            most[np.abs(snd[:, None] - F[pre]).min(0) < 4.2 + dt] = TURN_SOUND
        z = best[pre] - np.minimum(BEND * np.maximum(0, dv / allow - 1), most[:, None])
        k = z.argmax(1)
        top = z[np.arange(m), k]
        begin = w[pre] - 3.0  # the path starts here
        go = top > begin
        ok = sp < 130 * np.maximum(size[pre], size[j]) + 5
        best[j, :m] = np.where(ok, np.where(go, top, begin) + e, -np.inf)
        back[j, :m] = np.where(go, k, -1)
        V[j, :m], D[j, :m], SP[j, :m] = v, dt, sp
    j, k = np.unravel_index(int(best.argmax()), best.shape)
    if not np.isfinite(best[j, k]):
        return {}
    path = []
    while True:
        path.append(j)
        i, k2 = lo[j] + k, back[j, k]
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




def _one_arc(path, keys, q, loose, tight, near):
    """One flight through both sides of a gap, as a camera sees it (a parabola in perspective), when a single flight
    fits both sides: nobody hit the ball in between. Returns a function of frames from the gap's start, or None."""
    a = keys[q]
    L = [f for f in keys[max(0, q - 11):q + 1] if a - f <= 14]
    R = [f for f in keys[q + 1:q + 13] if f - keys[q + 1] <= 14]
    L = L[-_straight(path, L[::-1]):]  # stop at a turn on either side
    R = R[:_straight(path, R)]
    if len(L) < 5 or len(R) < 5:
        return None
    d = (np.array(L + R, float) - a) / 10
    xy = np.array([path[f] for f in L + R])
    mid = xy.mean(0)
    x, y = ((xy - mid) / 100).T
    o, z = np.ones_like(d), np.zeros_like(d)
    M = np.block([[np.stack([o, d, d * d, z, z, z, -x * d], 1)], [np.stack([z, z, z, o, d, d * d, -y * d], 1)]])
    M = np.vstack([M, [0, 0, 0, 0, 0, 0, PERSPECTIVE]])  # weakly towards no perspective
    c = np.linalg.lstsq(M, np.concatenate([x, y, [0]]), rcond=None)[0]

    def at(f):
        t = np.asarray(f, float) / 10
        w = 1 + c[6] * t
        return np.stack([(c[0] + c[1] * t + c[2] * t * t) / w, (c[3] + c[4] * t + c[5] * t * t) / w], -1) * 100 + mid

    span = np.arange(L[0] - a, R[-1] - a + 1)
    if (1 + c[6] * span / 10).min() < 0.3:
        return None
    # at a sound the ball may have been hit, unless every wrist was out of reach of this flight
    hit = any(ws is None or any(math.dist(at(f), (wx, wy)) < REACH * h for wx, wy, h in ws) for f, ws in near)
    if np.hypot(*(at(d * 10) - xy).T).max() > (tight if hit else loose):
        return None
    return at


def _straight(path, fr):
    """How many of these frames (going away from the gap) lie on one smooth curve."""
    for n in range(len(fr), 4, -1):
        d = np.array(fr[:n], float) - fr[0]
        xy = np.array([path[f] for f in fr[:n]])
        if max(np.abs(np.polyval(np.polyfit(d, xy[:, c], 2), d) - xy[:, c]).max() for c in (0, 1)) < 3:
            return n
    return min(len(fr), 4)


def _bridge(path, keys, q, sounds):
    """The frames between keys[q] and keys[q + 1] -> ({frame: (x, y)}, whether the paths on both sides join up).
    sounds: [(frame, wrists at it or None)]."""
    a, b = keys[q], keys[q + 1]
    n = b - a
    A, B = np.array(path[a]), np.array(path[b])
    if n <= 4:
        return {f: tuple(A + (B - A) * (f - a) / n) for f in range(a + 1, b)}, True
    near = [(f - a, ws) for f, ws in sounds if a - 2 <= f <= b + 2]
    one = _one_arc(path, keys, q, ONE_ARC, ARC_SOUND, near)
    if one is not None:
        return {a + i: tuple(one(i)) for i in range(1, n)}, True
    pa, pb = _curve(path, keys, q, -1), _curve(path, keys, q + 1, 1)
    s = np.arange(n + 1)
    fa = np.stack([np.polyval(p, s) for p in pa], -1)
    fb = np.stack([np.polyval(p, s - n) for p in pb], -1)
    d = np.hypot(*(fa - fb).T)
    # the meeting point must be reachable from both ends at about the ball's speed there
    mids = (fa + fb) / 2
    lim = lambda c: 1.5 * max(np.hypot(*(np.polyval(np.polyder(z), 0) for z in c)), 4)
    jump = np.maximum(np.hypot(*(mids - A).T) - lim(pa) * np.maximum(s, 1), 0) + np.maximum(np.hypot(*(mids - B).T) - lim(pb) * np.maximum(n - s, 1), 0)
    k = int(np.argmin(d + jump + (np.min([np.abs(s - x) for x, _ in near], 0) * 2.0 if near else 0)))
    mid, meet = mids[k], d[k] <= 120 and jump[k] <= 40
    if not near and np.hypot(*(mid - (A + B) / 2)) > np.hypot(*(B - A)) + 60:  # nobody hit it: no far detour
        meet = False
    if not meet:
        mid = A + (B - A) * k / n
    out = {}
    for i in range(1, n):
        if i <= k:
            p = fa[i] + (mid - fa[k]) * i / max(k, 1) if meet else A + (mid - A) * i / max(k, 1)
        else:
            r = (n - i) / max(n - k, 1)
            p = fb[i] + (mid - fb[k]) * r if meet else B + (mid - B) * r
        out[a + i] = tuple(p)
    return out, bool(meet)


def drop_islands(path: dict, sounds) -> dict:
    """Without any lone spot in the middle of a gap that sits well off where the paths on both sides join up: a paddle
    swinging at a ball that can't be seen."""
    keys = sorted(path)
    q = 1
    while q < len(keys) - 1:
        f = keys[q]
        if f - keys[q - 1] > 1 and keys[q + 1] - f > 1:
            rest = keys[:q] + keys[q + 1:]
            way, meet = _bridge(path, rest, q - 1, sounds)
            if meet and math.dist(way[f], path[f]) > ISLAND * scale(path[f][1]):
                keys = rest
                continue
        q += 1
    return {f: path[f] for f in keys}


def fill(path: dict, t0: float, sounds: list[float], wrists: dict | None = None) -> dict[int, tuple[float, float, bool]]:
    """{frame number: (x, y, seen)} for every frame from the path's first to its last. A gap follows the curves on
    both sides to where they meet (at a sound, if one falls in the gap), or one single flight when that fits both sides.
    wrists: {sound time: [(x, y, player height), ...]}."""
    snd = [((t - SOUND_LAG - t0) * 60, (wrists or {}).get(t)) for t in sounds]
    path = drop_islands(path, snd)
    keys = sorted(path)
    out = {k: (*path[k], True) for k in keys}
    for q in range(len(keys) - 1):
        if keys[q + 1] - keys[q] > 1:
            out.update({f: (float(x), float(y), False) for f, (x, y) in _bridge(path, keys, q, snd)[0].items()})
    return out


def ball_path(frames: list[dict], H, sounds: list[float], a: float, b: float, wrists: dict | None = None) -> tuple[dict, float]:
    """(the ball's path from second a to b, time of its frame 0)."""
    w = [f for f in frames if a <= f["t"] <= b]
    if not w:
        return {}, a
    s = [x for x in sounds if a - 1 <= x <= b + 1]
    return fill(follow(w, H, s), w[0]["t"], s, wrists), w[0]["t"]
