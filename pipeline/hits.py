"""Which sounds in a rally are really hits, and which side hit them, from the ball's path (Dec 28 2026).

Many sounds kept in a rally come while the ball is in mid-flight (bounces, other courts), and each one flips who hit
every later shot. For each sound a small model (models/hit_check.json, made by tools/train_hit_check.py from John's
who-hit tags) reads how the followed ball (track.py) turns at it and how close it is to each side's wrists, and gives
the chances of "not a hit", "near side hit it" and "far side hit it". clean() keeps the likeliest back-and-forth.
"""
from __future__ import annotations

import math

import numpy as np

from .serve import KP, _load, swing_side
from .track import SOUND_LAG, ball_path, scale

MISSING = -99.0
SLIP = 0.08       # chance the same side hits twice in a row in the list (a hit in between was not heard)
MIN_GAP = 0.35    # two hits closer than this are very unlikely
MAX_GAP = 2.6     # a longer wait between hits is unlikely
SERVE_SIDE = 0.5  # how much of its own reading decides which side served (0.3 and 0.5 change the same rallies)
WRISTS = (3 + 2 * KP.index(9), 3 + 2 * KP.index(10))


def features(q: dict, path: dict, t0: float) -> list[float]:
    """The model's inputs for one sound (without the gaps to its neighbours)."""
    nan = float("nan")
    fr = q.get("pose") or []
    x = [q["db"], q["rise"], {"A": 1, "B": -1}.get(swing_side(fr), 0)]
    sw = {"A": nan, "B": nan}
    if len(fr) == 5 and fr[3] and fr[4]:
        for s, a in fr[3].items():
            b = fr[4].get(s)
            if b:
                sw[s[0]] = np.nanmax([sw[s[0]], max(math.dist(a[i:i + 2], b[i:i + 2]) for i in WRISTS) / max(a[2], 1)])
    x += [sw["A"], sw["B"]]
    i = int(round((q["t"] - SOUND_LAG - t0) * 60))

    def leg(a, b):  # speed over a stretch of frames, and the share of it that was seen
        k = [j for j in range(i + a, i + b + 1) if j in path]
        if len(k) < 3:
            return None
        return np.polyfit(np.array(k) - i, np.array([path[j][:2] for j in k], float), 1)[0], sum(path[j][2] for j in k) / len(k)

    p = next((path[j][:2] for j in (i, i - 1, i + 1, i - 2, i + 2) if j in path), None)
    s = float(scale(p[1])) if p else nan
    x += list(p) if p else [nan, nan]
    for A, B in ((leg(-14, -2), leg(3, 15)), (leg(-32, -3), leg(4, 32))):
        if A and B:
            va, vb = A[0], B[0]
            na, nb = math.hypot(*va), math.hypot(*vb)
            x += [va[1] / s, vb[1] / s, (vb[1] - va[1]) / s, math.hypot(*(vb - va)) / s, float(va @ vb / (na * nb + 1e-6)), nb - na, A[1], B[1]]
        else:
            x += [nan] * 8
    wd = {"A": nan, "B": nan}
    if len(fr) > 3 and fr[3]:
        for slot, a in fr[3].items():
            d = [math.dist((a[k], a[k + 1]), path[j][:2]) / max(a[2], 1) for k in WRISTS for j in range(i - 4, i + 5) if j in path]
            if d:
                wd[slot[0]] = np.nanmin([wd[slot[0]], min(d)])
    x += [wd["A"], wd["B"], np.nanmin([wd["A"], wd["B"], 9])]
    for o in (-36, -24, -12, 12, 24, 36):
        x.append(path[i + o][1] - p[1] if p and i + o in path else nan)
    return x


def rows(sounds: list[dict], path: dict, t0: float) -> list[list[float]]:
    """features() of a rally's sounds (in time order) plus the gaps to the sounds before and after."""
    out = []
    for k, q in enumerate(sounds):
        x = features(q, path, t0) + [q["t"] - sounds[k - 1]["t"] if k else 9.0, sounds[k + 1]["t"] - q["t"] if k + 1 < len(sounds) else 9.0]
        out.append([MISSING if v != v else float(v) for v in x])
    return out


def chances(model: dict, X) -> np.ndarray:
    """[not a hit, near side, far side] per row: the average of the model's trees ([feature, threshold, left, right,
    chances], feature -1 for a leaf)."""
    out = np.zeros((len(X), 3))
    for r, x in enumerate(X):
        for tree in model["trees"]:
            n = 0
            while tree[n][0] >= 0:
                n = tree[n][2] if x[tree[n][0]] <= tree[n][1] else tree[n][3]
            out[r] += tree[n][4]
    return out / len(model["trees"])


def likeliest(ts: list[float], P) -> dict[int, str]:
    """{sound number: side}: the hits that best fit the chances and a ball going back and forth. The first sound (the
    serve) always stays, and its own reading of who hit it counts too: when it did not, a serve and a third shot both
    clearly from one side became "serve, return", and the real return between them was dropped (IMG_4792 8:10)."""
    L = np.log(np.clip(P, 1e-4, 1))
    serve = SERVE_SIDE * (L[0, 1:] - L[0, 1:].max())
    L = L[:, 1:] - L[:, :1]
    best = {(0, 0): (serve[0], None), (0, 1): (serve[1], None)}
    for k in range(1, len(ts)):
        for s in (0, 1):
            c = [(best[j, u][0] + math.log(SLIP if u == s else 1 - SLIP) - (6 if ts[k] - ts[j] < MIN_GAP else 0)
                  - (3 if ts[k] - ts[j] > MAX_GAP else 0), (j, u)) for j in range(k) for u in (0, 1)]
            z = max(c)
            best[k, s] = (z[0] + L[k, s], z[1])
    at, out = max(best, key=lambda k: best[k][0]), {}
    while at:
        out[at[0]] = "AB"[at[1]]
        at = best[at][1]
    return out


def wrists(sounds: list[dict]) -> dict:
    """{sound time: [(x, y, player height), ...]} of the wrists seen at each sound."""
    return {q["t"]: [(a[i], a[i + 1], max(a[2], 1)) for a in q["pose"][3].values() for i in WRISTS]
            for q in sounds if len(q.get("pose") or []) > 3 and q["pose"][3]}


def load_model() -> dict | None:
    return _load("hit_check.json")


KEEP_LAST = 0.98  # a rally's own last sounds stay if the in-point check is this sure they were part of the point


def clean(clips: list[dict], pops: list[dict], frames: list[dict], H, model: dict, rp=None,
          in_point: dict | None = None) -> tuple[list[dict], int, int]:
    """Each rally's sounds become its hits: mid-flight sounds go, hits left out in the middle come back, and every
    kept sound gets 'side' (who hit it). Returns (clips, sounds dropped, sounds added). A rally whose ball was not
    followed stays as it was. in_point ({sound time: chance}, from serve.in_point_probs): sounds the rally had after
    its last kept hit come back when the chance is at least KEEP_LAST (Dec 29: on the 8 marked games, with the
    setting picked on the other 7 each time, rally ends 201 -> 204 of 236; the hit check alone cut 9 rallies short)."""
    from .rallies import RallyParams
    rp = rp or RallyParams()
    ps = sorted(pops, key=lambda q: q["t"])
    ts = [q["t"] for q in ps]
    reach = wrists(ps)
    out, gone, new = [], 0, 0
    for c in clips:
        a, b = c["pops"][0]["t"], c["pops"][-1]["t"]
        path, t0 = ball_path(frames, H, ts, a - 0.6, b + 1.2, reach)
        g = [q for q in ps if a <= q["t"] <= b]
        if len(g) < 2 or len(path) < 6:
            out.append(c)
            continue
        keep = likeliest([q["t"] for q in g], chances(model, rows(g, path, t0)))
        kept = [{**g[k], "side": keep[k]} for k in sorted(keep)]
        if in_point:
            for q in c["pops"]:
                if q["t"] > kept[-1]["t"] and in_point.get(q["t"], 0.0) >= KEEP_LAST:
                    kept.append({**q, "side": "B" if kept[-1]["side"] == "A" else "A"})
        old = {q["t"] for q in c["pops"]}
        now = {q["t"] for q in kept}
        gone += len(old - now)
        new += len(now - old)
        out.append({**c, "pops": kept, "tEnd": round(kept[-1]["t"] + rp.tail_sec, 2)})
    return out, gone, new
