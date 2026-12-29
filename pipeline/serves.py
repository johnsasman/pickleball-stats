"""Which sound is the serve: a check on the players' set-up and the ball, used to fix rally starts.

For each paddle sound: the four players' court positions at the sound and 0.2 s before, how far each moved in the
0.6 s before, the ball's path in the 1.25 s after (court-y travel, share seen, start and end, pixels moved), the
loudness and the gaps to the sounds either side. A tree model (models/serve_chooser.json, trained by
tools/train_serve_chooser.py) gives the chance the sound is a serve.

choose() then
- moves a rally's start to a later sound in its first 4 s when that sound looks much more like the serve
  (a ball tap or a bounce just before the serve was being taken as the start), and
- splits a rally at an inner sound that looks like a serve, when it comes more than 1 s after the sound before it
  (the next point had been run into this one).
"""
from __future__ import annotations

import bisect

import numpy as np

from .serve import _load
from .track import SOUND_LAG, ball_path

AFTER = 1.25      # seconds of ball path read after each sound (the detector's windows end 1.3 s after)
START_P = 0.3     # a later sound in the first 4 s takes over the start if its chance is above this ...
START_MARGIN = 0.2  # ... and this much above the first sound's
SPLIT_P = 0.6     # an inner sound this likely to be a serve starts a new rally
SPLIT_GAP = 1.0
START_SPAN = 4.0


def load_model() -> dict | None:
    return _load("serve_chooser.json")


def _players(fr) -> list[float]:
    out = []
    for k in range(4):
        sl = fr[k] if len(fr) > k else None
        v = []
        for team in "AB":
            pl = sorted([x for n, x in (sl or {}).items() if n.startswith(team + ":")], key=lambda x: x[0])
            for j in range(2):
                v += [pl[j][0], pl[j][1]] if j < len(pl) else [-99, -99]
        out.append(v)
    out = np.array(out, float)
    mv = []
    for j in range(0, 8, 2):
        a, b = out[0, j:j + 2], out[3, j:j + 2]
        mv.append(float(np.linalg.norm(a - b)) if a[0] > -99 and b[0] > -99 else -1.0)
    return list(out[3]) + list(out[2]) + mv


def _ball(path: dict, t0: float, e: float, H) -> list[float]:
    seg = [(k, v) for k, v in sorted(path.items()) if 0 <= t0 + k / 60 - e <= AFTER]
    if len(seg) < 15:
        return [-1.0] * 5
    xy = np.array([[v[0], v[1]] for _, v in seg], float)
    P = np.c_[xy, np.ones(len(xy))] @ np.asarray(H, float).T
    cy = P[:, 1] / P[:, 2]
    return [abs(cy[min(45, len(cy) - 1)] - cy[0]), float(np.mean([bool(v[2]) for _, v in seg])), float(cy[0]), float(cy[-1]),
            float(np.linalg.norm(xy[min(30, len(xy) - 1)] - xy[0]))]


def features(pops: list[dict], frames: list[dict], H, wrists: dict | None = None) -> dict[float, list[float]]:
    """{sound time: inputs} for every sound (pops sorted by time)."""
    ts = [q["t"] for q in pops]
    ft = [f["t"] for f in frames]
    out = {}
    for i, q in enumerate(pops):
        e = q["t"] - SOUND_LAG
        lo, hi = bisect.bisect_left(ft, e - 0.4), bisect.bisect_right(ft, e + AFTER + 0.1)
        path, t0 = ball_path(frames[lo:hi], H, ts, e - 0.3, e + AFTER, wrists)
        nxt = ts[i + 1] - q["t"] if i + 1 < len(ts) else 99.0
        prv = q["t"] - ts[i - 1] if i else 99.0
        out[q["t"]] = _players(q.get("pose") or []) + _ball(path, t0, e, H) + [q["db"], nxt, prv]
    return out


def chances(model: dict, feats: dict[float, list[float]]) -> dict[float, float]:
    """{sound time: chance it is a serve}: the average of the model's trees ([feature, threshold, left, right, chance])."""
    out = {}
    for t, x in feats.items():
        s = 0.0
        for tree in model["trees"]:
            n = 0
            while tree[n][0] >= 0:
                n = tree[n][2] if x[tree[n][0]] <= tree[n][1] else tree[n][3]
            s += tree[n][4]
        out[t] = s / len(model["trees"])
    return out


def choose(clips: list[dict], p: dict[float, float], rp) -> tuple[list[dict], int, int]:
    """(clips, starts moved, rallies split)."""
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    out, moved, split = [], 0, 0
    for c in clips:
        g = list(c["pops"])
        if len(g) > 1:
            first = g[0]["t"]
            best = max((q for q in g if q["t"] - first < START_SPAN), key=lambda q: p.get(q["t"], 0.0))
            if best["t"] != first and p.get(best["t"], 0.0) > START_P and p.get(best["t"], 0.0) > p.get(first, 0.0) + START_MARGIN:
                g = [q for q in g if q["t"] >= best["t"]]
                moved += 1
        parts = [[g[0]]]
        for q in g[1:]:
            if p.get(q["t"], 0.0) > SPLIT_P and q["t"] - parts[-1][-1]["t"] > SPLIT_GAP:
                parts.append([q])
                split += 1
            else:
                parts[-1].append(q)
        if len(parts) == 1 and g == list(c["pops"]):
            out.append(c)
        else:
            out += [mk(x) for x in parts]
    out.sort(key=lambda c: c["pops"][0]["t"])
    return out, moved, split
