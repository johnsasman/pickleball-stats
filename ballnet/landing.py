"""Where did a rally's last shot end? From the ball net's candidates after the last paddle hit.

The candidates are linked into tracks (constant-velocity linker), tracks that move like a ball (short pieces fit
quadratics) are kept, and a bounce is a frame where the ball, falling or level in the picture, turns sharply upward.
The first bounce on the opponent's half decides it: inside their court = 'in' (a winner), outside = 'out' (an error).
No bounce seen there = 'none' (usually the net; sometimes a ball the net lost, mostly on the far side).
Prototype measured on IMG_4789 (Dec 2026): with 'none' read as an error, the decoder's winning team went from 15/19
to 18/19 on John's list; only 6 of the 19 endings had a bounce actually seen. Tuned on that same video."""
from __future__ import annotations

import numpy as np


def link(frames, gate=30, max_miss=3):
    tracks, active = [], []
    for fi, fr in enumerate(frames):
        cs = list(fr["c"])
        used, pairs = set(), []
        for ti in active:
            tr = tracks[ti]
            p = np.array(tr["pts"][-1][1:3])
            v = np.array(tr["v"]) if tr.get("v") is not None else np.zeros(2)
            miss = fi - tr["pts"][-1][3]
            pred = p + v * miss
            g = gate + np.linalg.norm(v) * 0.6 * miss
            for ci, c in enumerate(cs):
                d = np.linalg.norm(pred - np.array(c[:2]))
                a0 = tr["pts"][-1][4]
                if d < g and max(a0, c[2]) / max(1, min(a0, c[2])) < 3:
                    pairs.append((d, ti, ci))
        pairs.sort()
        took = set()
        for d, ti, ci in pairs:
            if ti in took or ci in used:
                continue
            tr, c = tracks[ti], cs[ci]
            last = tr["pts"][-1]
            nv = (np.array(c[:2]) - np.array(last[1:3])) / (fi - last[3])
            tr["v"] = nv if tr.get("v") is None else 0.5 * np.array(tr["v"]) + 0.5 * nv
            tr["pts"].append([fr["t"], c[0], c[1], fi, c[2]])
            took.add(ti)
            used.add(ci)
        for ci, c in enumerate(cs):
            if ci not in used:
                tracks.append({"pts": [[fr["t"], c[0], c[1], fi, c[2]]], "v": None})
                active.append(len(tracks) - 1)
        active = [ti for ti in active if fi - tracks[ti]["pts"][-1][3] <= max_miss]
    return tracks


def ballistic_score(tr, win=10):
    P = np.array([[p[3], p[1], p[2]] for p in tr["pts"]], float)
    if len(P) < win:
        return 0.0
    good = tot = 0
    for i in range(0, len(P) - win + 1, 2):
        w = P[i:i + win]
        f = w[:, 0] - w[0, 0]
        if f[-1] > win + 4:
            continue
        cx, cy = np.polyfit(f, w[:, 1], 2), np.polyfit(f, w[:, 2], 2)
        r = np.sqrt(np.mean((np.polyval(cx, f) - w[:, 1]) ** 2 + (np.polyval(cy, f) - w[:, 2]) ** 2))
        sp = np.hypot(np.polyval(np.polyder(cx), f[win // 2]), np.polyval(np.polyder(cy), f[win // 2]))
        tot += 1
        good += r < 1.6 and sp > 1.8
    return good / tot if tot else 0.0


def kinks(tr, w=4, thr=1.2):
    P = np.array([[p[0], p[1], p[2], p[3]] for p in tr["pts"]])
    out = []
    for i in range(w, len(P) - w):
        a, b = P[i - w:i + 1], P[i:i + w + 1]
        if a[-1, 3] - a[0, 3] > w + 2 or b[-1, 3] - b[0, 3] > w + 2:
            continue
        va = np.polyfit(a[:, 3], a[:, 1:3], 1)[0]
        vb = np.polyfit(b[:, 3], b[:, 1:3], 1)[0]
        dvy = vb[1] - va[1]
        if dvy < -thr and va[1] > -0.5:
            out.append((i, P[i, 0], P[i, 1], P[i, 2], float(dvy)))
    res = []
    for k in out:
        if res and k[0] - res[-1][0] <= w:
            if k[4] < res[-1][4]:
                res[-1] = k
        else:
            res.append(k)
    return res


def bounces(frames, min_ballistic=0.6):
    out = []
    for tr in link(frames):
        if ballistic_score(tr) >= min_ballistic:
            out += [(k[1], k[2], k[3]) for k in kinks(tr)]
    return sorted(out)


def landing(frames, t_hit, hitter_near, to_court, span=2.5, margin=0.5):
    """frames: ball-net candidates; to_court(x, y) -> court feet (x 0-20, y 0-44 from the near baseline).
    Returns (result, {t, x, y} or None), result in 'in' | 'out' | 'none' | 'nodata'."""
    sub = [f for f in frames if t_hit + 0.1 <= f["t"] <= t_hit + span]
    if len(sub) < 10:
        return "nodata", None
    for t, x, y in bounces(sub):
        cx, cy = to_court(x, y)
        if (cy >= 22) != hitter_near:  # a bounce on the hitter's own side is not where this shot landed
            continue
        inside = -margin <= cx <= 20 + margin and (22 <= cy <= 44 + margin if hitter_near else -margin <= cy <= 22)
        return ("in" if inside else "out"), {"t": round(float(t), 2), "x": round(cx, 1), "y": round(cy, 1)}
    return "none", None
