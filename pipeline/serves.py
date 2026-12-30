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
from .court import to_court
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


# Serve faults into the net. A fault is a rally of one hit, so nothing after it says a point was played; but the ball
# is plain to see: it leaves a server at a baseline and then sits still at the net. Checked on John's 8 marked games:
# 3 of the 7 lone faults the app missed, 1 other sound of 493 left-out sounds with players in serve formation.
NET_FROM = 0.8    # seconds after the sound the ball must already be at the net ...
NET_TO = 1.3      # ... and still be there (the detector's windows end 1.3 s after each sound)
NET_NEAR = 10.0   # court feet from the net line
NET_STILL = 3.0   # median pixels per frame: a ball in the net barely moves
START_FAR = 18.0  # court feet from the net where the ball starts (a server at the baseline)


def formation(slots) -> str | None:
    """'near'/'far' = serving half when the players stand ready to serve: both servers at their baseline, one receiver
    at the baseline and one at the kitchen line (or, serving from the far end, just the kitchen one when the
    near receiver is out of the picture). slots = {"A:left": [x, y, ...], ...} in court feet (y 0 near, 44 far)."""
    P = [v for v in (slots or {}).values() if v and len(v) > 1]
    near = [p for p in P if p[1] < 22]
    far = [p for p in P if p[1] >= 22]
    for srv, rec, base_s, base_r, kit_r, half in ((far, near, 44, 0, 15, "far"), (near, far, 0, 44, 29, "near")):
        if len(srv) < 2 or not rec or not all(abs(p[1] - base_s) < 4 for p in srv):
            continue
        kit = any(abs(p[1] - kit_r) < 5 for p in rec)
        # the near receiver at the baseline is often below the picture: a lone receiver at the kitchen line will do
        if kit and (any(abs(p[1] - base_r) < 4 for p in rec) or (len(rec) == 1 and half == "far")):
            return half
    return None


def in_net(path: dict, t0: float, e: float, H) -> bool:
    """The ball starts far from the net at the sound, then sits still within NET_NEAR ft of it."""
    seg = sorted((t0 + k / 60, v) for k, v in path.items() if v[2])
    start = [v for t, v in seg if abs(t - e) <= 0.1]
    late = [v for t, v in seg if e + NET_FROM < t < e + NET_TO]
    if not start or len(late) < 15:
        return False
    if abs(to_court(H, start[0][0], start[0][1])[1] - 22) < START_FAR:
        return False
    ys = [to_court(H, v[0], v[1])[1] for v in late]
    xy = np.array([[v[0], v[1]] for v in late], float)
    return all(abs(y - 22) < NET_NEAR for y in ys) and float(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1))) < NET_STILL


def net_faults(clips: list[dict], pops: list[dict], frames: list[dict], H, rp, wrists: dict | None = None) -> tuple[list[dict], int]:
    """Add a one-hit rally for each left-out sound where players stand in serve formation and the ball goes into the net."""
    used = {q["t"] for c in clips for q in c["pops"]}
    ts = [q["t"] for q in pops]
    ft = [f["t"] for f in frames]
    new = []
    for q in pops:
        if q["t"] in used:
            continue
        fr = q.get("pose") or []
        if len(fr) < 4 or not fr[3] or not formation(fr[3]):
            continue
        e = q["t"] - SOUND_LAG
        lo, hi = bisect.bisect_left(ft, e - 0.4), bisect.bisect_right(ft, e + NET_TO + 0.1)
        path, t0 = ball_path(frames[lo:hi], H, ts, e - 0.3, e + NET_TO, wrists)
        if in_net(path, t0, e, H) and not (new and q["t"] - new[-1]["pops"][0]["t"] < 1.0):  # one serve, one rally
            new.append({"tStart": round(max(0.0, q["t"] - rp.lead_sec), 2), "tEnd": round(q["t"] + rp.tail_sec, 2), "pops": [q]})
    out = sorted(clips + new, key=lambda c: c["pops"][0]["t"])
    return out, len(new)


# Lone serves (faults, lets) from John's Dec 29 review of serve lookalikes. A sound left out of every rally becomes a
# one-hit rally when all of these hold:
#  - the ball's 3D flight off the paddle is a clean, fast serve from near a baseline, heading cross-court toward the net;
#  - the hitter's team stands to serve (both behind their baseline) and the receivers stand to receive (one at the
#    kitchen line, one back);
#  - no ball came over the net toward the hitter in the 2.5 s before (that would make it a return, not a serve);
#  - no rally started in the 3 s before (no time for a second serve) or starts in the 2.5 s after (a bounce or tap
#    before that rally's serve).
# On John's 8 marked games, on top of net_faults: 2 more missed serves, 1 other sound (a pre-serve bounce).
LONE_FIT = 2.0        # cost per spot of the flight fit
LONE_SPEED = 22.0     # feet per second along the court
LONE_FROM = 12.0      # feet from the net where the flight starts
LONE_SIDE = 1.0       # feet the ball must move across the court toward the other half
LONE_WINDOW = 0.5     # seconds of flight fitted
LONE_BEFORE = 2.5
LONE_AFTER_START = 3.0
LONE_BEFORE_START = 2.5


def ready_to_serve(slots, half: str) -> bool:
    """John's set-up for a serve from `half`: both servers behind their baseline, receivers one at the kitchen line and
    one back (or only the kitchen one seen, when serving from the far end)."""
    P = [v for v in (slots or {}).values() if v and len(v) > 1]
    srv = [p for p in P if (p[1] >= 22) == (half == "far")]
    rec = [p for p in P if (p[1] >= 22) != (half == "far")]
    if len(srv) < 2 or not rec:
        return False
    if not all(p[1] > 42.5 if half == "far" else p[1] < 1.5 for p in srv):
        return False
    base_r, kit_r = (0, 15) if half == "far" else (44, 29)
    return any(abs(p[1] - kit_r) < 5 for p in rec) and (any(abs(p[1] - base_r) < 4 for p in rec) or (len(rec) == 1 and half == "far"))


def serve_flight(path: dict, t0: float, e: float, cam: dict) -> dict | None:
    """The fitted flight off the paddle at e: {"half", "ok"} or None when too little of the ball was seen."""
    from . import flight
    seg = sorted((round((t0 + k / 60 - e) * 60), v) for k, v in path.items() if v[2] and 0.03 <= t0 + k / 60 - e <= LONE_WINDOW)
    if len(seg) < 12:
        return None
    k = np.array([s[0] for s in seg]) - seg[0][0]
    o = flight.fit(k, [[s[1][0], s[1][1]] for s in seg], int(k[-1]) + 1, cam)
    P = o["path"]
    x0, y0, x1, y1 = P[0, 0], P[0, 1], P[-1, 0], P[-1, 1]
    cross = (x1 - x0) * (10 - x0) > 0 and abs(x1 - x0) >= LONE_SIDE
    ok = (o["cost"] < LONE_FIT and abs(o["speed"]) > LONE_SPEED and abs(y0 - 22) > LONE_FROM
          and abs(y1 - 22) < abs(y0 - 22) and cross)
    return {"half": "far" if y0 > 22 else "near", "ok": bool(ok)}


def came_over(frames_path: dict, t0: float, e: float, H) -> bool:
    """A ball crossed the net toward the hitter's half in the LONE_BEFORE s before e."""
    pts = [to_court(H, v[0], v[1])[1] for k, v in sorted(frames_path.items()) if v[2] and e - LONE_BEFORE < t0 + k / 60 < e - 0.1]
    if len(pts) < 10:
        return False
    return abs(pts[0] - 22) > 4 and any((y - 22) * (pts[-1] - 22) < 0 for y in pts)


def lone_serves(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict | None, rp, wrists: dict | None = None) -> tuple[list[dict], int]:
    if not cam:
        return clips, 0
    used = {q["t"] for c in clips for q in c["pops"]}
    starts = [c["pops"][0]["t"] for c in clips]
    ts = [q["t"] for q in pops]
    ft = [f["t"] for f in frames]
    new = []
    for q in pops:
        if q["t"] in used:
            continue
        fr = q.get("pose") or []
        if len(fr) < 4 or not fr[3]:
            continue
        if any(0 < q["t"] - s < LONE_AFTER_START for s in starts) or any(0 < s - q["t"] < LONE_BEFORE_START for s in starts):
            continue
        e = q["t"] - SOUND_LAG
        lo, hi = bisect.bisect_left(ft, e - 0.4), bisect.bisect_right(ft, e + LONE_WINDOW + 0.1)
        path, t0 = ball_path(frames[lo:hi], H, ts, e - 0.3, e + LONE_WINDOW + 0.05, wrists)
        f = serve_flight(path, t0, e, cam)
        if not f or not f["ok"] or not ready_to_serve(fr[3], f["half"]):
            continue
        lo2 = bisect.bisect_left(ft, e - LONE_BEFORE - 0.1)
        before, b0 = ball_path(frames[lo2:lo], H, ts, e - LONE_BEFORE, e - 0.1, wrists)
        if came_over(before, b0, e, H):
            continue
        if new and q["t"] - new[-1]["pops"][0]["t"] < LONE_AFTER_START:
            continue
        new.append({"tStart": round(max(0.0, q["t"] - rp.lead_sec), 2), "tEnd": round(q["t"] + rp.tail_sec, 2), "pops": [q]})
    return sorted(clips + new, key=lambda c: c["pops"][0]["t"]), len(new)
