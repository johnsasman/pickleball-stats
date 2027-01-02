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
LONE_FIT = 2.5        # cost per spot of the flight fit (1 of 236 real serves fits worse)
LONE_SPEED = 22.0     # feet per second along the court
LONE_FROM = 12.0      # feet from the net where the flight starts
LONE_SIDE = 1.0       # feet the ball must move across the court toward the other half
LONE_WINDOW = 0.5     # seconds of flight fitted
LONE_BEFORE = 2.5
LONE_AFTER_START = 3.0
LONE_BEFORE_START = 5.0  # a serve fault is followed by the next serve 6.5-13 s later (John: no serve right after a serve)
LONE_FAR_BACK = 41.5  # court feet: far servers behind their baseline (44), allowing for pose jitter
LONE_FILL = 2.5       # seconds: a player not seen at the sound is taken from the nearest sound that sees them
LONE_OUT = 6.0       # court feet outside the lines beyond which a ball spot is not ours
LONE_JUMP = 0.3       # seconds: a crossing counts only between ball spots this close (else it is the tracker jumping)
INSIDE_PRE = 2.0      # seconds: sounds this soon before a serve found inside a rally were pre-serve taps or bounces


def ready_to_serve(slots, half: str) -> bool:
    """John's set-up for a serve from `half`: both servers behind their baseline, receivers one at the kitchen line and
    one back (or only the kitchen one seen, when serving from the far end)."""
    P = [v for v in (slots or {}).values() if v and len(v) > 1]
    srv = [p for p in P if (p[1] >= 22) == (half == "far")]
    rec = [p for p in P if (p[1] >= 22) != (half == "far")]
    if len(srv) < 2 or not rec:
        return False
    if not all(p[1] > LONE_FAR_BACK if half == "far" else p[1] < 1.5 for p in srv):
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
    """A ball crossed the net toward the hitter's half in the LONE_BEFORE s before e (seen on both sides, no jump)."""
    xy = [(t0 + k / 60, to_court(H, v[0], v[1])) for k, v in sorted(frames_path.items()) if v[2] and e - LONE_BEFORE < t0 + k / 60 < e - 0.1]
    # John: ignore balls well outside our court (the next court, or a spot far behind a baseline)
    pts = [(t, c[1]) for t, c in xy if -LONE_OUT < c[0] < 20 + LONE_OUT and -LONE_OUT < c[1] < 44 + LONE_OUT]
    if len(pts) < 10 or abs(pts[0][1] - 22) <= 4:
        return False
    last = pts[-1][1] - 22
    return any(b[0] - a[0] <= LONE_JUMP and (a[1] - 22) * last < 0 and (b[1] - 22) * last > 0 for a, b in zip(pts, pts[1:]))


def filled_slots(pops: list[dict], i: int) -> dict:
    """Players at sound i, with anyone not seen there taken from the nearest sound within LONE_FILL s that sees them."""
    fr = pops[i].get("pose") or []
    S = dict(fr[3]) if len(fr) > 3 and fr[3] else {}
    t = pops[i]["t"]
    near = [j for j in range(max(0, i - 40), min(len(pops), i + 41)) if j != i and abs(pops[j]["t"] - t) <= LONE_FILL]
    for j in sorted(near, key=lambda j: abs(pops[j]["t"] - t)):
        f2 = pops[j].get("pose") or []
        for k, v in ((f2[3] or {}).items() if len(f2) > 3 else ()):
            if v and len(v) > 1 and not (S.get(k) and len(S[k]) > 1):
                S[k] = v
    return S


def looks_like_serve(pops: list[dict], i: int, frames: list[dict], ft: list[float], ts: list[float], H, cam: dict, wrists, before: bool = True) -> bool:
    """John's serve: a clean serve flight from a server's baseline, players set to serve, no ball just in play
    (that last part only when `before`)."""
    q = pops[i]
    S = filled_slots(pops, i)
    if len(S) < 3:
        return False
    e = q["t"] - SOUND_LAG
    lo, hi = bisect.bisect_left(ft, e - 0.4), bisect.bisect_right(ft, e + LONE_WINDOW + 0.1)
    path, t0 = ball_path(frames[lo:hi], H, ts, e - 0.3, e + LONE_WINDOW + 0.05, wrists)
    f = serve_flight(path, t0, e, cam)
    if not f or not f["ok"] or not ready_to_serve(S, f["half"]):
        return False
    if not before:
        return True
    lo2 = bisect.bisect_left(ft, e - LONE_BEFORE - 0.1)
    before, b0 = ball_path(frames[lo2:lo], H, ts, e - LONE_BEFORE, e - 0.1, wrists)
    return not came_over(before, b0, e, H)


def lone_serves(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict | None, rp, wrists: dict | None = None) -> tuple[list[dict], int]:
    if not cam:
        return clips, 0
    used = {q["t"] for c in clips for q in c["pops"]}
    starts = [c["pops"][0]["t"] for c in clips]
    ts = [q["t"] for q in pops]
    ft = [f["t"] for f in frames]
    new = []
    for i, q in enumerate(pops):
        if q["t"] in used:
            continue
        if any(0 < q["t"] - s < LONE_AFTER_START for s in starts) or any(0 < s - q["t"] < LONE_BEFORE_START for s in starts):
            continue
        if new and q["t"] - new[-1]["pops"][0]["t"] < LONE_AFTER_START:
            continue
        if not looks_like_serve(pops, i, frames, ft, ts, H, cam, wrists):
            continue
        new.append({"tStart": round(max(0.0, q["t"] - rp.lead_sec), 2), "tEnd": round(q["t"] + rp.tail_sec, 2), "pops": [q]})
    return sorted(clips + new, key=lambda c: c["pops"][0]["t"]), len(new)


def serves_inside(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict | None, rp, wrists: dict | None = None) -> tuple[list[dict], int, int]:
    """A sound inside a rally that passes the full serve check starts a new rally there. Sounds less than INSIDE_PRE s
    before it were pre-serve taps or bounces and are dropped; anything earlier is the previous rally. (clips, moved, split)"""
    if not cam:
        return clips, 0, 0
    idx = {q["t"]: i for i, q in enumerate(pops)}
    ts = [q["t"] for q in pops]
    ft = [f["t"] for f in frames]
    mk = lambda g, c: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    out, moved, split = [], 0, 0
    used = {q["t"] for c in clips for q in c["pops"]}
    for c in clips:
        g = list(c["pops"])
        # the rally's own later sounds, and sounds it skipped between its first and last
        cand = sorted([q for q in g[1:]] + [q for q in pops if q["t"] not in used and g[0]["t"] < q["t"] < g[-1]["t"]], key=lambda q: q["t"])
        hit = None
        for q in cand:
            prev = max((x["t"] for x in g if x["t"] < q["t"]), default=None)
            if prev is None or q["t"] - prev <= 0.4 or not looks_like_serve(pops, idx[q["t"]], frames, ft, ts, H, cam, wrists):
                continue
            # John: never a serve right after a serve, so a serve just before it means this one is not
            if not any(0 < q["t"] - x["t"] < INSIDE_PRE and x["t"] in idx and looks_like_serve(pops, idx[x["t"]], frames, ft, ts, H, cam, wrists, before=False) for x in g):
                hit = q
                break
        if hit is None:
            out.append(c)
            continue
        head = [x for x in g if hit["t"] - x["t"] >= INSIDE_PRE]
        tail = dict(mk([hit] + [x for x in g if x["t"] > hit["t"]], c), tEnd=max(c.get("tEnd", 0.0), mk(g, c)["tEnd"]))
        if head:
            out.append(mk(head, c))
            split += 1
        else:
            moved += 1
        out.append(tail)
    out.sort(key=lambda c: c["pops"][0]["t"])
    return out, moved, split


# Last tidy-up of the rallies (Dec 29, from the first real run with the serve check, IMG_4791): two rallies sharing
# sounds came out as a replay plus the real point, and a serve whose return came 1.5 s later became a serve fault plus
# a rally. Each extra rally hands the serve over and shifts every score after it. John: nobody serves twice that fast.
REJOIN_SERVE = 1.6  # seconds: a one-sound rally followed this soon by another rally is that rally's serve
LONE_GAP_NEXT = 5.0  # seconds: a serve fault is followed by the next serve 6.5-13 s later, so a lone sound this close
                     # before a rally is a tap or bounce before that serve
LONE_STRAGGLER = 2.0  # seconds: a lone sound this soon after a rally's last sound belongs to that rally (points end
                      # 5.4 s or more before the next serve)


def tidy(clips: list[dict], rp) -> tuple[list[dict], int]:
    """(clips, rallies removed). Of two rallies that share sounds, the later start is kept (the earlier one began on a
    sound before the serve); a one-sound rally within 1 s of another one-sound rally is the same serve; a one-sound
    rally followed within REJOIN_SERVE s by a rally is that rally's serve."""
    out = []
    for c in sorted(clips, key=lambda c: c["pops"][0]["t"]):
        if not c["pops"]:
            continue
        if out:
            p = out[-1]
            if {q["t"] for q in p["pops"]} & {q["t"] for q in c["pops"]}:
                out[-1] = c
                continue
            if len(p["pops"]) == 1 and len(c["pops"]) == 1 and c["pops"][0]["t"] - p["pops"][0]["t"] < 1.0:
                continue
            if len(p["pops"]) == 1 and c["pops"][0]["t"] - p["pops"][0]["t"] < REJOIN_SERVE:
                g = p["pops"] + list(c["pops"])
                out[-1] = {**c, "tStart": p["tStart"], "pops": g, "tEnd": max(c.get("tEnd", 0.0), round(g[-1]["t"] + rp.tail_sec, 2))}
                continue
        out.append(c)
    tidy2 = []
    for k, c in enumerate(out):
        if len(c["pops"]) == 1:
            nxt = out[k + 1]["pops"][0]["t"] if k + 1 < len(out) else float("inf")
            if nxt - c["pops"][0]["t"] < LONE_GAP_NEXT:
                continue
            if tidy2 and c["pops"][0]["t"] - tidy2[-1]["pops"][-1]["t"] < LONE_STRAGGLER:
                g = tidy2[-1]["pops"] + c["pops"]
                tidy2[-1] = {**tidy2[-1], "pops": g, "tEnd": max(tidy2[-1].get("tEnd", 0.0), round(g[-1]["t"] + rp.tail_sec, 2))}
                continue
        tidy2.append(c)
    return tidy2, len(clips) - len(tidy2)


# Rallies the scoring says the audio missed (Dec 30, John's review of 5: none was where it was shown, which is the
# start of the next clip; one was a real serve fault 10 s earlier, IMG_4804 2:28). Put each at the sound between the
# rallies that most looks like a serve, when one does.
RETURN_AFTER = 0.5    # seconds: a ball can't be back this soon after the serve (the quickest of 240 returns: 0.84)
PLACE_MIN_P = 0.1     # serve chance needed
PLACE_AFTER = 2.0     # seconds after the previous rally's last hit


def echo_returns(clips: list[dict], rp) -> tuple[list[dict], int]:
    """Takes out a second "hit" so soon after the serve that it can't be the return (the serve heard twice, a bounce, the
    ball in the net). A serve left on its own is a fault, or a return nobody heard. Returns (clips, how many)."""
    out, n = [], 0
    for c in clips:
        g = list(c["pops"])
        while len(g) > 1 and g[1]["t"] - g[0]["t"] < RETURN_AFTER:
            del g[1]
        if len(g) < len(c["pops"]):
            n += len(c["pops"]) - len(g)
            c = {**c, "pops": g, "tEnd": round(g[-1]["t"] + rp.tail_sec, 2)}
        out.append(c)
    return out, n


def place_missed(match: dict, pops: list[dict], serve_p: dict) -> int:
    """Move made-up rallies (those with a "note") to the likeliest serve sound in their gap. Returns how many moved.
    Where no sound reaches PLACE_MIN_P the likeliest one is still a better guess than the next rally's start, where no
    made-up rally has ever been (IMG_4804 2:28, a wide serve, has 0.06), but it isn't "placed": wrong_sides may still
    find that nobody played the point."""
    if not serve_p:
        return 0
    used = {round(sh["t"], 3) for g in match.get("games", []) for r in g["rallies"] if not r.get("note") for sh in r.get("shots", [])}
    n = 0
    for g in match.get("games", []):
        prev_t = last = None
        for r in g["rallies"]:
            if not r.get("note"):
                if r.get("shots"):
                    prev_t, last = r["shots"][-1]["t"], None
                continue
            lo = (prev_t + PLACE_AFTER) if prev_t is not None else 0.0
            hi = r["tStart"] + 1.0
            cand = [q for q in pops if lo < q["t"] < hi and round(q["t"], 3) not in used and serve_p.get(q["t"], 0.0) > 0]
            sure = [q for q in cand if serve_p[q["t"]] >= PLACE_MIN_P]
            # a guess stays clear of the next serve and after any rally already put in this gap
            cand = sure or [q for q in cand if q["t"] < hi - 1.0 and (last is None or q["t"] > last + PLACE_AFTER)]
            if not cand:
                continue
            q = max(cand, key=lambda q: serve_p[q["t"]])
            r["shots"][0]["t"] = last = q["t"]
            if sure:
                r["placed"] = True
            r["tStart"], r["tEnd"] = round(max(0.0, q["t"] - 1.5), 2), round(q["t"] + 1.5, 2)
            used.add(round(q["t"], 3))
            n += 1
    return n


def wrong_sides(match: dict) -> list[float]:
    """A made-up point for the servers that place_missed found no serve for: nobody played it. The serving pair took the
    sides (and may have called the score) of a point they didn't win (John, Dec 31: IMG_4792 4:24). Takes the point out
    and marks the next rally "wrongSides": that team, so the players keep their real places from there on. A final score
    entered in the setup wins over this. Returns the video times of the serves marked."""
    if (match.get("answerKey") or {}).get("scores"):
        return []
    out = []
    for g in match.get("games", []):
        keep, team = [], None
        for r, d in zip(g["rallies"], g["rallies"][1:] + [None]):
            if team:
                r["wrongSides"], team = team, None
                r["review"]["flagged"] = True
                out.append(round(r["shots"][0]["t"] - 0.06, 2))
            elif r.get("note") and not r.get("placed") and r["lastGoodShot"] == 1 and keep and d and not d.get("note") and d.get("shots"):
                team = next(t for t in "AB" if r["shots"][0]["hitter"] in match["teams"][t])
                continue
            keep.append(r)
        g["rallies"] = keep
    return out


ALL_BACK = 15.0  # feet from the net: John (Dec 30): with all four players back and nobody near the kitchen, a lone hit
                 # is a ball sent back between points, not a serve (real serves: a receiver within 14 ft of the net)


def drop_all_back(clips: list[dict], pops: list[dict]) -> tuple[list[dict], int]:
    """Drop one-sound rallies where all four players are seen and none is within ALL_BACK ft of the net."""
    idx = {q["t"]: i for i, q in enumerate(pops)}
    out = []
    for c in clips:
        if len(c["pops"]) == 1 and c["pops"][0]["t"] in idx:
            S = filled_slots(pops, idx[c["pops"][0]["t"]])
            ys = [v[1] for v in S.values() if v and len(v) > 1]
            if len(ys) == 4 and min(abs(y - 22) for y in ys) >= ALL_BACK:
                continue
        out.append(c)
    return out, len(clips) - len(out)
