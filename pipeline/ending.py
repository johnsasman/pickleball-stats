"""How a point ended: a winner, or an error by the team that lost it (Dec 30 2026).

The team that won comes from the score. Whether it won with a winner used to come only from which team the last recorded
hit went to, which fails when the loser got a paddle on a great shot (a forced winner) and when nobody heard the
loser's last touch. Here the ball after the last hit is read: how far it got, where and when it bounced. The check
(models/ending_check.json, tools/train_ending.py) is learned from John's marked points; decide() changes how the point
ended, never who won it.

The same reading also says how likely the team that hit last won the point (models/last_won_check.json). The scoring
weighs that against who serves next (infer.landing_lp).

Both chances are close calls in many rallies, and half a pixel more or less in where the ball was seen used to flip them
from one run to the next. So the ball is followed several times with its spots moved a little, and the chances averaged.
"""
from __future__ import annotations

import numpy as np

from . import miss
from .court import to_court
from .flight import SEEN, bounces
from .hits import chances
from .serve import _load
from .track import SOUND_LAG, ball_path

BEFORE, AFTER = 1.0, 3.0   # seconds of the ball read around the last hit
DROP_FT = 5.0              # a low point of the ball this far past the net, toward the camera, is a ball that went over
SHIFTS, SHIFT_PX = 8, 0.5  # the ball is followed this many more times, each spot moved about this much (pixels)
LANDED_IN = 0.85           # ... and inside the lines the team that hit it won (11 of 12 marked points; 30 of 112 in all)
SPANS = ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2.2), (2.2, 3))


def ball_after(path: dict, t0: float, H, last: float, near: bool) -> list[float]:
    """What the followed ball did in the seconds after the last hit (sound time), for a hit from the near or the far side:
    bounces on the other side and on the hitter's own, and how far past the net it was over a few stretches."""
    a, way = last - SOUND_LAG, 1 if near else -1
    B = [(t - a, x, (y - 22) * way) for t, x, y in bounces(path, t0, H) if a + 0.12 < t < a + AFTER]
    over, own = [b for b in B if b[2] > 0], [b for b in B if b[2] <= 0]
    row = [len(over), len(own), over[0][0] if over else 9, over[0][2] if over else -9, abs(over[0][1] - 10) if over else -9,
           over[1][0] if len(over) > 1 else 9, own[0][0] if own else 9]
    far = [(t0 + k / 60 - a, float(np.clip((to_court(H, path[k][0], path[k][1])[1] - 22) * way, -30, 40))) for k in sorted(path)]
    for lo, hi in SPANS:
        z = [y for t, y in far if lo <= t < hi]
        row += [float(np.median(z)), max(z), min(z)] if z else [-50.0] * 3
    return [round(float(v), 2) for v in row]


def landed_in(path: dict, t0: float, H, last: float) -> bool:
    """Whether a last hit (sound time) from the far side came down inside the near court. A ball in the air looks farther
    away than it is, so a low point that looks well on the near side is surely over the net, even after
    clipping it. The ball has to be really seen on most of the way there."""
    ks = [k for k in sorted(path) if t0 + k / 60 > last - SOUND_LAG + 0.1]
    y = np.array([path[k][1] for k in ks])
    for i in range(6, len(ks) - 5):
        if t0 + ks[i] / 60 > last - SOUND_LAG + 0.2 and y[i] >= y[i - 5:i + 6].max() and y[i] - min(y[max(0, i - 12)], y[min(len(y) - 1, i + 12)]) > 6:
            x, d = to_court(H, path[ks[i]][0], path[ks[i]][1])
            if d < 22 - DROP_FT:  # the first one counts
                return bool(d > 0 and -1 < x < 21 and np.mean([path[k][2] for k in ks[:i + 1]]) >= SEEN)
    return False


def read(clips: list[dict], sounds: list[float], frames, H, reach: dict | None = None) -> int:
    """Saves clip["obs"]["after"] = {"A"|"B": [the ball after the last hit, if that team hit it: once per reading]}.
    Also clip["obs"]["won"] = {"A"|"B": the chance that team won the point if it hit last}, and clip["obs"]["miss"] =
    {"A"|"B": what miss.py needs to say where the ball went, if that team missed}.
    frames(a, b) gives the ball detector's frames of a stretch. Returns how many rallies could be read."""
    n, model = 0, _load("last_won_check.json")
    for i, c in enumerate(clips):
        if not c.get("pops"):
            continue
        last = c["pops"][-1]["t"]
        stop = min([last + AFTER] + [d["pops"][0]["t"] - 0.4 for d in clips[i + 1:i + 2] if d.get("pops")])
        fr = frames(last - BEFORE - 0.1, stop + 0.1)
        path, t0 = ball_path(fr, H, sounds, last - BEFORE, stop, reach) if len(fr) >= 20 else ({}, 0)
        if len(path) < 40:
            continue
        reads = [(path, t0)]
        rng = np.random.default_rng(0)  # the same shifts every time
        for _ in range(SHIFTS):
            p2, t2 = ball_path(shifted(fr, rng), H, sounds, last - BEFORE, stop, reach)
            if len(p2) >= 40:
                reads.append((p2, t2))
        after = {"A": [[1.0, *ball_after(p, t, H, last, True)] for p, t in reads],  # team A is on the camera side (swapped later)
                 "B": [[0.0, *ball_after(p, t, H, last, False)] for p, t in reads]}
        c["obs"] = {**(c.get("obs") or {}), "after": after,
                    "miss": {t: miss.read(path, t0, H, last, t == "A") for t in "AB"}}  # if that team missed: where it went
        if model:
            times = [q["t"] for q in c["pops"]]
            p = {t: np.clip(chances(model, np.array([inputs(row, times) for row in after[t]]))[:, 0], 0.03, 0.97) for t in "AB"}
            p["B"] = np.where([landed_in(q, t, H, last) for q, t in reads], np.maximum(p["B"], LANDED_IN), p["B"])
            c["obs"]["won"] = {t: round(float(v.mean()), 3) for t, v in p.items()}
        n += 1
    return n


def shifted(frames: list[dict], rng) -> list[dict]:
    """The detector's frames with every spot moved a little."""
    return [{**f, "c": [[c[0] + dx, c[1] + dy, *c[2:]] for c, (dx, dy) in zip(f["c"], rng.normal(0, SHIFT_PX, (len(f["c"]), 2)))]}
            for f in frames]


def inputs(after: list[float], times: list[float], *more: float) -> list[float]:
    """A check's inputs: the side of the last hit and the ball after it, and the rally's last gap and number of hits.
    The winner-or-error check also gets whether the last recorded hit is by the team that won."""
    return [*after, times[-1] - times[-2] if len(times) > 1 else 9.0, len(times), *map(float, more)]


def load_model() -> dict | None:
    return _load("ending_check.json")


def load_reach_model() -> dict | None:
    """The same check with reach.NAMES added to its inputs: how hard the last ball was to reach."""
    return _load("ending_reach_check.json")


def decide(rally: dict, after: list | None, by_winner: bool, model: dict | None, reach: dict | None = None,
           reach_model: dict | None = None) -> bool:
    """Correct how the rally ended (in place), when the ball says otherwise; True when changed. Never who won it, so the
    last good shot stays. by_winner: the last recorded hit is by the team that won.
    reach: what reach.read saved for the team that hit last; with it (and its model) the reach check decides.
    To an error: the loser's last touch was not recorded, so the player who missed is left open for the review.
    To a winner: the loser got a paddle on a great shot; the touch is kept aside on the ending, as in the review screen."""
    e, shots, n = rally["ending"], rally["shots"], rally["lastGoodShot"]
    if not model or not after or len(shots) < 2 or (e["type"], n) not in (("winner", len(shots)), ("error", len(shots) - 1)):
        return False
    rows = after if isinstance(after[0], list) else [after]  # one reading: saved before the shifts
    rows = [inputs(r, [s["t"] for s in shots], by_winner) for r in rows]
    hard = (reach or {}).get("won" if by_winner else "lost")
    if hard and reach_model:
        model, rows = reach_model, [[*r, *hard] for r in rows]
    winner = chances(model, np.array(rows))[:, 0].mean() > 0.5
    if winner == (e["type"] == "winner"):
        return False
    if winner:
        rally["ending"] = {"type": "winner", "player": shots[n - 1]["hitter"], "missLocation": None, "forced": True, "touch": shots.pop()}
    else:
        rally["ending"] = {"type": "error", "player": None, "missLocation": None}
        rally["review"]["flagged"] = True
    return True


def place_miss(rally: dict, reads: dict | None, W: str, last_team: str, model: dict | None) -> None:
    """Fill in where the miss went (in place): on an error or a serve fault, and aside on a winner the loser touched, where
    the review screen looks if John changes it to an error. W: the team that won."""
    e, loser = rally["ending"], "B" if W == "A" else "A"
    if e["type"] not in ("error", "serve_fault") and not e.get("forced"):
        return
    n = len(rally["shots"]) + bool(e.get("touch"))
    k = miss.place((reads or {}).get(loser), e["type"] == "serve_fault", last_team == loser, n, model)
    if k:
        e["touchMiss" if e.get("forced") else "missLocation"] = k
