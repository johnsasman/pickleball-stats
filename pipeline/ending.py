"""How a point ended: a winner, or an error by the team that lost it (Dec 30 2026).

The team that won comes from the score. Whether it won with a winner used to come only from which team the last recorded
hit went to, which fails when the loser got a paddle on a great shot (a forced winner) and when nobody heard the
loser's last touch. Here the ball after the last hit is read: how far it got, where and when it bounced. The check
(models/ending_check.json, tools/train_ending.py) is learned from John's marked points; decide() changes how the point
ended, never who won it.

The same reading also says how likely the team that hit last won the point (models/last_won_check.json). The scoring
weighs that against who serves next (infer.landing_lp).
"""
from __future__ import annotations

import numpy as np

from .court import to_court
from .flight import bounces
from .hits import chances
from .serve import _load
from .track import SOUND_LAG, ball_path

BEFORE, AFTER = 1.0, 3.0   # seconds of the ball read around the last hit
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


def read(clips: list[dict], sounds: list[float], frames, H, reach: dict | None = None) -> int:
    """Saves clip["obs"]["after"] = {"A"|"B": the ball after the last hit, if that team hit it}.
    Also clip["obs"]["won"] = {"A"|"B": the chance that team won the point if it hit last}.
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
        after = {"A": [1.0, *ball_after(path, t0, H, last, True)],  # team A is on the camera side (swapped later)
                 "B": [0.0, *ball_after(path, t0, H, last, False)]}
        c["obs"] = {**(c.get("obs") or {}), "after": after}
        if model:
            times = [q["t"] for q in c["pops"]]
            p = np.clip(chances(model, np.array([inputs(after[t], times) for t in "AB"]))[:, 0], 0.03, 0.97)
            c["obs"]["won"] = {t: round(float(v), 3) for t, v in zip("AB", p)}
        n += 1
    return n


def inputs(after: list[float], times: list[float], *more: float) -> list[float]:
    """A check's inputs: the side of the last hit and the ball after it, and the rally's last gap and number of hits.
    The winner-or-error check also gets whether the last recorded hit is by the team that won."""
    return [*after, times[-1] - times[-2] if len(times) > 1 else 9.0, len(times), *map(float, more)]


def load_model() -> dict | None:
    return _load("ending_check.json")


def decide(rally: dict, after: list[float] | None, by_winner: bool, model: dict | None) -> bool:
    """Correct how the rally ended (in place), when the ball says otherwise; True when changed. Never who won it, so the
    last good shot stays. by_winner: the last recorded hit is by the team that won.
    To an error: the loser's last touch was not recorded, so the player who missed is left open for the review.
    To a winner: the loser got a paddle on a great shot; the touch is kept aside on the ending, as in the review screen."""
    e, shots, n = rally["ending"], rally["shots"], rally["lastGoodShot"]
    if not model or not after or len(shots) < 2 or (e["type"], n) not in (("winner", len(shots)), ("error", len(shots) - 1)):
        return False
    winner = chances(model, np.array([inputs(after, [s["t"] for s in shots], by_winner)]))[0, 0] > 0.5
    if winner == (e["type"] == "winner"):
        return False
    if winner:
        rally["ending"] = {"type": "winner", "player": shots[n - 1]["hitter"], "missLocation": None, "forced": True, "touch": shots.pop()}
    else:
        rally["ending"] = {"type": "error", "player": None, "missLocation": None}
        rally["review"]["flagged"] = True
    return True
