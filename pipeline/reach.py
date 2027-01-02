"""How hard the last ball of a rally was to reach (Jan 1 2027), for winner or error (ending.py).

John's rule: a winner if the loser had to run, reach or lunge, or faced a fast, aggressive ball; an error if the ball was
slow and they barely had to move. So for the winners' last shot this reads, from its 3D flight (flight.fit) and the
players 10 times a second: how far back it was hit from, how high, how steeply and how fast, whether the loser had popped
the ball up before it, how far the loser was from where it arrived for the time there was, how far back the losers stood,
and how stretched the loser's body was at the touch. ending.py doesn't know yet who won, so every reading is made for both.

On the 217 points in 8 games that John marked and that were not serve faults, winner/error went from about 152 to about
165 right with each game held out.
"""
from __future__ import annotations

import math

import numpy as np

from .flight import fit
from .track import SOUND_LAG, ball_path

NAMES = ("gap", "behind", "height", "rise", "mph", "popup", "need", "needBack", "stretch", "losersBack", "arm", "wide")
MISSING = -20.0
BEFORE, AFTER = 0.2, 2.2   # seconds of the ball read before the hit two before the last, and after the last one
STEP = 0.1                 # seconds between the players' readings
LOOK = 1.7                 # seconds after the winners' shot in which the loser may get near the ball
BAD = 8.0                  # a flight that fits worse than this is not used
STANDING, AROUND = 80, 1.5  # a standing player's height in the picture: this percentile of the boxes this close in depth (feet)
NET, KITCHEN, FT_S = 22.0, 7.0, 0.6818


class Players:
    """The players of the whole video, 10 times a second (timeline.pose_scan), slots "A:..." on the camera side."""

    def __init__(self, steps: list[dict]):
        self.steps = steps
        self.heights = {s: np.array([(v[1], v[2]) for z in steps for k, v in (z or {}).items() if k[0] == s] or [(0, 0)], float) for s in "AB"}

    def at(self, t: float) -> dict:
        return self.steps[min(max(int(t / STEP + 1e-6), 0), len(self.steps) - 1)] or {} if self.steps else {}

    def spot(self, t: float, slot: str | None):
        """Court x, y around a time."""
        z = [v[:2] for d in (-STEP, 0, STEP) if slot and (v := self.at(t + d).get(slot))]
        return np.median(np.array(z, float), 0) if z else None

    def standing(self, side: str, y: float) -> float | None:
        h = self.heights[side]
        h = h[abs(h[:, 0] - y) < AROUND, 1]
        return float(np.percentile(h, STANDING)) if len(h) > 20 else None


def _hand(v: list, x: float, y: float) -> float:
    """The ball's distance to the nearer wrist, in player heights."""
    return min(math.hypot(v[8] - x, v[9] - y), math.hypot(v[10] - x, v[11] - y)) / max(v[2], 1)


def _ball(seen: list[tuple], t: float):
    return min(seen, key=lambda z: abs(z[0] - t), default=None)


def _nearest(players: Players, seen, t: float, side: str) -> tuple | None:
    """(distance, slot) of that side's player whose hand is closest to the ball."""
    b = _ball(seen, t - SOUND_LAG)
    return min(((_hand(v, *b[1:]), s) for s, v in players.at(t).items() if s[0] == side), default=None) if b else None


def _fit(seen, a: float, b: float, start, end, cam) -> dict | None:
    s = [z for z in seen if a - SOUND_LAG + 0.03 <= z[0] <= b - SOUND_LAG - 0.02]
    if len(s) < 7:
        return None
    n = round((b - a) * 60) + 3
    held = lambda p: None if p is None else (float(p[0]), float(p[1]), 2.5, 2.5)
    try:
        f = fit(np.clip([round((z[0] - a + SOUND_LAG) * 60) for z in s], 0, n - 1), [z[1:] for z in s], n, cam, ends=(held(start), held(end)))
    except np.linalg.LinAlgError:
        return None
    return f if f["cost"] < BAD else None


def _body(pose: list | None, slot: str | None, players: Players) -> tuple:
    """How far a wrist got from the shoulders, and sideways from the hips, in standing heights: the most of the pictures
    around the hit."""
    arm, wide = [], []
    for z in pose or []:
        v = (z or {}).get(slot)
        tall = players.standing(slot[0], v[1]) if v else None
        if not tall:
            continue
        k = np.array(v[3:21], float).reshape(-1, 2)  # nose, shoulders, elbows, wrists, hips
        if min(k[1:3].min(), k[5:7].min()) <= 0:
            continue
        shoulders, hips = k[1:3].mean(0), k[7:9].mean(0)
        arm.append(max(np.hypot(*(k[j] - shoulders)) for j in (5, 6)) / tall)
        wide.append(max(abs(k[j][0] - hips[0]) for j in (5, 6)) / tall)
    return (max(arm), max(wide)) if arm else (None, None)


def rally(times: list[float], poses: list | None, seen: list[tuple], players: Players, cam: dict, last: str, lost: bool) -> list[float]:
    """The NAMES for a rally with hits at times, the last one by side last, which lost the point (touched or missed the
    winners' last shot) or won it (nobody touched its shot, as far as was heard). seen: (time, x, y) where the ball was
    really seen. poses: the players around the last hit's sound."""
    k = len(times) - (2 if lost else 1)
    other = "B" if last == "A" else "A"
    W, L = (other, last) if lost else (last, other)
    r = dict.fromkeys(NAMES)
    if k < 0:
        return [MISSING] * len(NAMES)
    t0, hitter, near = times[k], None, None
    if lost:
        t1, near = times[-1], _nearest(players, seen, times[-1], L)
    else:  # where the ball came closest to a loser's hand
        t1, close = t0 + 0.8, []
        for i in range(1, int(LOOK / STEP) + 1):
            b = _ball(seen, t0 + i * STEP)
            if b and abs(b[0] - t0 - i * STEP) <= 0.05:
                close += [(_hand(v, *b[1:]), t0 + i * STEP, s) for s, v in players.at(t0 + i * STEP).items() if s[0] == L]
        if close:
            _, t1, s = min(close)
            near = (0, s)
    hitter, slot = (z[1] if z else None for z in (_nearest(players, seen, t0, W), near))
    here, was, got = players.spot(t0, hitter), players.spot(t0, slot), players.spot(t1, slot)
    back = lambda p: float(abs(p[1] - NET) - KITCHEN)
    r["gap"] = t1 - t0
    if here is not None:
        r["behind"] = back(here)
    r["losersBack"] = max((back(p) for s in ("left", "right") if (p := players.spot(t0, f"{L}:{s}")) is not None), default=None)
    f = _fit(seen, t0, t1, here, got if lost else None, cam)
    if f:
        P = f["path"]
        up, n = P[1] - P[0], min(12, len(P) - 1)
        r["height"], r["rise"] = P[0][2], math.degrees(math.atan2(up[2], math.hypot(up[0], up[1])))
        r["mph"] = math.hypot(*(P[n] - P[0])[:2]) / (n / 60) * FT_S
        if was is not None:
            r["need"] = math.hypot(*(P[-1][:2] - was)) / max(t1 - t0, 0.15)
            r["needBack"] = (P[-1][1] - was[1]) * (-1 if L == "A" else 1)
        if got is not None:
            r["stretch"] = math.hypot(*(P[-1][:2] - got))
    if k > 0 and (g := _fit(seen, times[k - 1], t0, None, here, cam)):
        r["popup"] = g["path"][:, 2].max()
    if lost:
        r["arm"], r["wide"] = _body(poses, slot, players)
    return [MISSING if r[x] is None else round(float(r[x]), 2) for x in NAMES]


def read(clips: list[dict], sounds: list[float], frames, H, cam: dict, steps: list[dict], wrists: dict | None = None) -> int:
    """Saves clip["obs"]["reach"] = {"A"|"B": {"lost": row, "won": row}}: the NAMES if that team hit last, and lost or won
    the point. One reading: averaging several, as ending.py does, scored no better here. steps: the players 10 times a
    second. Returns how many rallies were read."""
    n, players = 0, Players(steps)
    for i, c in enumerate(clips):
        times = [q["t"] for q in c.get("pops") or []]
        if len(times) < 2:
            continue
        a, b = times[max(len(times) - 3, 0)] - BEFORE, min([times[-1] + AFTER] + [d["pops"][0]["t"] - 0.4 for d in clips[i + 1:i + 2] if d.get("pops")])
        fr = frames(a - 0.1, b + 0.1)
        if len(fr) < 20:
            continue
        path, t0 = ball_path(fr, H, sounds, a, b, wrists)
        seen = [(t0 + j / 60, v[0], v[1]) for j, v in sorted(path.items()) if v[2]]
        c["obs"] = {**(c.get("obs") or {}), "reach": {
            t: {how: rally(times, c["pops"][-1].get("pose"), seen, players, cam, t, how == "lost") for how in ("lost", "won")} for t in "AB"}}
        n += 1
    return n
