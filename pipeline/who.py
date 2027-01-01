"""Which of the two partners hit each shot: the one whose hand the ball was at (Dec 30 2026).

hits.py works out which team hit each sound. The partner used to be the one whose wrist moved faster, which is wrong
whenever the other partner swings along, gets ready or runs. Here the followed ball (track.py) is compared with both
partners' wrists at the moment of the hit. On the 232 of John's 246 tagged hits (6 games) that the app records, the
right player went from 217 to 226, and to 229 with identity._lock_sides no longer guessing side changes. Nothing here
is learned from those tags.

Adds obs["shots"][k]["ballDist"] = {slot: distance from the ball to the nearer wrist, in player heights}.
infer._hitter reads it; shots without it keep the wrist-speed rule.
"""
from __future__ import annotations

import math

import numpy as np

from .hits import WRISTS, wrists
from .serve import KP
from .track import SOUND_LAG, ball_path

FRAMES = 5      # the ball's closest approach is looked for this many frames either side of the hit
LEAD = 0.3      # seconds of ball path before a rally's first hit and after its last (already read for other steps)
TAIL = 0.4
L_WR, R_WR, KP_MIN = 9, 10, 0.3
SHOULDERS = tuple(3 + 2 * KP.index(j) for j in (5, 6))
FAR = 0.6       # player heights: a ball further than this from both wrists says nothing about the wing
AHEAD = 4.0     # feet in front of the body a ball is met. The camera stands behind the court, so a ball in front of a player
                # who is left or right of the middle looks shifted towards the middle; _ahead() takes that off


def hands(q: dict, va=None) -> dict:
    """{slot: ([wrist points], player height)} at a hit. A player not seen at that moment is taken from 0.2 s earlier
    or later; a hit nobody heard has no saved pose, so its players are read from the video."""
    out = {}
    fr = q.get("pose") or []
    for i in (3, 2, 4):
        for slot, a in ((fr[i] or {}) if len(fr) > i else {}).items():
            out.setdefault(slot, ([(a[j], a[j + 1]) for j in WRISTS], max(a[2], 1)))
    if not fr and hasattr(va, "slots_at"):
        for slot, p in va.slots_at(q["t"]).items():
            w = [tuple(map(float, p["kp"][j, :2])) for j in (L_WR, R_WR) if p["kp"][j, 2] >= KP_MIN]
            if w:
                out[slot] = (w, max(p["height"], 1))
    return out


def distances(q: dict, path: dict, t0: float, va=None) -> dict:
    """{slot: how close the ball came to that player's nearer wrist around the hit, in player heights}."""
    i = int(round((q["t"] - SOUND_LAG - t0) * 60))
    ball = [path[j][:2] for j in range(i - FRAMES, i + FRAMES + 1) if j in path]
    if not ball:
        return {}
    return {s: round(min(math.dist(w, b) for w in ws for b in ball) / h, 3) for s, (ws, h) in hands(q, va).items()}


def _ahead(cam: dict, a) -> float:
    """How far to the right in the picture a ball AHEAD feet in front of this player looks, in player heights."""
    x, y = min(max(a[0], -6), 26), min(max(a[1], -10), 54)
    u = [(cam["R"] @ np.array([x, yy, 3.0]) + cam["tv"]) for yy in (y + (AHEAD if y < 22 else -AHEAD), y)]
    return float(cam["f"] * (u[0][0] / u[0][2] - u[1][0] / u[1][2]) / max(a[2], 1))


def ball_sides(q: dict, path: dict, t0: float, cam: dict | None = None) -> dict:
    """{slot: [how far the ball is to the right of the player's chest, in player heights, "L"|"R": the hand nearer to it]}
    at a hit. Right is the player's own: the far side faces the camera. cam: flight.camera's, to allow for the view."""
    i = int(round((q["t"] - SOUND_LAG - t0) * 60))
    j = min((j for j in range(i - 6, i + 7) if j in path), key=lambda j: abs(j - i), default=None)
    if j is None:
        return {}
    ball, best, fr = path[j][:2], {}, q.get("pose") or []
    for n in (2, 3):
        for slot, a in ((fr[n] or {}) if len(fr) > n else {}).items():
            if min(a[s] for s in SHOULDERS) <= 0:
                continue
            h = max(a[2], 1)
            d, hand = min((math.dist(ball, a[w:w + 2]) / h, x) for w, x in zip(WRISTS, "LR") if a[w] > 0) if any(a[w] > 0 for w in WRISTS) else (9, "")
            if d <= FAR and d < best.get(slot, (9,))[0]:
                right = (ball[0] - sum(a[s] for s in SHOULDERS) / 2) / h - (_ahead(cam, a) if cam else 0)
                best[slot] = (d, [round(right if slot[0] == "A" else -right, 3), hand])
    return {s: v[1] for s, v in best.items()}


def wings(rallies: list[dict]) -> None:
    """Forehand or backhand from the side of the body the ball was on, once per match: a player whose left hand is the
    one nearer the ball on most hits is left-handed. Hits without a reading keep the wrist's (vision.wing_of). A serve is
    a forehand: all 19 John marked were, and the ball in the server's own hand is often misread."""
    shots = [s for r in rallies for s in r["shots"] + [r["ending"].get("touch")] if s]  # touch: the loser's last, kept aside
    left: dict = {}
    for s in shots:
        if s.get("ball") and s["hitter"]:
            left.setdefault(s["hitter"], []).append(s["ball"][1] == "L")
    for s in shots:
        b = s.pop("ball", None)
        if b and s["hitter"]:
            lefty = 2 * sum(left[s["hitter"]]) > len(left[s["hitter"]])
            s["wing"] = "forehand" if (-b[0] if lefty else b[0]) > 0 else "backhand"
        if s.get("n") == 1:
            s["wing"] = "forehand"


def closest(clips: list[dict], pops: list[dict], frames, H, va=None, cam: dict | None = None) -> int:
    """Fill in ballDist on every clip's shots. frames(a, b) gives the ball detector's frames of a stretch.
    Returns the number of shots that got one."""
    ts, reach, n = sorted(q["t"] for q in pops), wrists(pops), 0
    for c in clips:
        shots = (c.get("obs") or {}).get("shots") or []
        a, b = c["pops"][0]["t"] - LEAD, c["pops"][-1]["t"] + TAIL
        path, t0 = ball_path(frames(a, b), H, ts, a, b, reach)
        for q, so in zip(c["pops"], shots):
            d = distances(q, path, t0, va) if path else {}
            if d:
                so["ballDist"] = d
                n += 1
            b = ball_sides(q, path, t0, cam) if path else {}
            if b:
                so["ballSide"] = b
    return n
