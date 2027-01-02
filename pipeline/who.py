"""Which of the two partners hit each shot: the one whose hand the ball was at (Dec 30 2026).

hits.py works out which team hit each sound. The partner used to be the one whose wrist moved faster, which is wrong
whenever the other partner swings along, gets ready or runs. Here the followed ball (track.py) is compared with both
partners' wrists at the moment of the hit. On the 232 of John's 246 tagged hits (6 games) that the app records, the
right player went from 217 to 226, and to 229 with identity._lock_sides no longer guessing side changes. Nothing here
is learned from those tags.

Jan 1 2027, from John's corrected IMG_4792: two of his four wrong hitters were the right hand under the wrong name.
For one frame a second detection of the same person took the partner's place, so left and right swapped names (steady);
and a smash was given to the partner standing where a stray spot was taken for the falling ball, though the ball then
left from the other one's paddle (OUT).

Adds obs["shots"][k]["ballDist"] = {slot: distance from the ball to the nearer wrist, in player heights}.
infer._hitter reads it; shots without it keep the wrist-speed rule.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .hits import WRISTS, wrists
from .serve import KP, OFFSETS
from .track import SOUND_LAG, ball_path

FRAMES = 5      # the ball's closest approach is looked for this many frames either side of the hit
OUT, OUT_W = 8, 0.5  # the ball as seen over these frames after the hit counts half as much again: it leaves from the hitter
LEAD = 0.3      # seconds of ball path before a rally's first hit and after its last (already read for other steps)
TAIL = 0.4
L_WR, R_WR, KP_MIN = 9, 10, 0.3
SHOULDERS = tuple(3 + 2 * KP.index(j) for j in (5, 6))
FAR = 0.6       # player heights: a ball further than this from both wrists says nothing about the wing
AHEAD = 4.0     # feet in front of the body a ball is met. The camera stands behind the court, so a ball in front of a player
                # who is left or right of the middle looks shifted towards the middle; _ahead() takes that off


STEP = 0.1        # seconds between the looks at the players through the whole video (timeline.pose_scan)
RUN, SLACK = 20.0, 2.5  # ft/s and ft: a player can't have gone further than this since last seen
DEEP = 1 / 3      # the depth reading is this much less sure than the sideways one
UNSEEN = 6.0      # ft: leaving a player unplaced costs as much as this much movement
START = 14        # steps: the first 1.4 s (0.5 s before the serve and 0.9 s after) say who started on the right
NEARBY = 3.0      # ft: a reading at a hit is a followed player's when it is this close to where they were


def _pair(slots: dict, last: dict, limit: dict) -> dict:
    """{slot: 0|1}: which followed player each reading is. None of them may be further than limit[player] away."""
    off = lambda s, k: math.hypot(slots[s][0] - last[k][0], (slots[s][1] - last[k][1]) * DEEP)  # noqa: E731
    best, n = (len(last) * UNSEEN, {}), min(len(slots), len(last))
    for m in range(1, n + 1):
        for ss in itertools.combinations(slots, m):
            for kk in itertools.permutations(last, m):
                d = [off(s, k) for s, k in zip(ss, kk)]
                if all(x <= limit[k] for x, k in zip(d, kk)):
                    cost = sum(d) + (len(last) - m) * UNSEEN
                    if cost < best[0]:
                        best = (cost, dict(zip(ss, kk)))
    return best[1]


def follow(looks: list[dict]) -> dict:
    """Follow one end's two partners through a rally. looks: per step {"right"|"left": (court x, court y)}.
    {step: {0|1: (x, y)}}; player 0 is the one on the right at the start. Each player can only have moved so far since
    last seen, so a second detection of one of them, or a passer-by, doesn't take the other's place."""
    def walk(start, step):
        last = {0: looks[start]["right"], 1: looks[start]["left"]}
        seen, out, i = {0: start, 1: start}, {start: dict(last)}, start + step
        while 0 <= i < len(looks):
            got = _pair(looks[i], last, {k: SLACK + RUN * STEP * abs(i - seen[k]) for k in last})
            out[i] = {k: looks[i][s] for s, k in got.items()}
            for k, xy in out[i].items():
                last[k], seen[k] = xy, i
            i += step
        return out

    best = None  # a start on a wrong detection loses the real player: keep the start that holds both the longest
    for start in range(0, len(looks), 4):
        if len(looks[start]) == 2:
            out = {**walk(start, -1), **walk(start, 1)}
            held = sum(len(v) for v in out.values())
            if best is None or held > best[0]:
                best = (held, out)
    if best is None:
        return {}
    out, right = best[1], 0
    for i in range(min(START, len(looks))):
        for side, xy in looks[i].items():
            right += sum((side == "right") == (k == 0) or -1 for k, v in out[i].items() if v == xy)
    return out if right >= 0 else {i: {1 - k: xy for k, xy in v.items()} for i, v in out.items()}


class Partners:
    """Both ends' players followed through one rally, to name the readings at its hits."""

    def __init__(self, players: list[dict], a: float, b: float):
        self.i0 = max(0, int((a - 0.5) / STEP))
        part = players[self.i0:int((b + 0.3) / STEP) + 2]
        self.ends = {g: follow([{s[2:]: tuple(v[:2]) for s, v in f.items() if s[0] == g} for f in part]) for g in "AB"}

    def names(self, spots: dict, t: float) -> dict:
        """{slot as read: slot of the same player at the serve} for court spots {slot: (x, y)} read at second t. A
        reading that is neither player is left out. An end that couldn't be followed keeps its names."""
        out = {}
        for g, way in self.ends.items():
            mine = {s: v for s, v in spots.items() if s[0] == g}
            last, limit = {}, {}
            for k in (0, 1):
                near = min((i for i, v in way.items() if k in v), key=lambda i: abs((i + self.i0) * STEP - t), default=None)
                if near is not None and abs((near + self.i0) * STEP - t) <= 1:
                    last[k] = way[near][k]
                    limit[k] = NEARBY + RUN * abs((near + self.i0) * STEP - t)
            got = _pair(mine, last, limit) if len(last) == 2 else {s: int(s[2:] == "left") for s in mine}
            out.update({s: g + (":left" if k else ":right") for s, k in got.items()})
        return out


def steady(q: dict, so: dict, who: Partners) -> dict:
    """The hit q with its players named by who they were at the serve; the shot's own readings (so) are renamed too."""
    def rename(d, names):
        return {names[s]: v for s, v in d.items() if s in names}

    if so.get("court"):
        names = who.names(so["court"], q["t"])
        for f in ("speeds", "wings", "looks", "feet", "court"):
            if so.get(f):
                so[f] = rename(so[f], names)
    fr = q.get("pose")
    return q if not fr else {**q, "pose": [rename(f, who.names(f, q["t"] + dt)) if f else f for f, dt in zip(fr, OFFSETS)]}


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
    """{slot: how close the ball came to that player's nearer wrist around the hit, in player heights}, with the ball
    as seen leaving after it counted in."""
    i = int(round((q["t"] - SOUND_LAG - t0) * 60))
    ball = [path[j][:2] for j in range(i - FRAMES, i + FRAMES + 1) if j in path]
    if not ball:
        return {}
    left = [path[j][:2] for j in range(i, i + OUT + 1) if j in path and path[j][2]] or ball
    near = lambda ws, spots: min(math.dist(w, b) for w in ws for b in spots)  # noqa: E731
    return {s: round((near(ws, ball) + OUT_W * near(ws, left)) / (1 + OUT_W) / h, 3) for s, (ws, h) in hands(q, va).items()}


def _ahead(cam: dict, a) -> float:
    """How far to the right in the picture a ball AHEAD feet in front of this player looks, in player heights."""
    x, y = min(max(a[0], -6), 26), min(max(a[1], -10), 54)
    u = [(cam["R"] @ np.array([x, yy, 3.0]) + cam["tv"]) for yy in (y + (AHEAD if y < 22 else -AHEAD), y)]
    return float(cam["f"] * (u[0][0] / u[0][2] - u[1][0] / u[1][2]) / max(a[2], 1))


def unheard(q: dict, va) -> dict:
    """A hit nobody heard has no saved pose: its players are read from the video, laid out like serve.pose_at_sounds'."""
    at = {}
    for slot, p in va.slots_at(q["t"]).items():
        if p.get("court"):
            at[slot] = [p["court"]["x"], p["court"]["y"], p["height"]] + [float(v) if p["kp"][j, 2] >= KP_MIN else 0.0 for j in KP for v in p["kp"][j, :2]]
    return {**q, "pose": [None, None, None, at, None]} if at else q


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
    a forehand: all 19 John marked were, and the ball in the server's own hand is often misread. So is an overhand (8 of 8),
    and a return that couldn't be read is called one (16 of 20 were)."""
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
        if s.get("n") == 1 or s.get("type") == "smash" or s.get("n") == 2 and not s.get("wing") and s["hitter"]:
            s["wing"] = "forehand"


def closest(clips: list[dict], pops: list[dict], frames, H, va=None, cam: dict | None = None,
            players: list[dict] | None = None) -> int:
    """Fill in ballDist on every clip's shots. frames(a, b) gives the ball detector's frames of a stretch; players are
    the looks at the players through the whole video (timeline.pose_scan), when there are any.
    Returns the number of shots that got one."""
    ts, reach, n = sorted(q["t"] for q in pops), wrists(pops), 0
    for c in clips:
        shots = (c.get("obs") or {}).get("shots") or []
        a, b = c["pops"][0]["t"] - LEAD, c["pops"][-1]["t"] + TAIL
        path, t0 = ball_path(frames(a, b), H, ts, a, b, reach)
        partners = Partners(players, c["pops"][0]["t"], c["pops"][-1]["t"]) if players else None
        for n_q, (q, so) in enumerate(zip(c["pops"], shots)):
            if partners:
                q = c["pops"][n_q] = steady(q, so, partners)
            d = distances(q, path, t0, va) if path else {}
            if d:
                so["ballDist"] = d
                n += 1
            if path and not q.get("pose") and hasattr(va, "slots_at"):
                q = unheard(q, va)  # for the side of the body only
                q = steady(q, {}, partners) if partners else q
            b = ball_sides(q, path, t0, cam) if path else {}
            if b:
                so["ballSide"] = b
    return n
