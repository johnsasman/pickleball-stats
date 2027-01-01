"""Estimated speed of each shot, in mph as the ball leaves the paddle (Dec 31 2026).

A 3D flight (flight.fit) is fitted between the hit and the next one, held tightly to where the two hitters stood. The
speed is only kept when the flight is clear: it fits the ball's path in the picture, starts at the hitter, goes the
right way, and gives about the same speed from either half of the frames and with the hit a little earlier or later.
Any other shot gets no speed. shots[k]["mph"] is a whole number.

How far off: against speeds worked out from John's own hit and bounce marks (distance and time, 3 games), 43 of 69 shots
got a speed, 2 mph off (median) and within 4.5 mph on 9 of 10. In all 8 games 721 of 1294 shots got one, 56 mph the
fastest. The ball slows down quickly, so the speed off the paddle also depends on
the air drag assumed: published wind-tunnel drag for outdoor balls (0.33) in thin Denver air is about 0.0085 per foot,
indoor balls (0.45) at sea level about 0.014. The video fits all of these about equally well, so DRAG sits in between;
the ends of that range move the speed by up to about 10%.
"""
from __future__ import annotations

import numpy as np

from .shottype import FT_S, LAST, LEAD, _flight, _spot, measure
from .track import ball_path

DRAG = 0.0095
GIVE = 0.2          # how tightly a flight is held to the hitters' spots, against shottype's
FIT = 3.0           # cost per frame at most
AT_HITTER = 6.0     # feet between the flight's start and the hitter's feet at most
SEEN = 0.4          # share of the frames with the ball really seen
TOLERANCE = 0.15    # the repeat fits have to agree this well
NUDGE = 1 / 30      # seconds the hit is moved for the repeat fits


def read(clips: list[dict], sounds: list[float], frames, H, cam: dict, reach: dict | None = None) -> int:
    """Fill in "mph" on every clip's shots where the flight is clear. frames(a, b) gives the ball detector's frames of
    a stretch (all read before, by the steps for who hit it and hit types). Returns how many shots got one."""
    n, cam = 0, {**cam, "drag": DRAG}
    for c in clips:
        obs = c.get("obs") or {}
        shots, ts = obs.get("shots") or [], [q["t"] for q in c["pops"]]
        if not ts or len(shots) < len(ts):
            continue
        side = obs.get("hitSide") or [None] * len(ts)
        a, b = ts[0] - LEAD, ts[-1] + LAST
        path, t0 = ball_path(frames(a, b), H, sounds, a, b, reach)
        seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
        for k in range(len(ts)):
            v = estimate(ts, k, shots, side, seen, cam)
            if v is not None:
                shots[k]["mph"] = round(v)
                n += 1
    return n


def estimate(ts, k, shots, side, seen, cam) -> float | None:
    """mph off the paddle of hit k, or None when the flight isn't clear."""
    spot = _spot(shots[k], side[k])
    if not spot or side[k] is None:
        return None

    def fitted(ts, seen):
        f = _flight(ts, k, shots, side, seen, [z[0] for z in seen], cam, GIVE)
        return f and (f, float(np.linalg.norm(f["path"][1] - f["path"][0]) * 60 * FT_S), measure(f)["mph"])

    until = min(ts[k + 1] if k + 1 < len(ts) else ts[k] + LAST, ts[k] + 2.6)
    stretch = [z for z in seen if ts[k] - 0.03 <= z[0] <= until - 0.08]
    if len(stretch) < SEEN * (until - ts[k] - 0.05) * 60:
        return None
    z = fitted(ts, seen)
    if not z:
        return None
    f, off, avg = z
    start = f["path"][0]
    if f["cost"] > FIT or (f["speed"] > 0) != (side[k] == "A") or np.hypot(start[0] - spot[0], start[1] - spot[1]) > AT_HITTER:
        return None
    moved = lambda d: [t + d if i == k else t for i, t in enumerate(ts)]
    half = lambda h: [z for i, z in enumerate(seen) if i // 4 % 2 == h]
    for again in ((ts, half(0)), (ts, half(1)), (moved(-NUDGE), seen), (moved(NUDGE), seen)):
        w = fitted(*again)
        if not w or abs(w[1] - off) > TOLERANCE * off or abs(w[2] - avg) > TOLERANCE * avg:
            return None
    return off
