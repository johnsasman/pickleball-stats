"""Estimated speed of each shot, in mph as the ball leaves the paddle (Dec 31 2026).

A 3D flight (flight.fit) is fitted between the hit and the next one, held tightly to where the two hitters stood. The
speed is only kept when the flight is clear: it fits the ball's path in the picture, starts at the hitter, goes the
right way, and gives about the same speed from either half of the frames and with the hit a little earlier or later.
Any other shot gets no speed. shots[k]["mph"] is a whole number.

How far off: against speeds worked out from John's own hit and bounce marks (distance and time, 3 games), 55 of 69
shots got a speed, 2 mph off (median) and within 4.7 mph on 9 of 10. In all 8 games 922 of 1294 shots got one, 56 mph
the fastest. 201 of those come from a second reading (estimate()), which is a little less sure: 12 marked ones, 2.4 mph
off (median), 9.6 at worst. The ball slows down quickly, so the speed off the paddle also depends on the air drag
assumed: published wind-tunnel drag for outdoor balls (0.33) in thin Denver air is about 0.0085 per foot, indoor balls
(0.45) at sea level about 0.014. The video fits all of these about equally well, so DRAG sits in between; the ends of
that range move the speed by up to about 10%.
"""
from __future__ import annotations

import numpy as np

from .shottype import FT_S, LAST, LEAD, _flight, _slot, _spot, measure
from .track import ball_path

DRAG = 0.0095
GIVE = 0.2          # how tightly a flight is held to the hitters' spots, against shottype's
FIT = 3.0           # cost per frame at most
AT_HITTER = 6.0     # feet between the flight's start and the hitter's feet at most
SEEN = 0.4          # share of the frames with the ball really seen
TOLERANCE = 0.15    # the repeat fits have to agree this well
NUDGE = 1 / 30      # seconds the hit is moved for the repeat fits
LATE = (0.05, -0.05, 0.1)  # seconds a hit may be off its sound (John's marked hits: -0.03 to +0.08)
SHIFT = 0.15        # and no more than this share of the flight's time, which would change the speed as much
SEEN_AGAIN = 0.6     # a second reading needs more of the ball seen
TRIES = 3           # at most this many other readings get the repeat fits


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
    """mph off the paddle of hit k, or None when the flight isn't clear.

    The player nearest the ball at the heard time is tried first. When that fails, also the partner, a server whose feet
    weren't found (from the ball, at the baseline), and the hit a few frames off its sound: the best fits of those."""
    if side[k] is None:
        return None
    until = min(ts[k + 1] if k + 1 < len(ts) else ts[k] + LAST, ts[k] + 2.6)
    stretch = [z for z in seen if ts[k] - 0.03 <= z[0] <= until - 0.08]
    if len(stretch) < SEEN * (until - ts[k] - 0.05) * 60:
        return None
    spots = _spots(shots[k], k, side[k], stretch, cam)
    if not spots:
        return None
    first = _checked(_moved(ts, k, 0), k, _at(shots, k, side[k], spots[0]), side, seen, cam)
    if first:
        return first
    if len(stretch) < SEEN_AGAIN * (until - ts[k] - 0.05) * 60:
        return None
    tries = []
    for spot in spots:
        for d in (0, *LATE):
            if abs(d) <= SHIFT * (until - ts[k]) and (d or spot is not spots[0]):
                t, so = _moved(ts, k, d), _at(shots, k, side[k], spot)
                z = _fitted(t, k, so, side, seen, cam)
                if z and _clear(z[0], spot, side[k]):
                    tries.append((z[0]["cost"], t, so))
    for _, t, so in sorted(tries, key=lambda z: z[0])[:TRIES]:
        v = _checked(t, k, so, side, seen, cam)
        if v:
            return v
    return None


def _spots(so, k, side, stretch, cam) -> list:
    court = {s: c for s, c in (so.get("court") or {}).items() if s[0] == side}
    first = _slot(so, side) if court else None
    out = [court[s] for s in sorted(court, key=lambda s: s != first)]
    if k == 0 and stretch:  # the server, where the ball's line of sight crosses the baseline
        Y = -1.5 if side == "A" else 45.5
        d = cam["R"].T @ np.array([(stretch[0][1] - cam["cx"]) / cam["f"], (stretch[0][2] - cam["cy"]) / cam["f"], 1.0])
        o = -cam["R"].T @ cam["tv"]
        x, _, z = o + (Y - o[1]) / d[1] * d
        if -4 < x < 24 and -1 < z < 9:
            out.append([float(x), Y])
    return out


def _at(shots, k, side, spot) -> list:
    return [*shots[:k], {"court": {f"{side}:hitter": spot}}, *shots[k + 1:]]


def _moved(ts, k, d) -> list:
    return [t + d if i == k else t for i, t in enumerate(ts)]


def _fitted(ts, k, shots, side, seen, cam) -> tuple | None:
    f = _flight(ts, k, shots, side, seen, [z[0] for z in seen], cam, GIVE)
    return f and (f, float(np.linalg.norm(f["path"][1] - f["path"][0]) * 60 * FT_S), measure(f)["mph"])


def _clear(f, spot, side) -> bool:
    start = f["path"][0]
    return f["cost"] <= FIT and (f["speed"] > 0) == (side == "A") and np.hypot(start[0] - spot[0], start[1] - spot[1]) <= AT_HITTER


def _checked(ts, k, shots, side, seen, cam) -> float | None:
    z = _fitted(ts, k, shots, side, seen, cam)
    if not z or not _clear(z[0], _spot(shots[k], side[k]), side[k]):
        return None
    _, off, avg = z
    half = lambda h: [z for i, z in enumerate(seen) if i // 4 % 2 == h]
    for t, s in ((ts, half(0)), (ts, half(1)), (_moved(ts, k, -NUDGE), seen), (_moved(ts, k, NUDGE), seen)):
        w = _fitted(t, k, shots, side, s, cam)
        if not w or abs(w[1] - off) > TOLERANCE * off or abs(w[2] - avg) > TOLERANCE * avg:
            return None
    return off
