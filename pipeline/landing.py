"""Where each shot first came down, for "Review close calls" in the app (Dec 31 2026).

read() saves obs["shots"][k]["land"] = {"t": video time, "x", "y": court feet as the camera sees it (court.py), "u", "v":
the spot in the picture as fractions, "by": "seen" or "flight"}. infer.build_rally copies it onto the shot, and
engine/close.js works out the distance to the lines.

- "seen": the followed ball turns from down to up in the picture (flight.bounces). Against John's 57 marked bounces in
  IMG_4789 and IMG_4792 this is about 0.1 ft off sideways and 0.3 ft (near) to 0.5 ft (far) along the court.
- "flight": no turn was seen; the bounce of a 3D flight between two hits that fits well, about 0.3 ft and 1 ft off.
A ball that came down on the hitter's own side, or at the net, has no landing here: it is no in or out call.
"""
from __future__ import annotations

import numpy as np

from .court import NET_Y, to_court, to_image
from .flight import bounces, fit
from .track import SOUND_LAG, ball_path

RADIUS = 0.12           # feet: the middle of a ball on the ground is this high, so the camera sees it a little too far away
LEAD, AFTER = 0.8, 2.5  # seconds of ball read before a rally's serve and after its last hit
SOON, LATE = 0.12, 0.04 # a turn this soon after a hit, or this close to the next one, is the hit itself
AT_NET = 1.0            # feet from the net that are too close to it to be a landing
FAR_OUT = 12.0          # farther outside the lines than this is not a first bounce
FIT = 1.0               # a flight's cost per frame, when no bounce was seen
LONGEST = 2.6
LAST_FITS, LAST_OVER = (1.5, 1.1, 0.8), 4.0  # seconds after a rally's last hit, and feet past the net (see _flight)


def on_ground(x: float, y: float, cam: dict) -> tuple[float, float]:
    """The court spot under a ball that lies on the ground where the court map says (x, y)."""
    c = -cam["R"].T @ cam["tv"]
    k = RADIUS / c[2]
    return float(x + (c[0] - x) * k), float(y + (c[1] - y) * k)


def sides(hit_side: list, n: int) -> list:
    """The side ("A" near the camera, "B" far) of every hit; one that was not read is the other one than its neighbour's."""
    s = [*(hit_side or []), *[None] * n][:n]
    for r in (range(1, n), range(n - 2, -1, -1)):
        for k in r:
            o = s[k - 1] if r.step > 0 else s[k + 1]
            if s[k] is None and o:
                s[k] = "B" if o == "A" else "A"
    return s


def _over(y: float, side: str) -> float:
    """Feet past the net from the hitter's side."""
    return (y - NET_Y) * (1 if side == "A" else -1)


def _flight(seen: list[tuple], t: float, nxt: float | None, side: str, cam: dict) -> dict | None:
    """The 3D flight of the ball hit at t, when it fits well and bounces. The last ball of a rally bounces again and again,
    which no single flight fits, so there the longest stretch that does fit counts, and only well past the net."""
    if nxt is not None and not 0.35 < nxt - t < LONGEST:
        return None
    for w in LAST_FITS if nxt is None else (nxt - t,):
        s = [q for q in seen if t + 0.03 < q[0] < t + w - 0.02]
        if len(s) < 9:
            continue
        n = round(w * 60) + 3
        try:
            f = fit(np.clip([round((q[0] - t) * 60) for q in s], 0, n - 1), [q[1:] for q in s], n, cam)
        except np.linalg.LinAlgError:
            continue
        if f["bounce"] and f["cost"] <= FIT and (nxt is not None or _over(f["bounce"][2], side) > LAST_OVER):
            return f
    return None


def spot(turns: list[tuple], seen: list[tuple], t: float, nxt: float | None, side: str, cam: dict) -> dict | None:
    """The landing of the ball hit at t (video time) by one side, up to the next hit. turns: flight.bounces()."""
    stop = nxt if nxt is not None else t + AFTER
    first = next((q for q in turns if t + SOON < q[0] < stop - LATE), None)
    if first:
        b, x, y = first
        x, y, by = *on_ground(x, y, cam), "seen"
    else:
        f = _flight(seen, t, nxt, side, cam)
        if not f:
            return None
        b, x, y, by = t + f["bounce"][0] / 60, *f["bounce"][1:], "flight"
    if _over(y, side) < AT_NET or max(-x, x - 20, -y, y - 44) > FAR_OUT:
        return None
    return {"t": round(b, 2), "x": round(x, 2), "y": round(y, 2), "by": by}


def read(clips: list[dict], sounds: list[float], frames, H, cam: dict, reach: dict | None = None) -> int:
    """Fill in "land" on every clip's shots. frames(a, b) gives the ball detector's frames of a stretch. Returns how many
    landings were found."""
    found = 0
    for i, c in enumerate(clips):
        shots, ts = (c.get("obs") or {}).get("shots") or [], [q["t"] for q in c.get("pops") or []]
        if not ts or len(shots) < len(ts):
            continue
        stop = min([ts[-1] + AFTER] + [d["pops"][0]["t"] - 0.4 for d in clips[i + 1:i + 2] if d.get("pops")])
        a = ts[0] - LEAD
        path, t0 = ball_path(frames(a, stop), H, sounds, a, stop, reach)
        turns = bounces(path, t0, H)
        seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
        side = sides(c["obs"].get("hitSide"), len(ts))
        for k, t in enumerate(ts):
            if side[k] is None:
                continue
            land = spot(turns, seen, t - SOUND_LAG, ts[k + 1] - SOUND_LAG if k + 1 < len(ts) else None, side[k], cam)
            if land:
                u, v = to_image(H, land["x"], land["y"])
                shots[k]["land"] = {**land, "u": round(u / (2 * cam["cx"]), 4), "v": round(v / (2 * cam["cy"]), 4)}
                found += 1
    return found
