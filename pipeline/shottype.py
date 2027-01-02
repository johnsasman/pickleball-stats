"""Hit types by John's definitions (Dec 31 2026), from how the ball flew and where all four players stood.

"Near the kitchen" is within NEAR feet of one's own kitchen line for the hitter and MET for the opponents. From shot 3 on (serves and returns have no type):

  lob      a really high ball, hit slowly
  smash    overhand: hit fast from above the head (the app calls it Overhand)
  drive    fast, hitter not near the kitchen
  drop     slow with an arc, hitter not near the kitchen, comes down near the other kitchen
  kdrive   Kr, kitchen drive: hitter near the kitchen, opponents not, fast
  kdrop    Kd, kitchen drop: the same but slow, and comes down near the other kitchen
  with the hitter and the opponents near their kitchens:
  counter  fast, right after a speed-up or another counter
  speedup  any other fast hit
  reset    slow, right after a fast hit (speed-up, counter, either drive or an overhand)
  dink     any other slow hit

A slow ball from the back, or at opponents who are back, that lands deep is a drive (or kitchen drive): it does not
fit a drop. "Slow" allows for the arc: a ball that is hit upward and comes down short is slow even at 20 mph (_slow).
A soft arc the opponent takes in the air near their own kitchen is slow too, wherever it would have landed (John: a
drop or dink "lands or is hit near the other kitchen"). When the two opponents stand differently, the one who plays the
ball counts. A 3rd shot is always a drive,
drop or lob, because the 3rd Shots page splits them that way.

read() saves what the ball did after each hit, obs["shots"][k]["flight"], from a 3D flight (flight.fit) between the
hit and the next one; name() turns it into types. The cut-offs come from 114 hits John typed in 8 games (Dec 31 2026) and the 56 he checked in the
first real run (Jan 1 2027). A high lob leaves the picture, so no whole flight fits it: its first climb tells ("lob").
"met" is how high the ball was when it was hit (setup_error.py).
The flight also says whether the ball bounced before the next hit, which makes that hit a volley or not ("bounced").
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from .flight import DRAG, fit
from .hits import WRISTS
from .track import SOUND_LAG, ball_path

NEAR = 5.0          # feet behind the kitchen line that still count as near it (John: a drive is from 4-5 feet back or more)
MET = 5.5           # the same for the opponents: they are still coming in when the ball is hit
KITCHEN, NET = 7.0, 22.0
FAST_TYPES = ("speedup", "counter", "kdrive", "drive", "smash")  # a slow hit at the kitchen right after one is a reset
CUT = 15.0          # a player whose feet are cut off at the bottom of the picture is back at the baseline
FAST_NEAR = 17.0    # without a flight, mph between the two players from near the kitchen: this fast is a fast hit
FAST_BACK = 20.0    # the same from further back
FAST, ARC = 18.5, 0.3  # with a flight: slow is under FAST mph, after taking off ARC mph for each degree it was hit upward,
DEEP = 5.5          # and down within this many feet past the other kitchen line
SOFT_AIR, AIR_RISE = 13.3, 20  # taken in the air near the kitchen: under this (mph less ARC), hit upward this much (degrees)
SOFT_NEAR = 12.0    # mph: slow wherever it lands, from near the kitchen
SOFT_BACK, SHORT = 15.0, 8.5  # from further back: this slow is a drop up to this many feet past the kitchen line
LOB_TOP, LOB_MAX, LOB_DEEP = 10.0, 18.0, 7.0  # a lob: feet up, mph at most, and feet past the kitchen line (a high drop is short)
CLIMB, CLIMB_MIN, CLIMB_TOP = 0.37, 7, 11.0  # a ball lost on its way up: seconds read, spots needed, feet up that make a lob
OVER_FAST, OVER_RISE, OVER_HEAD = 36.0, 3.0, -0.1  # an overhand: this fast (mph), hit no more upward than this (degrees),
                    # and the wrist about as high as the nose or higher (player heights; the paddle is above the wrist)
REACH_FAST, REACH_HEAD = 28.0, 0.1  # with the wrist clearly above the head, this fast is enough for an overhand
UP_HIGH = -0.05     # the wrist this high at a hit whose incoming ball couldn't be read: it came down out of the air, a volley
AIR_GAP, AIR_NEAR = 1.05, 6.5  # else a volley when it came back within this many seconds to a player this near the kitchen (feet)
BAD_FIT, BAD_LAST = 3.0, 6.0  # a flight that fits worse than this (cost per frame) is not used; the last ball of a rally
                    # often hits the net or bounces twice, which no clean flight fits, so it gets more room
LAST = 1.0          # seconds of ball read after a rally's last hit
LONGEST = 2.6
LEAD, NOSE = 0.3, 4
REACH = 1.5         # feet in front of the hitter's feet that the ball is hit
FT_S = 0.6818       # feet per second to mph


def _slot(so: dict, side: str | None) -> str | None:
    """The player of that side whose hand the ball was closest to (who.py), else the faster wrist."""
    court = [s for s in so.get("court") or {} if s[0] == side]
    near, fast = so.get("ballDist") or {}, so.get("speeds") or {}
    return min((s for s in court if s in near), key=near.get, default=None) or max(court, key=lambda s: fast.get(s, 0), default=None)


def _spot(so: dict, side: str | None) -> tuple | None:
    c = (so.get("court") or {}).get(_slot(so, side))
    return (c[0], c[1], 2.5, 2.5 if len(c) < 3 else 5.0) if c else None


def _over_head(q: dict, slot: str | None) -> float | None:
    """How far the higher wrist is above the nose around the hit, in player heights."""
    out = []
    for i in (2, 3):
        a = ((q.get("pose") or [None] * 5)[i] or {}).get(slot)
        if a and a[NOSE] > 0:
            ys = [a[j + 1] for j in WRISTS if a[j + 1] > 0]
            if ys:
                out.append((a[NOSE] - min(ys)) / max(a[2], 1))
    return round(max(out), 2) if out else None


def measure(f: dict) -> dict:
    """mph: speed along the court to where the ball lands (or would, had nobody hit it); deep: that spot in feet past the
    other kitchen line (below 0: in the kitchen or short of it); rise: degrees up off the paddle; top: feet."""
    P = f["path"]
    away = 1 if f["speed"] > 0 else -1
    if f["bounce"]:
        n = max(f["bounce"][0], 1)
        end, secs, top = P[n], n / 60, P[:n + 1, 2].max()
    else:
        end, v, secs, top = P[-1].copy(), (P[-1] - P[-2]) * 60, len(P) / 60, P[:, 2].max()
        while end[2] > 0 and secs < 5:
            v = v - (DRAG * np.linalg.norm(v) * v + np.array([0, 0, 32.2])) / 60
            end, secs = end + v / 60, secs + 1 / 60
            top = max(top, end[2])
    d = P[1] - P[0]
    return {"mph": round(float(np.hypot(*(end - P[0])[:2]) / secs * FT_S), 1), "deep": round(float((end[1] - NET) * away - KITCHEN), 1),
            "rise": round(math.degrees(math.atan2(d[2], np.hypot(d[0], d[1])))), "top": round(float(top), 1)}


def read(clips: list[dict], sounds: list[float], frames, H, cam: dict, reach: dict | None = None) -> int:
    """Fill in "flight" on every clip's shots from the 3rd on. frames(a, b) gives the ball detector's frames of a
    stretch. Returns how many shots could be read."""
    n_read = 0
    for c in clips:
        obs = c.get("obs") or {}
        shots, ts = obs.get("shots") or [], [q["t"] for q in c["pops"]]
        if len(ts) < 3 or len(shots) < len(ts):
            continue
        side = obs.get("hitSide") or [None] * len(ts)
        a, b = ts[2] - LEAD, ts[-1] + LAST
        path, t0 = ball_path(frames(a, b), H, sounds, a, b, reach)
        seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
        at = [z[0] for z in seen]
        for k in range(2, len(ts)):
            f = _flight(ts, k, shots, side, seen, at, cam)
            m = measure(f) if f and f["cost"] <= (BAD_LAST if k + 1 == len(ts) else BAD_FIT) else {}
            up = _over_head(c["pops"][k], _slot(shots[k], side[k]))
            if up is not None:
                m["overHead"] = up
            z = _met_at(ts[k], _spot(shots[k], side[k]), path, t0, cam)
            if z is not None:
                m["met"] = z
            if "mph" in m and k + 1 < len(ts) and ts[k + 1] - ts[k] <= LONGEST:
                m["bounced"] = bool(f["bounce"])
            if m:
                shots[k]["flight"] = m
            if "mph" not in m and _lob(ts, k, shots, side, seen, at, cam):
                m["lob"] = True
                shots[k]["flight"] = m
            n_read += "mph" in m
    return n_read


def _met_at(t, spot, path: dict, t0: float, cam: dict) -> float | None:
    """How many feet up the ball was when it was hit, taking it to be just in front of the hitter."""
    from .netcord import in_net_plane  # netcord needs this module too
    if not spot:
        return None
    along, mid = spot[1] + (REACH if spot[1] < NET else -REACH), round((t - SOUND_LAG - t0) * 60)
    at = [in_net_plane(cam, *path[i][:2], along=along) for i in range(mid - 2, mid + 3) if i in path and path[i][2]]
    at = [q[2] for q in at if q is not None]
    return round(float(np.median(at)), 1) if at else None


def _flight(ts, k, shots, side, seen, at, cam, give: float = 1.0) -> dict | None:
    """The 3D flight from hit k to the next, held to where the two hitters stood (give under 1: more tightly)."""
    t, last = ts[k], k + 1 == len(ts)
    stop = t + LAST if last else min(ts[k + 1], t + LONGEST)
    s = seen[bisect.bisect_left(at, t - SOUND_LAG + 0.03):bisect.bisect_right(at, stop - SOUND_LAG - 0.02)]
    if len(s) < 9:
        return None
    to = None if last or stop < ts[k + 1] or side[k] == side[k + 1] else _spot(shots[k + 1], side[k + 1])
    return _fit(s, t, stop, _spot(shots[k], side[k]), to, cam, give)


def _fit(s, t, stop, me, to, cam, give: float = 1.0) -> dict | None:
    n = round((stop - t) * 60) + 3
    held = lambda c: (c[0], c[1], c[2] * give, c[3] * give) if c else None
    try:
        return fit(np.clip([round((z[0] - t + SOUND_LAG) * 60) for z in s], 0, n - 1), [z[1:] for z in s], n, cam, ends=(held(me), held(to)))
    except np.linalg.LinAlgError:
        return None


def _lob(ts, k, shots, side, seen, at, cam) -> bool:
    """Whether a ball no whole flight fits was going up like a lob: its first climb, as long as it was seen rising."""
    t, last = ts[k], k + 1 == len(ts)
    stop = t + LAST if last else min(ts[k + 1], t + LONGEST)
    up: list[tuple] = []
    for z in seen[bisect.bisect_left(at, t - SOUND_LAG + 0.03):bisect.bisect_right(at, min(stop, t + CLIMB) - SOUND_LAG)]:
        if len(up) > 1 and (z[2] > up[-1][2] + 2 or z[0] - up[-1][0] > 0.075):
            break
        up.append(z)
    if len(up) < CLIMB_MIN:
        return False
    to = None if last or side[k] == side[k + 1] else _spot(shots[k + 1], side[k + 1])
    f = _fit(up, t, stop, _spot(shots[k], side[k]), to, cam)
    return bool(f) and f["cost"] <= BAD_FIT and measure(f)["top"] >= CLIMB_TOP


def behind(spot) -> float | None:
    """Feet behind one's own kitchen line (below 0: in the kitchen)."""
    return None if not spot else CUT if len(spot) > 2 else abs(spot[1] - NET) - KITCHEN


def name(shots: list[dict], teams: dict) -> list[str | None]:
    """The type of each shot: {"t", "hitter", "spots": {player: [x, y]}, "flight"}. None where it can't be told."""
    out: list[str | None] = []
    for k, s in enumerate(shots):
        out.append(_name(shots, k, out[-1] if out else None, teams) if k >= 2 else None)
    return out


def _name(shots, k, before, teams) -> str | None:
    s, f, spots = shots[k], shots[k].get("flight") or {}, shots[k].get("spots") or {}
    me = behind(spots.get(s["hitter"]))
    if me is None:
        return None
    nxt = shots[k + 1] if k + 1 < len(shots) else None
    if f.get("lob"):
        return "lob"
    mph, deep = f.get("mph"), f.get("deep")
    if mph is None:  # no flight: the players' distance over the time the ball took
        there = behind((nxt or {}).get("spots", {}).get(nxt["hitter"])) if nxt else None
        if there is None or not 0.2 < nxt["t"] - s["t"] < LONGEST:
            return None
        mph = (me + there + 2 * KITCHEN) / (nxt["t"] - s["t"]) * FT_S
    if f.get("top", 0) >= LOB_TOP and mph <= LOB_MAX and deep >= LOB_DEEP:
        return "lob"
    if k > 2 and _overhand(f, mph):
        return "smash"
    near = me <= NEAR
    slow = mph < (FAST_NEAR if near else FAST_BACK) if deep is None else _slow(mph, deep, f["rise"], near) or _taken_soft(f, nxt)
    if not near or k == 2:
        return "drop" if slow else "drive"
    if not _met(shots, k, teams):
        return "kdrop" if slow else "kdrive"
    if not slow:
        return "counter" if before in ("speedup", "counter") else "speedup"
    return "reset" if before in FAST_TYPES else "dink"


def _overhand(f, mph) -> bool:
    up = f.get("overHead", -1)
    return up > OVER_HEAD and mph >= OVER_FAST and f.get("rise", 90) <= OVER_RISE or up > REACH_HEAD and mph >= REACH_FAST and f.get("rise", 90) <= OVER_RISE + 2


def contact(shots: list[dict], k: int) -> str | None:
    """"bounce" or "volley" for shot k, from the 4th on (the return and the 3rd shot always bounce). The flight from the
    hit before tells. Where it couldn't be read, mostly after a lob, the hitter's raised arm, the time and the place give
    the likelier one (right on 5 of 5 and 123 of 146 of the hits John marked)."""
    if k < 3:
        return None
    bounced = (shots[k - 1].get("flight") or {}).get("bounced")
    if bounced is None:
        me = behind((shots[k].get("spots") or {}).get(shots[k]["hitter"]))
        bounced = not ((shots[k].get("flight") or {}).get("overHead", -1) > UP_HIGH
                       or me is not None and me < AIR_NEAR and shots[k]["t"] - shots[k - 1]["t"] < AIR_GAP)
    return "bounce" if bounced else "volley"


def _slow(mph, deep, rise, near) -> bool:
    if mph < SOFT_NEAR if near else (mph < SOFT_BACK and deep <= SHORT):
        return True
    return deep <= DEEP and mph - ARC * rise < FAST


def _taken_soft(f, nxt) -> bool:
    """A soft arc the next hitter volleyed from near their own kitchen."""
    to = behind((nxt.get("spots") or {}).get(nxt["hitter"])) if nxt else None
    return to is not None and to <= MET and f.get("bounced") is False and f["rise"] >= AIR_RISE and f["mph"] - ARC * f["rise"] < SOFT_AIR


def _met(shots, k, teams) -> bool:
    """Whether the opponent the ball went to is near the kitchen (the closer one when it isn't known who that is)."""
    s = shots[k]
    foes = next((t for t in teams.values() if s["hitter"] not in t), [])
    spots = s.get("spots") or {}
    if k + 1 < len(shots) and shots[k + 1]["hitter"] in foes and spots.get(shots[k + 1]["hitter"]):
        return behind(spots[shots[k + 1]["hitter"]]) <= MET
    d = [behind(spots[p]) for p in foes if spots.get(p)]
    return bool(d) and min(d) <= MET
