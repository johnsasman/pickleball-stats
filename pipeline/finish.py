"""Second look at a rally's hits with the ball's path (Jan 2 2027), around touch.py's own steps.

- at_hand: a hit put at a stray sound or at the bounce moves to the moment the ball was really hit.
- split_last: two hits at a rally's end that were counted as one flight get the missing hit between them back.
- over: hits after the point was over go: the ball had landed long, had bounced twice, or nothing was heard or seen.
- answers: the other team's last touch, where the ball's path breaks right at one of their players.

Every cut-off was set on the same 8 marked games, and some rules rest on one or two of their rallies.
"""
from __future__ import annotations

import numpy as np

from .court import to_court
from .flight import bounces, fit
from .hits import chances, wrists
from .touch import _from_team, after, players
from .track import SOUND_LAG, ball_path

HEARD, CLEAR = 10.0, -10.0  # a sound this sharp (rise, dB) and this loud against the usual paddle sound can be a hit
TWO_PARTS, ONE_PART = 1.0, 4.0  # flight.fit costs: two flights that fit, one that doesn't
BREAKS = 3.0       # the path breaks at a touch: one flight through it fits this many times worse than the flight up to it


class Look:
    """What the steps read about one game."""

    def __init__(self, pops, sounds, frames, H, cam, pose, model, check):
        self.pops, self.frames, self.H, self.cam, self.pose, self.model, self.check = pops, frames, H, cam, pose, model, check
        self.rows = np.array(sorted(r[:4] for r in sounds), float).reshape(-1, 4)
        self.ts, self.reach, self.body = [q["t"] for q in pops], wrists(pops), players(pose)
        self.known = {}
        self.usual = float(np.median([q["db"] for q in pops])) if pops else 0.0

    def ball(self, a: float, b: float) -> tuple[dict, float]:
        fr = self.frames(a - 1.5, b + 1.7)
        return ball_path(fr, self.H, self.ts, a - 1.2, b + 1.5, self.reach) if len(fr) >= 20 else ({}, 0.0)

    def touches(self, g: list[dict], stop: float | None = None, point: bool = False) -> list[tuple]:
        """[(sound time, chance that the other team touched the ball, seconds the point still looked on)] after the last of g."""
        key = (tuple(q["t"] for q in g[-3:]), stop, point)
        if key in self.known:
            return self.known[key]
        ms = after({"pops": g}, {"pops": [{"t": stop}]} if stop else None, self.pops, self.rows, self.frames, self.H, self.body,
                   self.check if point else None)
        p = chances(self.model, np.array([m[1] for m in ms]))[:, 0] if ms else []
        self.known[key] = [(m[0] + SOUND_LAG, float(q), m[2]) for m, q in zip(ms, p)]
        return self.known[key]

    def sound(self, t: float, within: float = 0.1) -> tuple[float, float]:
        """(sharpness, loudness against the usual) of the sound nearest t; (-1, -99) when there is none."""
        if not len(self.rows):
            return -1.0, -99.0
        r = self.rows[int(np.argmin(np.abs(self.rows[:, 0] - t)))]
        return (float(r[2]), float(r[1] - self.usual)) if abs(r[0] - t) < within else (-1.0, -99.0)

    def flight(self, seen: list[tuple], a: float, b: float) -> dict | None:
        z = [v for v in seen if a - 0.03 <= v[0] <= b - SOUND_LAG]
        if len(z) < 9:
            return None
        n = round((b - a) * 60) + 3
        try:
            return fit(np.clip([round((v[0] - a + SOUND_LAG) * 60) for v in z], 0, n - 1), [v[1:] for v in z], n, self.cam)
        except np.linalg.LinAlgError:
            return None

    def from_team(self, f: dict, a: float, t: float, side: str) -> float | None:
        i = round((t - SOUND_LAG) * 10)
        return _from_team(f["path"][min(len(f["path"]) - 1, round((t - a) * 60))], self.pose[max(0, i - 1):i + 2], side)


def _seen(path: dict, t0: float) -> list[tuple]:
    return [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]


def _cost(f: dict | None) -> float:
    return f["cost"] if f else 9.0


def _other(side: str) -> str:
    return "B" if side == "A" else "A"


def at_hand(c: dict, look: Look, first: int = 1) -> tuple[dict, list[tuple]]:
    """Moves hits, from the first-th on, to the moment the ball was hit. Returns (clip, [(from, to)])."""
    g, moved = list(c["pops"]), []
    for k in range(max(1, first), len(g)):
        q, a = g[k], g[k - 1]["t"]
        b, nxt = q["t"], g[k + 1]["t"] if k + 1 < len(g) else None
        ms = look.touches(g[:k], b + 1.0)
        hand = lambda t, w=0.07: max((p for u, p, _ in ms if abs(u - t) < w), default=0.0)
        now, heard = hand(b), look.sound(b, 0.07)[0] >= 8
        if not ms or (now > 0.15 and heard):  # a hand and a sound: nothing to look for
            continue
        seen, end = _seen(*look.ball(a, nxt or b + 0.9)), nxt or b + 0.45
        two = lambda t: (_cost(look.flight(seen, a, t)), _cost(look.flight(seen, t, nxt or t + 0.45)))
        was, best = two(b), None
        lo, hi = max(a + 0.35, b - 0.55), min(b + 0.55, nxt - 0.3 if nxt else 1e9)
        for t in [u for u, _, _ in ms] + [float(r[0]) for r in look.rows if r[2] >= HEARD]:
            if not lo < t < hi or abs(t - b) <= 0.1:
                continue
            p, (sharp, loud) = hand(t), look.sound(t, 0.07)
            clear = sharp >= HEARD and loud >= CLEAR
            if not (nxt and now <= 0.15 or p >= 0.7 and now <= 0.15 or not heard and clear):
                continue
            new = two(t)
            if ((nxt and now <= 0.15 and max(new) <= 0.5 and max(was) >= 1.5)                       # the ball turned there, not at b
                    or (p >= 0.7 and now <= 0.15 and sum(new) < sum(was) - 0.3)                     # a hand was there, not at b
                    or (not heard and clear and (now < 0.6 or p >= 0.4) and abs(t - b) <= 0.35 and max(new) <= 0.6 and sum(new) <= sum(was) + 0.05)
                    or (not heard and clear and now <= 0.15 and sum(new) < sum(was) - 0.3)):        # a sound there, none at b
                if best is None or sum(new) < best[0]:
                    best = sum(new), t
        if best:
            t = round(best[1], 3)
            moved.append((b, t))
            g[k] = {**q, "t": t}
    return ({**c, "pops": g} if moved else c), moved


def split_last(c: dict, look: Look) -> tuple[dict, float | None]:
    """A rally's last two hits with a missing one between them: the last was then the other team's. Returns (clip, its time)."""
    g = c["pops"]
    if len(g) < 3 or not g[-1].get("side") or g[-1]["side"] == g[-2].get("side") or g[-1]["t"] - g[-2]["t"] < 0.6:
        return c, None
    a, b, seen, at = g[-2]["t"], g[-1]["t"], None, None
    for t, p, _ in sorted(look.touches(g[:-1], b + 1.0), key=lambda m: -m[1]):
        if p >= 0.5 and a + 0.3 < t < b - 0.25:  # a hand, and the ball's path breaks there
            seen = seen or _seen(*look.ball(a, b))
            f, far = look.flight(seen, a, t), look.flight(seen, a, t + 0.3)
            if f and far and _breaks(f, far) and _near(look.from_team(f, a, t, g[-1]["side"])):
                at = t
                break
    if at is None and b - a >= 1.2:  # no one flight explains the ball, two that meet at a clear sound do
        seen = seen or _seen(*look.ball(a, b))
        if _cost(look.flight(seen, a, b)) >= ONE_PART:
            fits = []
            for r in look.rows:
                if a + 0.35 < r[0] < b - 0.35 and r[2] >= 12 and r[1] - look.usual >= -6:
                    x, y = look.flight(seen, a, float(r[0])), look.flight(seen, float(r[0]), b)
                    if x and y and max(x["cost"], y["cost"]) < TWO_PARTS:
                        fits.append((x["cost"] + y["cost"], float(r[0])))
            at = min(fits)[1] if fits else None
    if at is None:
        return c, None
    side = g[-1]["side"]
    return {**c, "pops": g[:-1] + [{"t": round(at, 3), "db": -60.0, "rise": 0.0, "silent": True, "side": side},
                                   {**g[-1], "side": _other(side)}], "sure": True}, round(at, 3)


def _breaks(f: dict, far: dict) -> bool:
    return f["cost"] < 0.6 and far["cost"] > 1.2 and far["cost"] > BREAKS * f["cost"]


def _back(seen: list[tuple], t: float) -> bool:
    """Whether the ball goes back the other way across the picture at sound time t, both ways at 150 pixels a second or more."""
    t, v = t - SOUND_LAG, []
    for a, b in ((t - 0.5, t - 0.2), (t, t + 0.3)):
        z = np.array([q for q in seen if a <= q[0] <= b])
        if len(z) < 6:
            return False
        v.append(np.polyfit(z[:, 0] - t, z[:, 1], 1)[0])
    return bool(v[0] * v[1] < 0 and min(abs(v[0]), abs(v[1])) >= 150)


def _near(off: float | None) -> bool:
    return off is not None and -6.0 <= off <= 4.5


def over(c: dict, look: Look, tail_sec: float) -> tuple[dict, list[float]]:
    """Takes out the hits after the point was over. Returns (clip, their times); such a clip gets "over": True."""
    g, cut = c["pops"], None
    for k in range(2, len(g)):
        a, b, side, last = g[k - 1]["t"], g[k]["t"], g[k].get("side"), k == len(g) - 1
        if not side or g[k - 1].get("side") == side or not last and b - a < 1.2:  # a long ball takes longer to reach
            continue
        path, t0 = look.ball(a, b)
        seen, far = _seen(path, t0), side == "B"
        out = lambda x, y: max(-x, x - 20, y - 44 if far else -y)
        down = [(t + SOUND_LAG - b, *xy) for t, *xy in bounces(path, t0, look.H)
                if a + 0.3 < t + SOUND_LAG < b - 0.15 and (xy[1] > 22) == far]
        if down or last:
            f = look.flight(seen, a, b)
            land = f["bounce"] if f and f["bounce"] else None
            if down and land and f["cost"] < 2 and out(*down[0][1:]) >= 0.5 and out(*land[1:]) >= 2.0:
                cut = k  # it had landed out, well before this hit: seen and by its flight
            elif last and down and land and f["cost"] < 5 and down[0][0] <= -0.8 and abs(a + land[0] / 60 - b - down[0][0]) < 0.1:
                cut = k  # so long after its bounce it had bounced again
            elif last and (_long(seen, a, b, look.H) if not far else False):
                cut = k
            elif last and look.sound(b)[0] < HEARD:
                ms = look.touches(g[:k], b + 1.0)
                if ms and max((p for t, p, _ in ms if abs(t - b) < 0.13), default=0.0) < (0.7 if look.sound(b)[0] < 8 else 0.5):
                    cut = k  # no clear sound, and no clear sign of a hand
        if cut:
            new = {**c, "pops": g[:cut], "tEnd": round(a + tail_sec, 2), "over": True}
            if cut == 2:
                new["played"] = True  # a return was hit: not a serve fault
            return new, [q["t"] for q in g[cut:]]
    return c, []


def _long(seen: list[tuple], a: float, b: float, H) -> bool:
    """Whether the ball came down behind the near baseline well before the hit at b: still falling fast in the picture when
    its place there, as if on the ground, was past the line. In the air it reads farther from the camera, never nearer."""
    down, low = [], None
    z = [v for v in seen if a - SOUND_LAG < v[0] < b - SOUND_LAG]
    for u, v in zip(z, z[1:]):
        if (v[2] - u[2]) / max(v[0] - u[0], 1e-3) > 300:
            down.append(v)
        else:
            low = low or (down[-1] if len(down) >= 6 else None)
            down = []
    low = low or (down[-1] if len(down) >= 6 else None)
    return low is not None and low[0] + SOUND_LAG <= b - 0.12 and to_court(H, low[1], low[2])[1] <= -1.2


def answers(c: dict, following: dict | None, look: Look, tail_sec: float, skip: list[float]) -> tuple[dict, list[float]]:
    """Adds last touches where the ball's path breaks at a player, up to two in a row. Returns (clip, their times)."""
    new = []
    while len(c["pops"]) >= 2 and c["pops"][-1].get("side") and not c.get("over") and len(new) < 2:
        g, at = c["pops"], None
        b, seen = g[-1]["t"], None
        for t, p, on in sorted(look.touches(g, following["pops"][0]["t"] if following else None, True), key=lambda m: -m[1]):
            sure, likely = p >= 0.65 and on >= -0.5, p >= 0.4 and on >= 0.25
            maybe = p >= 0.1 and on >= 0.2 and look.sound(t)[0] >= HEARD  # then the ball has to go back the way it came
            if not (sure or likely or maybe) or any(abs(t - s) <= 0.15 for s in skip):
                continue
            seen = seen or _seen(*look.ball(b, b + 3.5))
            f, far = look.flight(seen, b, t), look.flight(seen, b, t + 0.3)
            if not f or not far:
                continue
            lost = sure and f["cost"] >= 5 and far["cost"] > BREAKS * f["cost"] and look.sound(t)[0] >= 15 and look.sound(t)[1] >= 0
            if lost or (sure or likely or _back(seen, t)) and _breaks(f, far) and _near(look.from_team(f, b, t, _other(g[-1]["side"]))):
                at = round(t, 3)  # lost: the ball was out of sight, then came back from a clear paddle sound
                break
        if at is None:
            break
        new.append(at)
        c = {**c, "pops": g + [{"t": at, "db": -60.0, "rise": 0.0, "silent": True, "side": _other(g[-1]["side"])}], "tEnd": round(at + tail_sec, 2), **({"sure": True} if lost else {})}
    return c, new


def before(clips: list[dict], look: Look, tail_sec: float) -> tuple[list[dict], list[float], list[float], list[float]]:
    """The steps before touch.flown_by and touch.add_last. Returns (clips, new times of moved hits, times put in, times taken out)."""
    out, moved, put, cut = [], [], [], []
    for c in clips:
        c, m = at_hand(c, look)
        c, t = split_last(c, look)
        c, z = over(c, look, tail_sec)
        moved, put, cut = moved + [n for _, n in m], put + ([t] if t else []), cut + z
        out.append(c)
    return out, moved, put, cut


def last(clips: list[dict], look: Look, tail_sec: float, skip: list[float], new: list[float]) -> tuple[list[dict], list[float], list[float]]:
    """The steps after them: the same look at the touches just added (new), then answers for every rally. Returns (clips, the
    times of all added touches that stay, the times taken out)."""
    out, new, gone = [], list(new), []
    for c, d in zip(clips, clips[1:] + [None]):
        t = c["pops"][-1]["t"]
        if t in new:
            c, m = at_hand(c, look, len(c["pops"]) - 1)
            c, z = over(c, look, tail_sec)
            new, gone = [n for n in new if n != t] + ([] if z else [c["pops"][-1]["t"]]), gone + z
        c, ts = answers(c, d, look, tail_sec, skip)
        out.append(c)
        new += ts
    return out, sorted(new), gone
