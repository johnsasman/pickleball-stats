"""A rally's last touch when its sound was too soft to count (Dec 30 2026).

The loser often gets a paddle on the last ball: a soft block, or a swing straight into the ground. Those touches make a
sound, but below the loudness cut that keeps the next court's sounds out. After each rally's last hit this looks for the
moment the ball reaches a hand on the other side: how close, how the ball turns there, whether it bounced first, and any
quiet sound. The check (models/touch_check.json, tools/train_touch.py) learned from the hits in the middle of rallies
what the next touch looks like, and from finished rallies what is not one.
"""
from __future__ import annotations

import numpy as np

from . import playing
from .flight import bounces, fit
from .hits import chances, wrists
from .serve import _load
from .track import SOUND_LAG, ball_path, scale

AFTER = 3.0        # seconds after the last hit to look at
SURE, UNHEARD = 0.6, 0.7  # add the touch when the check is this sure; surer where no sound is as sharp as SHARP (rise, dB)
SHARP = 8.0
STILL_ON = 0.1     # and the point still looked on (playing.py) for this long after it: the 5 touches it added later than
                   # that in the 8 marked games (Jan 1 2027) were the ball going dead, not hits
NEAR = 0.09        # seconds between a moment and its quiet sound
LOUD = -9.0        # dB from the usual paddle sound: louder ones count as this loud, so soft and hard hits look alike
SLOTS = ("A:left", "A:right", "B:left", "B:right")
TWICE = 1.0        # the same team can't hit again this soon (1 of 179 gaps in John's tags is shorter)
UNSEEN = 1.5       # the same, when the ball is at nobody's hand at either sound
NO_REPLY = 0.15    # below this chance a sound is not the other team's hit
GONE = -9.0        # an input that can't be read
ON = 0.4           # flown_by: seconds after the last hit the ball has to fly on
ON_SEEN = 15       # spots of the ball needed in them (of 24)
ONE_PATH = 1.0     # one flight through the hit fits this well (flight.fit cost), and a touch there is unlikely (NO_REPLY)
SAME_PATH = 0.4    # fits this well: nobody hit it, whoever was near
SOON, SOON_SEEN, SOON_PATH = 0.25, 10, 0.1  # the same for a shorter stretch, where the ball bounces or is hidden soon after
SHORT, PAST = 12.0, 4.5  # feet along the court: a ball still this far in front of the hitting team's nearest player, or this far
                   # behind, can't be hit (at real hits it reads about 5 ft in front)
FITS, LOOSE = 4.0, 5.0  # as long as its path fits this well, or this well and no hand was at it
NET, NET_TOP, REACH = 2.0, 3.0, 7.0  # feet: the ball is on the net when its path has it this close to it and this low, and the nearest
                   # player of the hitting team this far from it
STAYS, CREEPS = 1.5, 5.0  # and it then stays this close to the net (feet) and hardly moves (feet per second)


def players(pose: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Both wrists (step, slot, hand, xy) and the height (step, slot) of the players 10 times a second (timeline.pose_scan)."""
    W, tall = np.full((len(pose), 4, 2, 2), np.nan), np.full((len(pose), 4), np.nan)
    for i, who in enumerate(pose):
        for z, s in enumerate(SLOTS):
            v = (who or {}).get(s)
            if v:
                tall[i, z] = v[2]
                for k in (0, 1):
                    if v[8 + 2 * k] > 0:
                        W[i, z, k] = v[8 + 2 * k], v[9 + 2 * k]
    return W, tall


def _reach(W, tall, t: float, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Per slot: how far the ball at (x, y) is from the nearer wrist, and how fast that wrist moves, in player heights."""
    d, v, i = np.full(4, np.nan), np.full(4, np.nan), int(t * 10)
    if i < 1 or i + 2 >= len(W):
        return d, v
    f = t * 10 - i
    at = (1 - f) * W[i] + f * W[i + 1]
    at = np.where(np.isfinite(at), at, np.where(np.isfinite(W[i]), W[i], W[i + 1]))
    for z in range(4):
        h = tall[i:i + 2, z][np.isfinite(tall[i:i + 2, z])]
        far = np.hypot(at[z, :, 0] - x, at[z, :, 1] - y) / h.mean() if len(h) else np.full(2, np.nan)
        if np.isfinite(far).any():
            k = int(np.nanargmin(far))
            d[z], v[z] = far[k], np.hypot(*(W[i + 1, z, k] - W[i - 1, z, k])) / .2 / h.mean()
    return d, v


def _quiet(rows: np.ndarray, usual: float, t: float) -> list[float]:
    """The clearest sound at video time t: loudness against the usual paddle sound, fading, sharpness, distance in time."""
    z = rows[np.searchsorted(rows[:, 0], t + SOUND_LAG - NEAR):np.searchsorted(rows[:, 0], t + SOUND_LAG + NEAR)] if len(rows) else rows
    if not len(z):
        return [-60.0, 0.0, -40.0, 1.0]
    b = z[int(np.argmax(z[:, 1]))]
    return [min(b[1] - usual, LOUD), b[2], b[3] - b[1], abs(b[0] - SOUND_LAG - t)]


def moments(path: dict, t0: float, H, W, tall, rows: np.ndarray, usual: float, last: float, near: bool, stop: float) -> list[tuple]:
    """[(video time, the check's inputs)] of the moments after the last hit (sound time) when the ball turns or comes
    closest to a hand on the other side. near: the last hit was from the camera side."""
    ks = sorted(path)
    kk = np.arange(ks[0], ks[-1] + 1)
    n, tt, a = len(kk), t0 + kk / 60, last - SOUND_LAG
    x, y = (np.interp(kk, ks, [path[k][i] for k in ks]) for i in (0, 1))
    seen = np.array([bool(path[k][2]) if k in path else False for k in kk])
    sc, up = scale(y), 1 if near else -1
    other, own = ([2, 3], [0, 1]) if near else ([0, 1], [2, 3])
    D, S = np.full((n, 4), np.nan), np.full((n, 4), np.nan)
    for i in np.flatnonzero((tt > a - 0.4) & (tt < stop + 0.6)):
        D[i], S[i] = _reach(W, tall, tt[i], x[i], y[i])
    do, dm = (np.where(np.isfinite(D[:, c]), D[:, c], 9.0).min(1) for c in (other, own))
    before, after = np.zeros((n, 2)), np.zeros((n, 2))
    i = np.arange(8, n - 8)
    before[i] = np.c_[x[i] - x[i - 7], y[i] - y[i - 7]] / 7 / sc[i, None]
    after[i] = np.c_[x[i + 7] - x[i], y[i + 7] - y[i]] / 7 / sc[i, None]
    turn = np.hypot(*(after - before).T)
    c = np.c_[x, y, np.ones(n)] @ np.asarray(H, float).T
    deep = np.clip(c[:, 1] / c[:, 2], -20, 80)
    B = [b[0] for b in bounces(path, t0, H)]
    T = [i for i in range(9, n - 9) if a + 0.25 < tt[i] < stop - SOUND_LAG]
    at = sorted({i for i in T if turn[i] >= turn[max(0, i - 8):i + 9].max() - 1e-9 and turn[i] > 1.2}
                | {i for i in T if do[i] <= do[max(0, i - 8):i + 9].min() + 1e-9 and do[i] < 0.8})
    out, kept = [], []
    for i in at:
        if any(i - j < 5 and turn[j] >= turn[i] for j in kept):
            continue
        kept.append(i)
        t, z = tt[i], slice(max(0, i - 5), i + 6)
        who = other[int(np.argmin(np.where(np.isfinite(D[i, other]), D[i, other], 9)))]
        fast = S[z, who][np.isfinite(S[z, who])]
        down = [b for b in B if a + 0.15 < b < t - 0.05]
        row = [t - a, do[z].min(), do[i], dm[z].min(), turn[z].max(), turn[i], np.hypot(*before[i]), np.hypot(*after[i]),
               before[i, 0], before[i, 1] * up, after[i, 1] * up, np.sign(before[i, 0] * after[i, 0]),
               fast.max() if len(fast) else -1.0, len(down), t - down[-1] if down else 9.0, (deep[i] - 22) * up, seen[z].mean(),
               (deep[min(n - 1, i + 30)] - deep[i]) * up, do[max(0, i - 20):i + 1].max() - do[i], do[i:i + 21].max() - do[i],
               float(near), turn[max(0, i - 60):i].max(), np.ptp(deep[z]), *_quiet(rows, usual, t)]
        out.append((float(t), [float(v) if np.isfinite(v) else GONE for v in row]))
    return out


def after(clip: dict, following: dict | None, pops: list[dict], rows: np.ndarray, frames, H, body: tuple, check: dict | None) -> list[tuple]:
    """[(video time, inputs, seconds the point still looked on)] after a rally's last hit; [] when the ball was not followed.
    frames(a, b) gives the ball detector's frames of a stretch; body = players(...)."""
    g = clip["pops"]
    last, first = g[-1]["t"], g[-3:][0]["t"]
    stop = min(last + AFTER, following["pops"][0]["t"] - 0.4 if following else 1e9)
    fr = frames(first - 0.8, stop + 1.7)
    path, t0 = ball_path(fr, H, [q["t"] for q in pops], first - 0.7, stop + 1.5, wrists(pops)) if len(fr) >= 20 else ({}, 0)
    if len(path) < 40:
        return []
    usual = float(np.median([q["db"] for q in pops]))
    ms = moments(path, t0, H, *body, rows, usual, last, g[-1].get("side") == "A", stop)
    end = playing.end(*playing.alive(check, path, t0, H, last - 0.5, stop)) if check else None
    return [(t, x, 0.0 if end is None else end - t) for t, x in ms]


def one_hit(clips: list[dict], pops: list[dict], sounds: list, frames, H, pose: list[dict], model: dict) -> tuple[list[dict], list[float]]:
    """Two hits by the same team with hardly any time between them, in the middle of a rally, are one hit and a bounce or
    another court's sound: keeps the one where the ball is at a hand (or, if neither is, the one that sits best between
    the other team's hits). A sound that could be the other team's hit stays. Returns (clips, the times taken out)."""
    rows = np.array(sorted(r[:4] for r in sounds), float).reshape(-1, 4)
    body, out, gone = players(pose), [], []

    def chance(before: list[dict], q: dict) -> float:
        ms = after({"pops": before}, {"pops": [{"t": q["t"] + 1.0}]}, pops, rows, frames, H, body, None)
        ms = [m[1] for m in ms if abs(m[0] + SOUND_LAG - q["t"]) <= 0.12]
        return float(chances(model, np.array(ms))[:, 0].max()) if ms else 0.0

    for c in clips:
        g, k = list(c["pops"]), 1
        while k < len(g) - 1:  # never the last hit: that is the rally's end
            a, b = g[k - 1], g[k]
            gap = b["t"] - a["t"]
            if not a.get("side") or a["side"] != b.get("side") or gap >= UNSEEN or chance(g[:k], b) >= NO_REPLY:
                k += 1
                continue
            pa, pb = (1.0, 0.0) if k == 1 else (chance(g[:k - 1], a), chance(g[:k - 1], b))  # the serve stays
            if max(pa, pb) < NO_REPLY:
                nxt = next((q["t"] for q in g[k + 1:] if q.get("side") != b["side"]), g[k + 1]["t"])
                mid = (g[k - 2]["t"] + nxt) / 2
                pa, pb = -abs(a["t"] - mid), -abs(b["t"] - mid)
            elif gap >= TWICE:
                k += 1
                continue
            gone.append(g.pop(k if pa >= pb else k - 1)["t"])
            k = max(1, k - 1)
        out.append({**c, "pops": g} if len(g) < len(c["pops"]) else c)
    return out, gone


def _from_team(p, who: list[dict | None], side: str) -> float | None:
    """Feet along the court from the nearest player of a side to the ball at p: negative in front of them, positive behind."""
    d = [(float(np.hypot(p[0] - v[0], p[1] - v[1])), float(p[1] - v[1])) for w in who for s, v in (w or {}).items() if v and s[0] == side]
    return min(d)[1] * (1 if side == "B" else -1) if d else None


def _dies_on_net(seen: list[tuple], t: float, cam: dict) -> bool:
    """Whether the ball stays at the net from video time t on, or isn't seen again just after. seen = [(time, x, y)]"""
    z = np.array([v[1:] for v in seen if t <= v[0] <= t + 0.45], float)
    if not len(z):
        return True

    def px(p):
        q = cam["R"] @ np.array(p, float) + cam["tv"]
        return np.array([cam["f"] * q[0] / q[2] + cam["cx"], cam["f"] * q[1] / q[2] + cam["cy"]])

    foot = np.linalg.norm(px([10, 22, 2]) - px([11, 22, 2]))
    net = np.array([px([x, 22, 1.5]) for x in np.arange(-3, 23.1, 0.5)])
    off = np.linalg.norm(z[:, None] - net[None], axis=2).min(1).max() / foot
    return bool(off < STAYS and np.linalg.norm(z[-1] - z[0]) / foot < CREEPS * 0.45)


def flown_by(clips: list[dict], pops: list[dict], sounds: list, frames, H, cam: dict, pose: list[dict], model: dict, check: dict | None,
             tail_sec: float, only: list[float] | None = None) -> tuple[list[dict], list[float]]:
    """Drops a rally's last "hit" that nobody can have made: a sound from another court or a bounce while the ball was in
    the air (John on IMG_4792 3:47). Either the ball flew straight on through it (one flight fits it from the hit before
    until after the sound) with no hand at it, or its flight was nowhere near the team at that moment: not yet over, or
    already past them. only: look at last hits at these times alone. Returns (clips, the times dropped).

    Jan 1 2027, 8 marked games: of about 800 hits in the middle of rallies (nearly all real) each sign calls under 1 in 100
    stray."""
    rows = np.array(sorted(r[:4] for r in sounds), float).reshape(-1, 4)
    body, reach, ts, out, gone = players(pose), wrists(pops), [q["t"] for q in pops], [], []
    for c in clips:
        g = c["pops"]
        if len(g) >= 3 and not c.get("sure") and (only is None or g[-1]["t"] in only):  # a serve and its return: see infer.dead_last
            a, b, side = g[-2]["t"], g[-1]["t"], g[-1].get("side")
            fr = frames(a - 1.5, b + 1.7)
            path, t0 = ball_path(fr, H, ts, a - 1.2, b + 1.5, reach) if len(fr) >= 20 else ({}, 0)
            seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2] and t0 + k / 60 >= a - 0.03]

            def flight(end: float) -> dict | None:
                z = [v for v in seen if v[0] <= end - SOUND_LAG]
                if len(z) < 9:
                    return None
                n = round((end - a) * 60) + 3
                try:
                    return fit(np.clip([round((v[0] - a + SOUND_LAG) * 60) for v in z], 0, n - 1), [v[1:] for v in z], n, cam)
                except np.linalg.LinAlgError:
                    return None

            def through(on: float, need: int) -> float:
                if sum(b - 0.03 <= v[0] <= b + on - SOUND_LAG for v in seen) < need:
                    return np.inf
                f = flight(b + on)
                return f["cost"] if f else np.inf

            def no_hand() -> bool:
                ms = [m[1] for m in after({**c, "pops": g[:-1]}, None, pops, rows, frames, H, body, check) if abs(m[0] + SOUND_LAG - b) < 0.13]
                return not ms or chances(model, np.array(ms))[:, 0].max() < NO_REPLY

            f, off, net = flight(b), None, False
            if f and side:
                i = round((b - SOUND_LAG) * 10)
                p = f["path"][min(len(f["path"]) - 1, round((b - a) * 60))]
                off = _from_team(p, pose[max(0, i - 1):i + 2], side)
                net = off is not None and off < -REACH and abs(p[1] - 22) < NET and p[2] < NET_TOP and f["cost"] < FITS
                net = net and _dies_on_net(seen, b, cam)
            on = through(ON, ON_SEEN)
            short = off is not None and off < -SHORT and f["cost"] < LOOSE
            past = off is not None and off > PAST and f["cost"] < FITS
            if (net or on <= SAME_PATH or through(SOON, SOON_SEEN) <= SOON_PATH or short and f["cost"] < FITS or on <= ONE_PATH and past
                    or (on <= ONE_PATH or short or past) and no_hand()):
                gone.append(b)
                c = {**c, "pops": g[:-1], "tEnd": round(a + tail_sec, 2)}
                if len(g) == 3:  # the return went on in play: not one hit back after a serve fault
                    c["played"] = True
        out.append(c)
    return out, gone


def load_model() -> dict | None:
    return _load("touch_check.json")


def add_last(clips: list[dict], pops: list[dict], sounds: list, frames, H, pose: list[dict], model: dict, check: dict | None,
             tail_sec: float, skip: list[float] = ()) -> tuple[list[dict], list[float]]:
    """Adds each rally's soft last touch. sounds: every sound, quiet ones too (strays.read); skip: sounds already found to
    be strays. Returns (clips, the times added)."""
    rows = np.array(sorted(r[:4] for r in sounds if all(abs(r[0] - s) > 0.02 for s in skip)), float).reshape(-1, 4)
    body, out, new = players(pose), [], []
    for c, d in zip(clips, clips[1:] + [None]):
        g = c["pops"]
        if len(g) >= 2 and g[-1].get("side") and not c.get("over"):  # a serve on its own is a fault; over: see finish.py
            ms = [m for m in after(c, d, pops, rows, frames, H, body, check) if m[2] >= STILL_ON
                  and all(abs(m[0] + SOUND_LAG - s) > 0.15 for s in skip)]
            p = chances(model, np.array([m[1] for m in ms]))[:, 0] if ms else np.zeros(1)
            heard = [bool(len(rows)) and rows[np.abs(rows[:, 0] - m[0] - SOUND_LAG) < 0.1, 2].max(initial=-1) >= SHARP for m in ms]
            if p.max() > (SURE if heard and heard[int(p.argmax())] else UNHEARD):
                t = round(ms[int(p.argmax())][0] + SOUND_LAG, 3)
                new.append(t)
                c = {**c, "pops": g + [{"t": t, "db": -60.0, "rise": 0.0, "silent": True, "side": "B" if g[-1]["side"] == "A" else "A"}],
                     "tEnd": round(t + tail_sec, 2)}
        out.append(c)
    return out, new
