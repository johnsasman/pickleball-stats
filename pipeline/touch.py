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
from .flight import bounces
from .hits import chances, wrists
from .serve import _load
from .track import SOUND_LAG, ball_path, scale

AFTER = 3.0        # seconds after the last hit to look at
SURE = 0.6         # add the touch when the check is this sure
STILL_ON = -0.1    # and the point looked still on (playing.py) up to at most this long before it
NEAR = 0.09        # seconds between a moment and its quiet sound
LOUD = -9.0        # dB from the usual paddle sound: louder ones count as this loud, so soft and hard hits look alike
SLOTS = ("A:left", "A:right", "B:left", "B:right")
GONE = -9.0        # an input that can't be read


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
        if len(g) >= 2 and g[-1].get("side"):  # a serve on its own is a fault
            ms = [m for m in after(c, d, pops, rows, frames, H, body, check) if m[2] >= STILL_ON
                  and all(abs(m[0] + SOUND_LAG - s) > 0.15 for s in skip)]
            p = chances(model, np.array([m[1] for m in ms]))[:, 0] if ms else np.zeros(1)
            if p.max() > SURE:
                t = round(ms[int(p.argmax())][0] + SOUND_LAG, 3)
                new.append(t)
                c = {**c, "pops": g + [{"t": t, "db": -60.0, "rise": 0.0, "silent": True, "side": "B" if g[-1]["side"] == "A" else "A"}],
                     "tEnd": round(t + tail_sec, 2)}
        out.append(c)
    return out, new
