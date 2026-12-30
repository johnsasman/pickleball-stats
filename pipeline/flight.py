"""Shots as 3D flights: height, bounce and landing spot from one camera (Dec 29 2026).

The court map gives the camera's position, and gravity plus air drag (a pickleball loses speed fast) leave one 3D flight,
with at most one bounce, that fits the ball's path between two hits. On John's marks (5 rallies of IMG_4792, settings
fixed beforehand, his hit times): bounce or volley right on 37 of 37 shots, landing spot 0.9 ft off (median).

extend() uses it where a rally was cut short: starting from the rally's last hits it follows the ball for as long as
each stretch is one clean flight to the other side that the next moment (a sound, or the ball turning back) sends back.
"""
from __future__ import annotations

import bisect
from functools import lru_cache

import numpy as np

from .hits import wrists
from .track import SOUND_LAG, ball_path

DRAG = 0.0136        # per foot
DT = 1 / 60
BOUNCE_COST = 5.0    # a bounce has to improve the fit by this much
NONE = 999           # "no bounce" frame number
FIT = 1.0            # a flight between two hits fits when its cost per frame is under this ...
FIT_LAST = 2.0       # ... and the (shorter) flight after the last hit when under this
SEEN = 0.5           # share of the flight's frames where the ball was really seen
REACH = 8.0          # seconds followed after a rally's last hit
TAIL = 3             # the rally's last hits the chain may start from
MIN_SHOT, MAX_SHOT = 0.35, 2.6
TURN_FT = 5.0        # the ball coming back this far along the court is a turn


def camera(H, w: int, h: int) -> dict | None:
    """The camera (focal length, rotation, position) that explains the court map H (picture to court feet)."""
    import cv2
    Hi = np.linalg.inv(np.asarray(H, float))
    W = np.array([[x, y, 0] for x in (0, 10, 20) for y in (0, 15, 29, 44)], float)
    q = np.c_[W[:, :2], np.ones(len(W))] @ Hi.T
    if not (np.all(q[:, 2] > 0) or np.all(q[:, 2] < 0)):
        return None
    im, best = q[:, :2] / q[:, 2:], None
    for f in np.arange(0.36, 0.79, 0.005) * w:
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        ok, r, t = cv2.solvePnP(W, im, K, None)
        if not ok:
            continue
        e = float(np.sqrt(np.mean((cv2.projectPoints(W, r, t, K, None)[0][:, 0] - im) ** 2)))
        if best is None or e < best[0]:
            best = (e, f, r, t)
    if best is None or best[0] > 8:
        return None
    return {"f": float(best[1]), "R": cv2.Rodrigues(best[2])[0], "tv": best[3][:, 0], "cx": w / 2, "cy": h / 2}


def fly(q, tb, n: int):
    """Ball positions (len(q), n, 3) for each row of q (start, speed, share of speed kept up and along at the bounce)."""
    out = np.empty((len(q), n, 3))
    p, v = q[:, :3].copy(), q[:, 3:6].copy()
    h = DT / 2
    for i in range(n):
        out[:, i] = p
        b = tb == i
        if b.any():
            v[b] = np.c_[v[b, 0] * q[b, 7], v[b, 1] * q[b, 7], np.abs(v[b, 2]) * q[b, 6]]
        for _ in range(2):
            a = -DRAG * np.sqrt((v * v).sum(1, keepdims=True)) * v
            a[:, 2] -= 32.2
            p = p + v * h + a * h * h / 2
            v = v + a * h
    return out


def _errors(q, tb, n, k, xy, w, cam):
    P = fly(q, tb, n)
    r = np.arange(len(q))
    Q = P[r[:, None], k] @ cam["R"].T + cam["tv"]
    z = np.where(np.abs(Q[..., 2]) < 1, 1, Q[..., 2])
    uv = np.stack([cam["f"] * Q[..., 0] / z + cam["cx"], cam["f"] * Q[..., 1] / z + cam["cy"]], -1)
    e = np.clip((uv - xy) / 2, -500, 500) * w[..., None]
    zb = P[r, np.minimum(tb, n - 1), 2]
    prior = np.c_[np.minimum(q[:, 2], 0) * 3 + np.maximum(q[:, 2] - 8, 0) * 3, np.maximum(np.abs(q[:, 0] - 10) - 14, 0),
                  np.where(tb < n, (zb - 0.12) * 15, np.minimum(P[:, :, 2].min(1), 0) * 10), (q[:, 6] - 0.65) / 0.08, (q[:, 7] - 0.65) / 0.15]
    return np.c_[e.reshape(len(q), -1), prior]


def _solve(q, tb, n, k, xy, w, cam, steps):
    """Many least-squares fits at once (Levenberg-Marquardt, outliers counted softly)."""
    cost = lambda e: (np.sqrt(1 + e ** 2) - 1).sum(1)
    B, lam, st = len(q), np.full(len(q), 1e-2), np.array([.05, .05, .05, .2, .2, .2, .01, .01])
    e = _errors(q, tb, n, k, xy, w, cam)
    c = cost(e)
    for _ in range(steps):
        Q = np.repeat(q[:, None], 8, 1) + np.eye(8)[None] * st
        E = _errors(Q.reshape(-1, 8), np.repeat(tb, 8), n, np.repeat(k, 8, 0), np.repeat(xy, 8, 0), np.repeat(w, 8, 0), cam)
        J = (E.reshape(B, 8, -1) - e[:, None]) / st[None, :, None]
        wt = 1 / np.sqrt(1 + e ** 2)
        A = np.einsum("bik,bjk,bk->bij", J, J, wt)
        g = np.einsum("bik,bk,bk->bi", J, e, wt)
        A = A + np.einsum("bi,ij->bij", np.einsum("bii->bi", A) * lam[:, None] + 1e-6, np.eye(8))
        q2 = q - np.clip(np.linalg.solve(A, g[..., None])[..., 0], -30, 30)
        q2[:, 6:] = np.clip(q2[:, 6:], 0.3, 1)
        e2 = _errors(q2, tb, n, k, xy, w, cam)
        c2 = cost(e2)
        ok = c2 < c
        q[ok], e[ok], c[ok] = q2[ok], e2[ok], c2[ok]
        lam = np.where(ok, lam * 0.3, np.minimum(lam * 6, 1e4))
    return q, c


def fit(k, xy, n: int, cam: dict, step: int = 8) -> dict:
    """The flight through picture spots xy at frames k (0 = the hit) of a shot n frames long:
    {"cost" per spot, "path" (n, 3) in court feet, "speed" along the court at the hit, "bounce": (frame, x, y) or None}."""
    k, xy = np.asarray(k, int), np.asarray(xy, float)
    d = cam["R"].T @ np.array([(xy[0, 0] - cam["cx"]) / cam["f"], (xy[0, 1] - cam["cy"]) / cam["f"], 1.0])
    o = -cam["R"].T @ cam["tv"]
    x0 = float(np.clip(o[0] + (3 - o[2]) / d[2] * d[0], 0, 20))
    guess = ((40, -35, 8), (46, -55, 4), (30, -30, 3), (42, -22, 20)) if xy[0, 1] < xy[-1, 1] else ((2, 35, 8), (-1, 55, 4), (14, 30, 3), (2, 22, 20))
    T = [NONE] + list(range(6, n - 2, step))
    q = np.array([[x0, y, 3, 0, v, u, .65, .65] for _ in T for y, v, u in guess], float)
    tb = np.array([t for t in T for _ in guess])
    s = np.unique(np.linspace(0, len(k) - 1, 30).astype(int)) if len(k) > 30 else np.arange(len(k))
    data = lambda B: (np.repeat(k[s][None], B, 0), np.repeat(xy[s][None], B, 0), np.full((B, len(s)), np.sqrt(len(k) / len(s))))
    q, c = _solve(q, tb, n, *data(len(q)), cam, 10)
    air, land = np.where(tb == NONE)[0], np.where(tb != NONE)[0]
    Q, t2 = [q[air[c[air].argmin()]]], [NONE]
    for j in land[np.argsort(c[land])[:4]]:  # try the bounce a frame or two either side
        for o_ in (-2, -1, 0, 1, 2):
            Q.append(q[j])
            t2.append(int(np.clip(tb[j] + o_, 3, n - 2)))
    Q, t2 = np.array(Q), np.array(t2)
    Q, c = _solve(Q, t2, n, *data(len(Q)), cam, 12)
    j = 1 + int(c[1:].argmin()) if len(Q) > 1 else 0
    if j and not c[j] + BOUNCE_COST < c[0]:
        j = 0
    P = fly(Q[j:j + 1], t2[j:j + 1], n)[0]
    return {"cost": float(c[j] + (BOUNCE_COST if j else 0)) / len(k), "path": P, "speed": float(Q[j][4]),
            "bounce": (int(t2[j]), float(P[t2[j], 0]), float(P[t2[j], 1])) if j else None}


def turns(path: dict, t0: float, H, a: float, b: float) -> list[float]:
    """Moments between a and b when the followed ball turns back along the court."""
    K = np.array(sorted(path))
    if len(K) < 40:
        return []
    c = np.array([[*path[k][:2], 1] for k in K], float) @ np.asarray(H, float).T
    full = np.arange(K[0], K[-1] + 1)
    y = np.interp(full, K, np.clip(c[:, 1] / c[:, 2], -15, 75))
    y = np.convolve(np.pad(y, 2, "edge"), np.ones(5) / 5, "valid")
    found = []
    for z in (y, -y):
        for i in range(6, len(z) - 6):
            if z[i] < z[max(0, i - 9):i + 10].max() - 1e-9:
                continue
            d = min(z[i] - z[max(0, i - 36):i].min(), z[i] - z[i + 1:i + 37].min())
            if d >= TURN_FT:
                found.append((d, t0 + full[i] / 60))
    out = []
    for _, t in sorted(found, reverse=True):
        if a <= t <= b and all(abs(t - u) > 0.2 for u in out):
            out.append(float(t))
    return out


def chain(tail: list[float], after: list[float], seen: list[tuple], cam: dict) -> list[tuple] | None:
    """tail: the times of a rally's last hits; after: later moments that may be hits; seen: [(time, x, y)] of the ball
    (all sound times but seen's, which are video times). [(time, "A"|"B"), ...] from one of the tail's hits to the last
    hit found, or None when nothing after the tail holds up."""
    ts, nt, at = tail + after, len(tail), [z[0] for z in seen]
    end = lambda s, y: y < 24 if s == 0 else y > 20

    def flight(a, b):
        s = seen[bisect.bisect_left(at, a - SOUND_LAG + 0.03):bisect.bisect_right(at, b - SOUND_LAG - 0.02)]
        if len(s) < 10 or len(s) < SEEN * (b - a) * 60:
            return None
        n = round((b - a) * 60) + 3
        k = np.array([round((z[0] - a + SOUND_LAG) * 60) for z in s])
        try:
            return fit(np.clip(k, 0, n - 1), [z[1:] for z in s], n, cam)
        except np.linalg.LinAlgError:
            return None

    links, open_ = {}, set(range(nt))
    for i in range(len(ts)):
        if i not in open_:
            continue
        for j in range(max(i + 1, nt), len(ts)):
            if not MIN_SHOT < ts[j] - ts[i] < MAX_SHOT:
                continue
            f = flight(ts[i], ts[j])
            if f is None or f["cost"] > FIT:
                continue
            s, p, q = int(f["speed"] <= 0), f["path"][0], f["path"][round((ts[j] - ts[i]) * 60)]
            if end(s, p[1]) and (q[1] > 21 if s == 0 else q[1] < 23) and -8 < q[0] < 28 and -1 < q[2] < 11:
                links[i, j] = (s, f["cost"])
                open_.add(j)

    @lru_cache(None)
    def sent_back(i, s):
        for w in (0.7, 1.1):
            f = flight(ts[i], ts[i] + w)
            if f and f["cost"] <= FIT_LAST and (f["speed"] > 0) == (s == 0) and abs(f["speed"]) > 8 and end(s, f["path"][0][1]):
                return True
        return False

    @lru_cache(None)
    def best(i, s):  # (last hit's time, -cost), the hits from i on, when side s hits i
        b = ((ts[i], 0.0), ((i, s),)) if i < nt or sent_back(i, s) else None
        for (a, j), (side, cost) in links.items():
            z = best(j, 1 - s) if a == i and side == s else None
            if z:
                w = ((z[0][0], z[0][1] - cost), ((i, s),) + z[1])
                if b is None or w[0] > b[0]:
                    b = w
        return b

    z = [z for i in range(nt) for s in (0, 1) if (z := best(i, s)) and z[1][-1][0] >= nt]
    return [(ts[i], "AB"[s]) for i, s in max(z, key=lambda v: v[0])[1]] if z else None


def extend(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict, rp) -> tuple[list[dict], int, int]:
    """Rallies that go on after their last hit get the later hits. Returns (clips, rallies extended, hits added)."""
    ps = sorted(pops, key=lambda q: q["t"])
    ts, by, reach, ft = [q["t"] for q in ps], {q["t"]: q for q in ps}, wrists(ps), [f["t"] for f in frames]
    out, n_r, n_h = [], 0, 0
    for i, c in enumerate(clips):
        g = c["pops"]
        last = g[-1]["t"]
        stop = min(last + REACH, clips[i + 1]["pops"][0]["t"] - 0.4 if i + 1 < len(clips) else float("inf"))
        w = frames[bisect.bisect_left(ft, last - 3.3):bisect.bisect_right(ft, stop + 1.6)]
        found = None
        if len(w) > 20:
            path, t0 = ball_path(w, H, ts, last - 3, min(stop + 1.5, w[-1]["t"]), reach)
            snd = [t for t in ts if last + 0.3 < t < stop]
            trn = [round(t + SOUND_LAG, 3) for t in turns(path, t0, H, last + 0.2, stop - SOUND_LAG)]
            after = sorted(snd + [t for t in trn if all(abs(t - s) > 0.15 for s in snd)])
            if after:
                found = chain([q["t"] for q in g[-TAIL:]], after, [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]], cam)
        if not found:
            out.append(c)
            continue
        old = {q["t"]: q for q in g}
        new = [q for q in g if q["t"] < found[0][0]]
        for t, side in found:
            new.append({**(old.get(t) or by.get(t) or {"t": t, "db": -60.0, "rise": 0.0, "silent": True}), "side": side})
        n_r += 1
        n_h += sum(q["t"] > last for q in new)
        out.append({**c, "pops": new, "tEnd": round(new[-1]["t"] + rp.tail_sec, 2)})
    return out, n_r, n_h
