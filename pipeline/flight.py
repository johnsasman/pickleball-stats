"""Shots as 3D flights: height, bounce and landing spot from one camera (Dec 29 2026).

The court map gives the camera's position, and gravity plus air drag (a pickleball loses speed fast) leave one 3D flight,
with at most one bounce, that fits the ball's path between two hits. On John's marks (5 rallies of IMG_4792, settings
fixed beforehand, his hit times): bounce or volley right on 37 of 37 shots, landing spot 0.9 ft off (median).

extend() uses it where a rally was cut short: starting from the rally's last hits it follows the ball for as long as
each stretch is one clean flight to the other side that the next moment (a sound, or the ball turning back) sends back.
It never goes past the moment the ball is dead (dead(): it bounced twice, or lies at the net), and drops the hits a
rally has after one: players hitting the ball back once the point is over. Where the ball's movement says the point was
still on long after the last hit found (playing.py), flights that fit badly or were not seen may carry it on too.
"""
from __future__ import annotations

import bisect
from functools import lru_cache

import numpy as np

from . import playing
from .court import NET_Y, to_court
from .hits import MISSING, chances, features, wrists
from .serve import _load
from .track import SOUND_LAG, ball_path, scale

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
BROKEN = 5.0         # a flight between two hits that fits worse than this means a hit is missing or wrong there ...
REPAIRED = 1.5       # ... and hits put in its place need flights that all fit better than this
OUT, OUT_SEEN = 0.8, 2.0  # feet outside the lines: the ball's flight and its seen bounce both this far, or the bounce alone
# choose(): what a rally's hits cost, learned from John's marks of Jan 1 2027 (each game held out in the tests)
SUSPECT = 3.84       # a flight that fits worse than this has the rally's hits chosen again
LIKELY = (0.08, 0.02)  # a new moment needs this chance of a hit; chances count as at least the second number
LOOKS, LOOKS_SILENT = 0.55, 0.21  # weight of the hit checks (log odds), for sounds and for silent moments
NEW_HIT, NEW_SILENT, KEPT = 0.34, 1.83, 0.14  # a new hit costs this, a silent one that much more; a hit already found gains this
FLIGHT, FLIGHT_POW, FLIGHT_MAX = 0.41, 1.84, 4.93  # a flight costs FLIGHT * log1p(how badly it fits) ** FLIGHT_POW, at most this
UNSEEN_FLIGHT, LONG, WRONG_WAY = 1.11, 2.65, 1.79  # a flight that was not seen, each second of one past 2 s, one the wrong way
OTHER_END = 2.94     # another first or last hit than the one found
BACK_TO_BACK = 0.33  # seconds between two hits, at least

BEND = 4.0           # a turn in the picture this sharp (pixels a frame, for a player's size nearby) is a moment to check
UNSEEN = 2.0         # two hits in a row by one side, for a hit between them that was missed, need this much more
PLAYED_ON = 3.0      # seconds the ball has to be in play after the last hit found to look for more hits without sound
UNFIT = 1.5          # a flight that fits badly, or was not seen, needs this much more evidence
BACK = 1.4           # seconds between two hits of one side that leave room for a hit by the other
ONE_FLIGHT, TWO_FLIGHTS = 3.0, 1.6  # one flight between them fits worse than this, and two add up to less (log1p of the costs)
SILENT = 0.7         # a hit nobody heard needs this much more evidence
STEP = 8.0           # seconds of video looked at after a rally's last hit (4 finds fewer hits)
LEAD = 1.2           # and this much more, to see the ball leave the last moment
LOOK = 3.0           # seconds looked at first: when the ball dies in them, the rest is not read
LIE_FRAMES, LIE_PX, LIE_FT = 30, 2.0, 10.0  # a ball lying at the net: this long, this slow (pixels a frame), this close
GONE = 0.4           # a flight that is through the ground again this long (seconds) before the next hit bounced twice
DOWN_UP = 4.0        # a bounce turns the ball from down to up in the picture this sharply (pixels a frame, near side)
HEARD = (0, 1, 2, 3, 4, 23, 24, 25)  # features() inputs that need a sound (loudness and the players' pose then)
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


def fly(q, tb, n: int, drag: float = DRAG):
    """Ball positions (len(q), n, 3) for each row of q (start, speed, share of speed kept up and along at the bounce)."""
    out = np.empty((n, 3, len(q)))
    p, v = q[:, :3].T.copy(), q[:, 3:6].T.copy()  # one row per axis: this loop is where most of the time goes, so it
    a, d, sq, speed = np.empty_like(p), np.empty_like(p), np.empty_like(p), np.empty(len(q))  # writes into these
    lands = {}
    for r, i in enumerate(tb):
        lands.setdefault(int(i), []).append(r)
    h = DT / 2
    for i in range(n):
        out[i] = p
        if i in lands:
            b = lands[i]
            v[:, b] = v[0, b] * q[b, 7], v[1, b] * q[b, 7], np.abs(v[2, b]) * q[b, 6]
        for _ in range(2):
            np.multiply(v, v, out=sq)
            np.add(sq[0], sq[1], out=speed)
            np.add(speed, sq[2], out=speed)
            np.sqrt(speed, out=speed)
            np.multiply(speed, -drag, out=speed)
            np.multiply(speed, v, out=a)
            a[2] -= 32.2
            np.multiply(v, h, out=d)
            p += d
            np.multiply(a, h, out=a)  # the speed gained
            np.multiply(a, h, out=d)
            d /= 2
            p += d
            v += a
    return out.transpose(2, 0, 1)


def _errors(q, tb, n, k, xy, w, cam, ends=None):
    P = fly(q, tb, n, cam.get("drag", DRAG))
    r = np.arange(len(q))
    Q = P[r[:, None], k] @ cam["R"].T + cam["tv"]
    z = np.where(np.abs(Q[..., 2]) < 1, 1, Q[..., 2])
    uv = np.stack([cam["f"] * Q[..., 0] / z + cam["cx"], cam["f"] * Q[..., 1] / z + cam["cy"]], -1)
    e = np.clip((uv - xy) / 2, -500, 500) * w[..., None]
    zb = P[r, np.minimum(tb, n - 1), 2]
    prior = np.c_[np.minimum(q[:, 2], 0) * 3 + np.maximum(q[:, 2] - 8, 0) * 3, np.maximum(np.abs(q[:, 0] - 10) - 14, 0),
                  np.where(tb < n, (zb - 0.12) * 15, np.minimum(P[:, :, 2].min(1), 0) * 10), (q[:, 6] - 0.65) / 0.08, (q[:, 7] - 0.65) / 0.15]
    if ends:
        prior = np.c_[prior, _held(q, tb, n, P, *ends)]
    return np.c_[e.reshape(len(q), -1), prior]


def _held(q, tb, n, P, start, end):
    """How far each flight is from starting and ending where the hitters stood: (x, y, give in x, give in y) or None."""
    out = []
    if start:
        x, y, gx, gy = start
        own = (NET_Y - P[np.arange(len(q)), np.minimum(tb, n - 1), 1]) * (1 if y < NET_Y else -1)
        out += [(q[:, 0] - x) / gx, (q[:, 1] - y) / gy, np.where(tb < n, np.maximum(own, 0), 0)]  # no bounce on one's own side
    if end:
        x, y, gx, gy = end
        z = P[:, max(n - 3, 0)]
        out += [(z[:, 0] - x) / gx, (z[:, 1] - y) / gy, np.maximum(z[:, 2] - 8, 0) * 2]
    return np.stack(out, 1) if out else np.empty((len(q), 0))


def _solve(q, tb, n, k, xy, w, cam, steps, ends=None):
    """Many least-squares fits at once (Levenberg-Marquardt, outliers counted softly)."""
    cost = lambda e: (np.sqrt(1 + e ** 2) - 1).sum(1)
    B, lam, st = len(q), np.full(len(q), 1e-2), np.array([.05, .05, .05, .2, .2, .2, .01, .01])
    e = _errors(q, tb, n, k, xy, w, cam, ends)
    c = cost(e)
    for _ in range(steps):
        Q = np.repeat(q[:, None], 8, 1) + np.eye(8)[None] * st
        E = _errors(Q.reshape(-1, 8), np.repeat(tb, 8), n, np.repeat(k, 8, 0), np.repeat(xy, 8, 0), np.repeat(w, 8, 0), cam, ends)
        J = (E.reshape(B, 8, -1) - e[:, None]) / st[None, :, None]
        wt = 1 / np.sqrt(1 + e ** 2)
        A = np.einsum("bik,bjk,bk->bij", J, J, wt)
        g = np.einsum("bik,bk,bk->bi", J, e, wt)
        A = A + np.einsum("bi,ij->bij", np.einsum("bii->bi", A) * lam[:, None] + 1e-6, np.eye(8))
        q2 = q - np.clip(np.linalg.solve(A, g[..., None])[..., 0], -30, 30)
        q2[:, 6:] = np.clip(q2[:, 6:], 0.3, 1)
        e2 = _errors(q2, tb, n, k, xy, w, cam, ends)
        c2 = cost(e2)
        ok = c2 < c
        q[ok], e[ok], c[ok] = q2[ok], e2[ok], c2[ok]
        lam = np.where(ok, lam * 0.3, np.minimum(lam * 6, 1e4))
    return q, c


def fit(k, xy, n: int, cam: dict, step: int = 8, ends: tuple | None = None) -> dict:
    """The flight through picture spots xy at frames k (0 = the hit) of a shot n frames long:
    {"cost" per spot, "path" (n, 3) in court feet, "speed" along the court at the hit, "bounce": (frame, x, y) or None}.
    ends: where the hitter and the next hitter stood (_held), when known. cam["drag"], when there, replaces DRAG."""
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
    q, c = _solve(q, tb, n, *data(len(q)), cam, 10, ends)
    air, land = np.where(tb == NONE)[0], np.where(tb != NONE)[0]
    Q, t2 = [q[air[c[air].argmin()]]], [NONE]
    for j in land[np.argsort(c[land])[:4]]:  # try the bounce a frame or two either side
        for o_ in (-2, -1, 0, 1, 2):
            Q.append(q[j])
            t2.append(int(np.clip(tb[j] + o_, 3, n - 2)))
    Q, t2 = np.array(Q), np.array(t2)
    Q, c = _solve(Q, t2, n, *data(len(Q)), cam, 12, ends)
    j = 1 + int(c[1:].argmin()) if len(Q) > 1 else 0
    if j and not c[j] + BOUNCE_COST < c[0]:
        j = 0
    P = fly(Q[j:j + 1], t2[j:j + 1], n, cam.get("drag", DRAG))[0]
    return {"cost": float(c[j] + (BOUNCE_COST if j else 0)) / len(k), "path": P, "speed": float(Q[j][4]),
            "bounce": (int(t2[j]), float(P[t2[j], 0]), float(P[t2[j], 1])) if j else None}


def twice(f: dict) -> bool:
    """Whether a flight up to the next hit (from fit()) must have bounced a second time well before it, seen or not:
    after its bounce it comes down through the ground GONE seconds or more before the end."""
    if not f["bounce"]:
        return False
    z = f["path"][f["bounce"][0] + 4:, 2]
    return bool((z < 0).any()) and len(z) - int(np.argmax(z < 0)) - 4 >= GONE * 60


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
            if f is None or f["cost"] > FIT or twice(f):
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


def along(path: dict, t0: float, H, ts: list[float]) -> list[list[float]]:
    """How far the ball travels along the court before and after each moment (sound times), over 0.2, 0.4 and 0.67 s:
    15 inputs of the goes-on check. The last of each five is above 0 for a turn at the far side, below for the near side."""
    K = np.array(sorted(path))
    c = np.array([[*path[k][:2], 1] for k in K], float) @ np.asarray(H, float).T
    y = np.clip(c[:, 1] / c[:, 2], -15, 75)
    out = []
    for t in ts:
        i, x = (t - SOUND_LAG - t0) * 60, []
        for w in (12, 24, 40):
            A, B, C = y[(K >= i - w) & (K <= i - 1)], y[(K >= i + 1) & (K <= i + w)], y[abs(K - i) <= 3]
            if len(A) > 3 and len(B) > 3:
                m = C.mean() if len(C) else (A[-1] + B[0]) / 2
                x += [m - A.min(), A.max() - m, m - B.min(), B.max() - m, min(m - A.min(), m - B.min()) - min(A.max() - m, B.max() - m)]
            else:
                x += [MISSING] * 5
        out.append([float(v) for v in x])
    return out


def bends(path: dict, t0: float, a: float, b: float) -> list[float]:
    """Moments between a and b when the followed ball changes direction sharply in the picture."""
    found = []
    for i in sorted(path):
        if not a <= t0 + i / 60 <= b:
            continue
        A, B = [j for j in range(i - 10, i) if j in path], [j for j in range(i + 1, i + 11) if j in path]
        if len(A) < 6 or len(B) < 6:
            continue
        va, vb = (np.polyfit(z, [path[j][:2] for j in z], 1)[0] for z in (A, B))
        d = float(np.hypot(*(vb - va))) / float(scale(path[i][1]))
        if d > BEND:
            found.append((d, t0 + i / 60))
    out = []
    for _, t in sorted(found, reverse=True):
        if all(abs(t - u) > 0.25 for u in out):
            out.append(float(t))
    return out


def moments(sounds: list[dict], path: dict, t0: float, H, a: float, b: float) -> list[dict]:
    """The sounds given plus the silent moments between a and b (sound times) when the ball turns."""
    new = []
    for t in turns(path, t0, H, a - SOUND_LAG, b - SOUND_LAG) + bends(path, t0, a - SOUND_LAG, b - SOUND_LAG):
        t = round(t + SOUND_LAG, 3)
        if all(abs(t - q["t"]) > 0.15 for q in sounds) and all(abs(t - u) > 0.2 for u in new):
            new.append(t)
    return sorted(sounds + [{"t": t, "db": -60.0, "rise": 0.0, "silent": True} for t in new], key=lambda q: q["t"])


def inputs(ms: list[dict], path: dict, t0: float, H) -> tuple[list, list]:
    """(rows for the check of sounds, rows for the video-only check), one per moment."""
    snd = [q["t"] for q in ms if not q.get("silent")]
    ways, S, V = along(path, t0, H, [q["t"] for q in ms]), [], []
    for q, w in zip(ms, ways):
        x = [MISSING if v != v else float(v) for v in features(q, path, t0)]
        gap = [min([q["t"] - u for u in snd if u < q["t"] - .01], default=9.0), min([u - q["t"] for u in snd if u > q["t"] + .01], default=9.0)]
        S.append(x + w + gap)
        V.append([v for i, v in enumerate(x) if i not in HEARD] + w)
    return S, V


def bounces(path: dict, t0: float, H) -> list[tuple]:
    """[(video time, x, y)] in court feet where the followed ball bounces: it turns from down to up in the picture
    and keeps its way sideways."""
    seen, found = {k for k in path if path[k][2]}, []
    for i in range(min(seen, default=0) + 3, max(seen, default=0) - 2):
        A, B = [j for j in range(i - 7, i + 1) if j in seen], [j for j in range(i, i + 8) if j in seen]
        if len(A) < 4 or len(B) < 4:
            continue
        a, b = (np.polyfit(np.array(z) - i, [path[j][:2] for j in z], 1) for z in (A, B))  # [speed, place at i]
        z = float(scale(path[i][1] if i in path else path[A[-1]][1]))
        sharp = (a[0, 1] - b[0, 1]) / max(z, 0.3) ** 0.7
        if a[0, 1] > 0.3 and sharp > DOWN_UP and b[0, 1] < 0.35 * a[0, 1] and abs(b[0, 0] - a[0, 0]) < 0.6 * abs(a[0, 0]) + 1.5 * z + 0.4:
            found.append((float(sharp), i, (a[1] + b[1]) / 2))
    out = []
    for q in sorted(found, key=lambda q: -q[0]):
        if all(abs(q[1] - r[1]) > 9 for r in out):
            out.append(q)
    return sorted((t0 + i / 60, *map(float, to_court(H, *xy))) for _, i, xy in out)


def dead(path: dict, t0: float, H, lands: list[tuple], a: float, b: float) -> bool:
    """Whether the ball died between a and b (sound times of two hits, or a hit and any later moment): it bounced a
    second time further on, or it lay at the net for half a second. lands: bounces() of the path."""
    a, b = a - SOUND_LAG, b - SOUND_LAG
    B = [q for q in lands if a + 0.12 < q[0] < b - 0.1]
    for (t, x, y), (t2, x2, y2) in zip(B, B[1:]):
        side = 1 if y > 22 else -1
        if 0.2 < t2 - t < 1.3 and (y2 - 22) * side >= 0 and (y2 - y) * side > 0.5 and np.hypot(x2 - x, y2 - y) < 40 * (t2 - t):
            return True
    K = [k for k in sorted(path) if a + 0.05 < t0 + k / 60 < b - 0.05 and path[k][2]]
    if len(K) < 0.6 * LIE_FRAMES:
        return False
    at = {k: to_court(H, path[k][0], path[k][1]) for k in K}
    near = {k for k in K if abs(at[k][1] - 22) <= LIE_FT and -3 < at[k][0] < 23}
    for k in range(K[0], K[-1] - LIE_FRAMES + 1):
        w = [j for j in range(k, k + LIE_FRAMES + 1) if j in at]
        if len(w) >= 0.6 * LIE_FRAMES and near.issuperset(w):
            v = [np.hypot(path[j + 4][0] - path[j][0], path[j + 4][1] - path[j][1]) / 4 for j in w if j + 4 in at]
            if v and np.median(v) < LIE_PX:
                return True
    return False


def played_on(g: list[float], pops: list[dict], path: dict, t0: float, H, cam: dict, model: dict, check: dict, stop: float, died,
              lands: list[tuple], last: float) -> list[tuple] | None:
    """The hits of a rally whose ball was still in play PLAYED_ON seconds after its last hit found (last), however soft:
    [(time, side)], or None when the ball was not or no later hit makes sense."""
    ts, sure = playing.alive(check, path, t0, H, g[-TAIL:][0] - SOUND_LAG, stop - SOUND_LAG)
    to = playing.end(ts, sure)
    if to is None or to + SOUND_LAG - last < PLAYED_ON:
        return None
    total, at = np.r_[0, np.cumsum(sure)] * playing.STEP, np.r_[ts, ts[-1] + playing.STEP]
    upto = lambda t: float(np.interp(t - SOUND_LAG, at, total)) - max(t - SOUND_LAG - at[-1], 0)
    twice_down = [p[0] + SOUND_LAG for p, q in zip(lands, lands[1:]) if 0.2 < q[0] - p[0] < 1.3 and (p[2] > 22) == (q[2] > 22)]
    ends = {t: next(q[0] + SOUND_LAG for q in lands if q[0] + SOUND_LAG > t) for t in twice_down}  # two bounces on one side
    over = lru_cache(None)(lambda a, b: died(a, b) or any(a + 0.12 < p and q < b - 0.1 for p, q in ends.items()))
    more = on(g, pops, path, t0, H, cam, model, stop, over, lambda a, b: upto(b) - upto(a))
    return more if more and last + 0.3 < more[-1][0] <= to + SOUND_LAG else None


def load_model() -> dict | None:
    """Two checks, "sound" and "silent": the chances that a moment is not a hit, a near-side hit, a far-side hit."""
    return _load("goes_on_check.json")


def around(g: list[float], pops: list[dict], frames: list[dict], H, stop: float) -> tuple[dict, float] | None:
    """The ball's path from a rally's last hits g to second stop."""
    first = g[-TAIL:][0]
    w = [f for f in frames if first - 0.8 <= f["t"] <= stop + 1.6]
    if len(w) < 20:
        return None
    path, t0 = ball_path(w, H, [q["t"] for q in pops], first - 0.7, stop + 1.5, wrists(pops))
    return (path, t0) if len(path) >= 40 else None


def on(g: list[float], pops: list[dict], path: dict, t0: float, H, cam: dict, model: dict, stop: float, died,
       still=None) -> list[tuple] | None:
    """The hits after a rally's last one, up to second stop: the chain of flights that adds up best, weighing how well
    each flight fits and how much the moment it ends at looks like a hit by the other side. g: the rally's hits;
    died(a, b): whether the ball died between two moments; still(a, b): how much of the time between them the ball was
    still in play, for a rally that went on after the hits that fit. [(time, side)] or None."""
    last, first = g[-1], g[-TAIL:][0]
    ms = moments([q for q in pops if first - .001 <= q["t"] <= stop], path, t0, H, first, stop)
    S, V = inputs(ms, path, t0, H)
    own = {round(t, 3) for t in g}
    P = [chances(model["silent"], [v])[0] if q.get("silent") else chances(model["sound"], [s])[0] for q, s, v in zip(ms, S, V)]
    keep = [i for i, q in enumerate(ms) if round(q["t"], 3) in own or P[i][1:].sum() >= (0.15 if q.get("silent") else 0.12)]
    ts, P, silent = [ms[i]["t"] for i in keep], [P[i] for i in keep], [bool(ms[i].get("silent")) for i in keep]
    seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
    at = [z[0] for z in seen]

    @lru_cache(None)
    def flight(a, b):
        s = seen[bisect.bisect_left(at, a - 0.03):bisect.bisect_right(at, b - 0.08)]
        if len(s) < 9:
            return None
        n = round((b - a) * 60) + 3
        k = np.clip([round((z[0] - a + SOUND_LAG) * 60) for z in s], 0, n - 1)
        try:
            f = fit(k, [z[1:] for z in s], n, cam)
        except np.linalg.LinAlgError:
            return None
        return f["cost"], f["speed"], f["path"][0], f["path"][min(round((b - a) * 60), n - 1)], len(s) / ((b - a) * 60), twice(f)

    mine = [i for i, t in enumerate(ts) if round(t, 3) in own]
    if not mine:
        return None
    lean = 0.0  # which side hit the first of them, from the way the ball leaves each
    for n, i in enumerate(mine):
        f = flight(ts[i], ts[i] + 0.7)
        if f:
            lean += (1 if f[1] > 0 else -1) * (-1) ** n / (1 + f[0])

    @lru_cache(None)
    def best(i, s):
        b = (0.0, ())
        play = lambda j: still(ts[i], ts[j]) if still else 0.0
        looks = lambda j, e: float(np.log(max(P[j][1 + e], .03) / max(P[j][0], .03))) - (SILENT if silent[j] else 0)
        for j in range(i + 1, len(ts)):
            if ts[j] > last + 0.25 and MAX_SHOT / 2 <= ts[j] - ts[i] < MAX_SHOT + 1 and not silent[j] and looks(j, s) > 0:
                z = best(j, s)
                v = z[0] + looks(j, s) + play(j) - UNSEEN
                if v > b[0] and not died(ts[i], ts[j]):
                    b = (v, ((round((ts[i] + ts[j]) / 2, 3), 1 - s), (ts[j], s)) + z[1])
            if still and ts[j] > last + 0.25 and 0.3 < ts[j] - ts[i] < MAX_SHOT + 0.6:
                z = best(j, 1 - s)
                v = z[0] + looks(j, 1 - s) + play(j) - UNFIT
                if v > b[0] and not died(ts[i], ts[j]):
                    b = (v, ((ts[j], 1 - s),) + z[1])
            if ts[j] <= last + 0.25 or not 0.3 < ts[j] - ts[i] < MAX_SHOT:
                continue
            f = flight(ts[i], ts[j])
            if f is None:
                continue
            cost, speed, p, q, share, gone = f
            over = (p[1] < 24 and q[1] > 20) if speed > 0 else (p[1] > 20 and q[1] < 24)
            if (speed > 0) != (s == 0) or not over or cost > 3 or share < 0.35 or not -8 < q[0] < 28 or q[2] > 12 or gone or died(ts[i], ts[j]):
                continue
            z = best(j, 1 - s)
            v = z[0] + looks(j, 1 - s) + play(j) - float(np.log1p(cost))
            if v > b[0]:
                b = (v, ((ts[j], 1 - s),) + z[1])
        return b

    top, found = 0.0, None
    for n, i in enumerate(mine[::-1][:2]):  # from the last hit, or the one before if the last was not a hit
        for s in (0, 1):
            side = (0 if lean > 0 else 1) ^ ((len(mine) - 1 - n) % 2)
            v, c = best(i, s)
            v -= 1.5 * n + (0 if s == side else 2)
            if v > top:
                top, found = v, [(ts[i], "AB"[s])] + [(t, "AB"[e]) for t, e in c]
    return found


def extend(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict, rp, model: dict | None = None,
           look=None, check: dict | None = None) -> tuple[list[dict], int, int, int]:
    """Rallies that go on after their last hit get the later hits, and lose the hits after the ball died. look(a, b)
    returns the ball detector's frames of any stretch: what was not read yet after each rally is read, LOOK seconds and,
    unless the ball died in them, STEP seconds at a time for as long as it goes on. check: playing.py's model.
    Returns (clips, rallies extended, hits added, rallies cut back)."""
    ps = sorted(pops, key=lambda q: q["t"])
    frames = sorted(frames, key=lambda f: f["t"])
    out, n_r, n_h, n_cut = [], 0, 0, 0
    for i, c in enumerate(clips):
        g = list(c["pops"])
        ts, last = [q["t"] for q in g], g[-1]["t"]
        limit = min(last + REACH, clips[i + 1]["pops"][0]["t"] - 0.4 if i + 1 < len(clips) else float("inf"))
        stops = ([last + LOOK] if look else []) + [last + STEP if look else limit]
        to, found, over = ts[-TAIL:][0], None, None
        while stops:  # always from the rally's own last hits: the more video, the better the whole chain is judged
            stop = min(stops.pop(0), limit)
            if stop <= last and len(g) < 2:
                break
            stop = max(stop, last)
            if look:
                frames = _fill(frames, to - 0.1, stop + LEAD, look)
            to = stop
            way = around(ts, ps, frames, H, stop)
            died = lambda a, b: False
            if way:
                lands = bounces(*way, H)
                died = lru_cache(None)(lambda a, b, way=way, lands=lands: dead(*way, H, lands, a, b))
            tail = ts[-TAIL:]
            over = next((a for a, b in zip(tail, tail[1:]) if died(a, b)), None)
            if over is not None or stop <= last:
                break
            if stops and stop < limit and not died(last, stop):
                continue  # still in play: judge it with the longer stretch
            found = on(ts, ps, *way, H, cam, model, stop, died) if model and way else None
            strict = _after(g, ps, frames, H, cam, stop)
            if strict:
                n = next((k for k in range(len(strict) - 1) if died(strict[k][0], strict[k + 1][0])), len(strict) - 1)
                strict = strict[:n + 1]
                if not found or strict[-1][0] > found[-1][0]:
                    found = strict
            if not found or stop >= limit or found[-1][0] < stop - MAX_SHOT or died(last, stop):
                break
            stops = stops or [stop + STEP]
        if over is None and check and model and way and stop > last:
            found = played_on(ts, ps, *way, H, cam, model, check, stop, died, lands, max(last, found[-1][0] if found else last)) or found
        if over is not None:
            n_cut += 1
            new = [q for q in g if q["t"] <= over]
            out.append({**c, "pops": new, "tEnd": round(over + rp.tail_sec, 2)})
            continue
        new = g
        if found and found[-1][0] > last:
            have, by = {q["t"]: q for q in g}, {q["t"]: q for q in ps}
            new = [q for q in g if q["t"] < found[0][0]] + [
                {**(have.get(t) or by.get(t) or {"t": t, "db": -60.0, "rise": 0.0, "silent": True}), "side": s} for t, s in found]
        if new[-1]["t"] == last:
            out.append(c)
            continue
        n_r += 1
        n_h += sum(q["t"] > last for q in new)
        out.append({**c, "pops": new, "tEnd": round(new[-1]["t"] + rp.tail_sec, 2)})
    return out, n_r, n_h, n_cut


def between(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict, look=None) -> tuple[list[dict], int]:
    """Puts back hits in the middle of rallies that nobody heard. The same side cannot hit twice in a row, so where two
    hits by one side are BACK seconds or more apart, and no single flight explains the ball between them, but a flight
    over the net and one back do, the other side hit the ball where the two meet. Returns (clips, hits added)."""
    ps, frames = sorted(pops, key=lambda q: q["t"]), sorted(frames, key=lambda f: f["t"])
    out, n_h = [], 0
    for c in clips:
        g, new = c["pops"], []
        for i, (q, r) in enumerate(zip(g, g[1:])):
            a, b, s = q["t"], r["t"], q.get("side")
            if not s or s != r.get("side") or not BACK <= b - a <= 2 * MAX_SHOT:
                continue
            first = g[max(0, i - 1)]["t"]
            if look:
                frames = _fill(frames, first - 0.1, b + LEAD, look)
            w = [f for f in frames if first - 0.8 <= f["t"] <= b + 1.6]
            path, t0 = ball_path(w, H, [p["t"] for p in ps], first - 0.7, b + 1.5, wrists(ps)) if len(w) >= 20 else ({}, 0)
            seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]

            def flight(x, y):
                z = [v for v in seen if x - 0.03 <= v[0] <= y - 0.08]
                if len(z) < 9:
                    return None
                n = round((y - x) * 60) + 3
                try:
                    return fit(np.clip([round((v[0] - x + SOUND_LAG) * 60) for v in z], 0, n - 1), [v[1:] for v in z], n, cam)
                except np.linalg.LinAlgError:
                    return None

            one = flight(a, b)
            if one is None or one["cost"] <= ONE_FLIGHT:
                continue
            top, at, away = TWO_FLIGHTS, None, 1 if s == "A" else -1
            for t in np.arange(a + 0.4, b - 0.35, 0.1):
                over = flight(a, t)
                back = flight(t, b) if over and over["speed"] * away > 0 else None
                if back and back["speed"] * away < 0 and (over["path"][-3][1] - 22) * away > -2:
                    v = float(np.log1p(over["cost"]) + np.log1p(back["cost"]))
                    if v < top:
                        top, at = v, round(float(t), 3)
            if at:
                new.append({"t": at, "db": -60.0, "rise": 0.0, "silent": True, "side": "B" if s == "A" else "A"})
        n_h += len(new)
        out.append({**c, "pops": sorted(g + new, key=lambda q: q["t"])} if new else c)
    return out, n_h


def repair(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict, look=None) -> tuple[list[dict], int, int]:
    """Hits that were missed, or taken from the wrong sound, in the middle of rallies. Where no single flight explains
    the ball between two hits in a row, the hits between the ones around it are chosen again from the sounds there and
    the moments the ball turns, so that the sides take turns and every flight between them fits. Without such a chain
    the rally stays as it was; its first and last hits always stay. Returns (clips, hits added, hits moved)."""
    ps, frames = sorted(pops, key=lambda q: q["t"]), sorted(frames, key=lambda f: f["t"])
    reach, ts = wrists(ps), [q["t"] for q in ps]
    out, n_add, n_move = [], 0, 0
    for c in clips:
        g, tried = list(c["pops"]), set()
        if len(g) < 2 or any(q.get("side") not in ("A", "B") for q in g):
            out.append(c)
            continue
        first, last = g[0]["t"], g[-1]["t"]
        if look:
            frames = _fill(frames, first - 0.1, last + LEAD, look)
        w = [f for f in frames if first - 0.8 <= f["t"] <= last + 1.6]
        path, t0 = ball_path(w, H, ts, first - 0.7, last + 1.5, reach) if len(w) >= 20 else ({}, 0)
        seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
        fits = {}

        def leg(x, y):
            """(how badly one flight fits, its speed towards the far side) between hits at x and y; None = not seen."""
            if (x, y) not in fits:
                z, f = [v for v in seen if x - 0.03 <= v[0] <= y - 0.08], None
                if len(z) >= max(9, SEEN * 60 * (y - x)):
                    n = round((y - x) * 60) + 3
                    try:
                        f = fit(np.clip([round((v[0] - x + SOUND_LAG) * 60) for v in z], 0, n - 1), [v[1:] for v in z], n, cam)
                    except np.linalg.LinAlgError:
                        pass
                fits[x, y] = f and (f["cost"], f["speed"])
            return fits[x, y]

        def rechoose(a, b):
            """The best hits between two hits, or None."""
            have, x, y = {q["t"] for q in g}, a["t"], b["t"]
            m = [q for q in moments([q for q in ps if x < q["t"] < y and q["t"] not in have]
                                    + [q for q in g if x < q["t"] < y], path, t0, H, x, y) if x + MIN_SHOT <= q["t"] <= y - MIN_SHOT]
            m = [a] + m + [b]
            best = {(0, a["side"]): (0.0, None)}
            for j in range(1, len(m)):
                for i in range(j):
                    for s in "AB":  # the side that hit m[i]
                        gap = m[j]["t"] - m[i]["t"]
                        if (i, s) not in best or not MIN_SHOT <= gap <= MAX_SHOT:
                            continue
                        f = leg(m[i]["t"], m[j]["t"])
                        if not f or f[0] > REPAIRED or f[1] * (1 if s == "A" else -1) <= 0:
                            continue
                        new = 0 if m[j]["t"] in have else SILENT if m[j].get("silent") else SILENT / 2
                        z, o = best[i, s][0] + float(np.log1p(f[0])) + new, "B" if s == "A" else "A"
                        if (j, o) not in best or z < best[j, o][0]:
                            best[j, o] = (z, (i, s))
            at, hits = (len(m) - 1, b["side"]), []
            if at not in best:
                return None
            at = best[at][1]
            while at and at[0]:
                hits.append({**m[at[0]], "side": at[1]})
                at = best[at][1]
            return hits[::-1]

        k = 0
        while k + 1 < len(g):
            a, b = g[k], g[k + 1]
            k += 1
            f = leg(a["t"], b["t"]) if b["t"] - a["t"] >= 2 * MIN_SHOT and (a["t"], b["t"]) not in tried else None
            tried.add((a["t"], b["t"]))
            if not f or f[0] <= BROKEN:
                continue
            for i, j in ((k - 1, k), (k - 2, k), (k - 1, k + 1)):  # between them, or one of the two is wrong as well
                if i < 0 or j >= len(g):
                    continue
                new = rechoose(g[i], g[j])
                if new:
                    was = g[i + 1:j]
                    n_add += max(0, len(new) - len(was))
                    n_move += sum(all(q["t"] != r["t"] for r in new) for q in was)
                    g[i + 1:j] = new
                    k = max(0, i)
                    break
        out.append({**c, "pops": g} if [q["t"] for q in g] != [q["t"] for q in c["pops"]] else c)
    return out, n_add, n_move


def already_dead(clips: list[dict], ts: list[float], frames, H, cam: dict, reach: dict) -> int:
    """Marks clip["obs"]["dead"] = {"miss": where the shot before went out, or None} when the ball was already dead at the
    rally's last hit: it had landed out, or bounced twice. People often play such a ball anyway. The scoring drops that hit
    when its team won the point (infer.dead_last). ts: all sound times; frames(a, b) gives the detector's frames."""
    n = 0
    for c in clips:
        g = c["pops"]
        if len(g) < 2 or c.get("sure"):  # sure: the ball was out of sight and came back from a clear hit (finish.py)
            continue
        a, b = g[-2]["t"], g[-1]["t"]
        path, t0 = ball_path(frames(a - 1.5, b + 1.7), H, ts, a - 1.2, b + 1.5, reach)
        z = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]
        z = [v for v in z if a - 0.03 <= v[0] <= b - 0.08]
        if len(z) < 9:
            continue
        m = round((b - a) * 60) + 3
        try:
            f = fit(np.clip([round((v[0] - a + SOUND_LAG) * 60) for v in z], 0, m - 1), [v[1:] for v in z], m, cam)
        except np.linalg.LinAlgError:
            continue
        side = g[-2].get("side")
        if side not in ("A", "B"):
            continue
        far = side == "A"  # where the shot before went
        outside = lambda x, y: max(-x, x - 20, y - 44 if far else -y)
        seen = [q for q in bounces(path, t0, H) if a + 0.3 < q[0] + SOUND_LAG < b + 0.05 and (q[2] > NET_Y) == far][:1]
        down = f["bounce"][1:] if f["bounce"] and f["cost"] < 4 else None
        out = bool(seen) and outside(*seen[0][1:]) >= (OUT if down else OUT_SEEN) and (not down or outside(*down) >= OUT)
        if out or twice(f):
            x = seen[0][1] if out else 10
            miss = None if not out else "long" if 0 <= x <= 20 else "wide_left" if (x < 0) == far else "wide_right"
            c.setdefault("obs", {})["dead"] = {"miss": miss}
            n += 1
    return n


def choose(clips: list[dict], pops: list[dict], frames: list[dict], H, cam: dict, model: dict, look=None) -> tuple[list[dict], int, int]:
    """All the hits of a rally chosen together, where the ones found don't add up: a flight between two of them that
    fits badly or goes the wrong way, or one side hitting twice in a row. Every sound and every turn of the ball is a
    possible hit; the sides take turns, and the cheapest chain wins, counting how much each moment looks like a hit by
    that side (model: load_model()) and how well one flight explains the ball between each two. Returns (clips, hits
    added, hits taken out)."""
    ps, frames = sorted(pops, key=lambda q: q["t"]), sorted(frames, key=lambda f: f["t"])
    reach, ts = wrists(ps), [q["t"] for q in ps]
    out, n_add, n_out = [], 0, 0
    for c in clips:
        g = list(c["pops"])
        first, last = g[0]["t"], g[-1]["t"]
        if look:
            frames = _fill(frames, first - 1.2, last + 2.6, look)
        w = [f for f in frames if first - 1.2 <= f["t"] <= last + 2.6]
        path, t0 = ball_path(w, H, ts, first - 0.7, last + 1.5, reach) if len(w) >= 20 else ({}, 0)
        new = _chain_of(g, ps, path, t0, H, cam, model) if len(g) > 1 and len(path) >= 20 else None
        if not new:
            out.append(c)
            continue
        was, now = {q["t"] for q in g}, {q["t"] for q in new}
        n_add += len(now - was)
        n_out += len(was - now)
        out.append({**c, "pops": new})
    return out, n_add, n_out


def _chain_of(g: list[dict], ps: list[dict], path: dict, t0: float, H, cam: dict, model: dict) -> list[dict] | None:
    """choose() for one rally's hits g: the hits it should have, or None when g adds up."""
    seen = [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]]

    @lru_cache(None)
    def leg(x, y):
        """(how badly one flight fits, its speed towards the far side, share of it seen, whether it bounced twice)"""
        z = [v for v in seen if x - 0.03 <= v[0] <= y - 0.08]
        share, n = len(z) / max(60 * (y - x), 1), round((y - x) * 60) + 3
        if len(z) < 9:
            return None
        try:
            f = fit(np.clip([round((v[0] - x + SOUND_LAG) * 60) for v in z], 0, n - 1), [v[1:] for v in z], n, cam)
        except np.linalg.LinAlgError:
            return None
        return f["cost"], f["speed"], share, twice(f)

    def odd(a, b):
        if a.get("side") not in ("A", "B") or a["side"] == b.get("side"):
            return True
        f = leg(a["t"], b["t"]) if BACK_TO_BACK <= b["t"] - a["t"] <= 2.9 else None
        return bool(f) and (f[0] > SUSPECT or ((f[1] > 0) != (a["side"] == "A") and f[2] >= SEEN))

    if not any(odd(a, b) for a, b in zip(g, g[1:])):
        return None
    first, last, have = g[0]["t"], g[-1]["t"], {q["t"]: q for q in g}
    lo, hi = first - 0.45, last + 0.8
    ms, silent = g + [q for q in ps if lo <= q["t"] <= hi and all(abs(q["t"] - t) > 0.002 for t in have)], []
    for t in turns(path, t0, H, lo, hi) + bends(path, t0, lo, hi):
        t = round(t + SOUND_LAG, 3)
        if all(abs(t - q["t"]) > 0.07 for q in ms) and all(abs(t - u) > 0.12 for u in silent):
            silent.append(t)
    ms = sorted(ms + [{"t": t, "db": -60.0, "rise": 0.0, "silent": True} for t in silent], key=lambda q: q["t"])
    S, V = inputs(ms, path, t0, H)
    P = [chances(model["silent"], [v])[0] if q.get("silent") else chances(model["sound"], [s])[0] for q, s, v in zip(ms, S, V)]
    ms = [(q, np.log(np.clip(p, LIKELY[1], 1))) for q, p in zip(ms, P) if q["t"] in have or p[1:].sum() >= LIKELY[0]]

    def hit(j, s):
        q, p = ms[j]
        cost = -(LOOKS_SILENT if q.get("silent") else LOOKS) * float(p[1 + s] - p[0])
        return cost + (-KEPT if q["t"] in have else NEW_HIT + (NEW_SILENT if q.get("silent") else 0))

    def flight(i, j, s):
        x, y = ms[i][0]["t"], ms[j][0]["t"]
        f = leg(x, y)
        if f is None:
            return UNSEEN_FLIGHT + LONG * max(0, y - x - 2)
        cost = min(FLIGHT * float(np.log1p(f[0])) ** FLIGHT_POW, FLIGHT_MAX)
        if f[2] < SEEN:
            cost = max(cost, UNSEEN_FLIGHT * (1 - f[2]))
        if (f[1] > 0) != (s == 0):
            return FLIGHT_MAX if cost > 1.2 else WRONG_WAY
        return cost + f[3]

    best = {}
    for j, (q, _) in enumerate(ms):
        for s in (0, 1):
            own, way = hit(j, s), None
            if q["t"] <= first + 0.45:
                way = own + OTHER_END * (q["t"] != first), None
            before = [(best[i, 1 - s][0], i) for i in range(j)
                      if (i, 1 - s) in best and BACK_TO_BACK <= q["t"] - ms[i][0]["t"] <= 2.9]
            for cost, i in sorted(before):
                if way and cost + own >= way[0]:
                    break  # a flight never costs less than nothing
                v = cost + flight(i, j, 1 - s) + own
                if way is None or v < way[0]:
                    way = v, (i, 1 - s)
            if way:
                best[j, s] = way
    ends = [(v[0] + OTHER_END * (ms[j][0]["t"] != last), (j, s)) for (j, s), v in best.items() if ms[j][0]["t"] >= last - 1]
    at, hits = min(ends)[1] if ends else None, []
    while at:
        hits.append({**ms[at[0]][0], "side": "AB"[at[1]]})
        at = best[at][1]
    return hits[::-1] if len(hits) > 1 else None


def _fill(frames: list[dict], a: float, b: float, look) -> list[dict]:
    """frames plus the ones between a and b that were not read yet."""
    ft = [f["t"] for f in frames]
    at = [a] + ft[bisect.bisect_left(ft, a):bisect.bisect_right(ft, b)] + [b]
    new = []
    for x, y in zip(at, at[1:]):
        if y - x > 0.1:
            new += [f for f in look(x + 0.005, y - 0.005) if x + 0.004 < f["t"] < y - 0.004]
    return sorted(frames + new, key=lambda f: f["t"]) if new else frames


def _after(g: list[dict], ps: list[dict], frames: list[dict], H, cam: dict, stop: float) -> list[tuple] | None:
    """The stricter rule on the flights alone: chain() from a rally's last hits g."""
    last, ts, ft = g[-1]["t"], [q["t"] for q in ps], [f["t"] for f in frames]
    w = frames[bisect.bisect_left(ft, last - 3.3):bisect.bisect_right(ft, stop + 1.6)]
    if len(w) <= 20:
        return None
    path, t0 = ball_path(w, H, ts, last - 3, min(stop + 1.5, w[-1]["t"]), wrists(ps))
    snd = [t for t in ts if last + 0.3 < t < stop]
    trn = [round(t + SOUND_LAG, 3) for t in turns(path, t0, H, last + 0.2, stop - SOUND_LAG)]
    after = sorted(snd + [t for t in trn if all(abs(t - s) > 0.15 for s in snd)])
    return chain([q["t"] for q in g[-TAIL:]], after, [(t0 + k / 60, v[0], v[1]) for k, v in sorted(path.items()) if v[2]], cam) if after else None
