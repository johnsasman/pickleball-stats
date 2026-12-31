"""Shots that clip the top of the net and go over (Dec 31 2026).

A clipped ball turns and slows down where the camera sees the net's tape. That alone also happens at bounces and hits
seen past the net, so the flight has to agree: from the hitter's hand to that moment it fits a ball that is at the net
then, and one clean flight does not explain the whole shot. The cut-offs were set on the 15 clips John judged (8 net
cords, 7 not), so finding all 8 is a start, not a measured result.

read() marks the shots that touched the tape, obs["shots"][k]["tape"]. Whether the ball made it over is known only once
the rally is scored: infer.build_rally sets "netCord" on the marked shots that were played on, won the point
or went out.
"""
from __future__ import annotations

import numpy as np

from .court import NET_Y
from .flight import DRAG, fit
from .shottype import _spot
from .track import SOUND_LAG, ball_path, scale

LOW, HIGH = 2.45, 3.25  # feet up in the net's plane: the tape is at 2.8 to 3
WIDE = 1.5              # feet outside the sidelines the net still reaches
TURN = 8.0              # change of speed at the tape, pixels a frame over track.scale
SLOWER = 0.95           # the ball keeps less than this share of its speed
SPAN = 8                # frames either side the speeds are read from
FROM_HIT, TO_NEXT = 0.13, 0.14  # seconds from the hit and to the next one, whose own turns would look the same
BACK = 8.0              # a ball coming down the picture this fast is on its way back to the near side, not leaving it
AT_NET = 12.0           # pixels: how closely the ball so far follows a flight from the hitter to the net
UNFIT = 0.85            # one flight over the whole shot fits no better than this (cost per frame)
LAST, LAST_FIT = 1.6, 0.75  # seconds looked at after a rally's last hit, and used for its flight
HAND = (0.0, 1.5, 3.0)  # feet in front of the hitter's feet the ball may have been hit


def in_net_plane(cam: dict, x: float, y: float, along: float = NET_Y) -> np.ndarray | None:
    """The point (feet) where the line of sight through picture spot (x, y) crosses the upright plane at `along`."""
    R, t = np.asarray(cam["R"]), np.asarray(cam["tv"])
    d, o = R.T @ np.array([(x - cam["cx"]) / cam["f"], (y - cam["cy"]) / cam["f"], 1.0]), -R.T @ t
    s = (along - o[1]) / d[1]
    return o + s * d if s > 0 else None


def _turn(path: dict, i: int) -> tuple | None:
    """The ball's speed just before and just after frame i (pixels a second, over the size of things there)."""
    out = []
    for ks in (range(i - SPAN, i + 1), range(i, i + SPAN + 1)):
        ks = [k for k in ks if k in path and path[k][2]]
        if len(ks) < 5:
            return None
        out.append(np.polyfit(np.array(ks) - i, [path[k][:2] for k in ks], 2)[1] / max(float(scale(path[i][1])), 0.3))
    return tuple(out)


def _reaches(path: dict, a: int, i: int, spot: tuple, tape: np.ndarray, cam: dict) -> bool:
    """Whether the ball from the hitter (frame a) to frame i follows a flight that ends at the tape."""
    ks = [k for k in range(a + 2, i - 1) if k in path and path[k][2]]
    if len(ks) < 3:
        return False
    T, t = (i - a) / 60, (np.array(ks) - a) / 60
    seen = np.array([path[k][:2] for k in ks], float)
    way = 1 if spot[1] < NET_Y else -1
    for reach in HAND:
        start = in_net_plane(cam, *path[a][:2], along=spot[1] + way * reach)
        if start is None:
            continue
        k = DRAG * np.linalg.norm(tape - start) / T
        P = start + (tape - start) * ((1 - np.exp(-k * t)) / (1 - np.exp(-k * T)))[:, None]
        P[:, 2] += 16.1 * t * (T - t)
        Q = P @ np.asarray(cam["R"]).T + np.asarray(cam["tv"])
        uv = np.c_[cam["f"] * Q[:, 0] / Q[:, 2] + cam["cx"], cam["f"] * Q[:, 1] / Q[:, 2] + cam["cy"]]
        if np.median(np.hypot(*(uv - seen).T)) < AT_NET:
            return True
    return False


def clips_tape(path: dict, a: int, b: int, last: bool, spot: tuple, cam: dict) -> bool:
    """Whether the shot hit at frame a from spot, up to the next hit at frame b, touched the net's tape."""
    start = next((a + d for d in (1, 0, 2, -1, 3, -2, 4) if a + d in path and path[a + d][2]), None)
    if start is None:
        return False
    bends = []
    for i in range(a + 4, b - 3):
        tape = in_net_plane(cam, *path[i][:2]) if i in path else None
        if tape is not None and LOW - 0.15 < tape[2] < HIGH + 0.75 and -WIDE < tape[0] < 20 + WIDE:
            v = _turn(path, i)
            if v is not None:
                bends.append((float(np.hypot(*(v[1] - v[0]))), i, tape, float(np.hypot(*v[1])) < SLOWER * float(np.hypot(*v[0]))))
    done = []
    for w, i, tape, slower in sorted(bends, key=lambda q: -q[0]):  # the sharpest moment of each turn is where it happened
        if w < TURN:
            break
        if any(abs(i - j) <= 7 for j in done):
            continue
        done.append(i)
        if not slower or not LOW < tape[2] < HIGH or i - a < FROM_HIT * 60 or (not last and b - i < TO_NEXT * 60):
            continue
        if spot[1] < NET_Y and _turn(path, i)[0][1] > BACK:
            continue
        if _reaches(path, start, i, spot, tape, cam):
            end = min(b, a + round(LAST_FIT * 60)) if last else b - 2
            ks = [k for k in range(a + 2, end + 1) if k in path and path[k][2]]
            if len(ks) < 5:
                return False
            try:
                return fit(np.array(ks) - a, [path[k][:2] for k in ks], end - a + 3, cam, ends=(spot, None))["cost"] >= UNFIT
            except np.linalg.LinAlgError:
                return False
    return False


def read(clips: list[dict], sounds: list[float], frames, H, cam: dict, reach: dict | None = None) -> int:
    """Mark the shots of every clip that touched the tape. frames(a, b) gives the ball detector's frames of a stretch.
    Returns how many were marked."""
    marked = 0
    for n, c in enumerate(clips):
        obs = c.get("obs") or {}
        shots, ts = obs.get("shots") or [], [q["t"] for q in c["pops"]]
        side = obs.get("hitSide") or [None] * len(ts)
        if not ts or len(shots) < len(ts):
            continue
        stop = ts[-1] + LAST
        if n + 1 < len(clips):
            stop = max(ts[-1], min(stop, clips[n + 1]["pops"][0]["t"] - 0.4))
        path, t0 = ball_path(frames(ts[0] - 0.3, stop), H, sounds, ts[0] - 0.3, stop, reach)
        frame = lambda t: round((t - SOUND_LAG - t0) * 60)
        for k, t in enumerate(ts):
            last, spot = k + 1 == len(ts), _spot(shots[k], side[k])
            if spot and clips_tape(path, frame(t), frame(stop if last else ts[k + 1]), last, (*spot[:2], 2.5, 2.0), cam):
                shots[k]["tape"] = True
                marked += 1
    return marked
