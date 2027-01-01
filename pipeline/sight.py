"""What the camera sees right after each paddle sound, for finding where rallies start and end (rallies.segment_by_sight).

For every sound: does the trained ball detector see a ball cross the net in the next 1.3 s (and from which half), and
are the players in serve formation? Between points the ball is bounced, collected and fed back, and those sounds are
as loud as real hits, so sound alone can't tell them apart (IMG_4804, Dec 2026: 168 of 376 kept sounds were between
points). Measured there: a ball crossing the net after 113 of 208 rally sounds but only 14 of 168 between points.
"""
from __future__ import annotations

import os

import numpy as np

from .court import LENGTH, to_court


def ball_ready(va, video: str, root: str) -> tuple[str | None, str]:
    """(weights path, '') if the ball detector can run on this video, else (None, why not)."""
    weights = os.path.join(root, "BallTracking", "ballnet.pt")
    if not os.path.exists(weights):
        return None, "no ball model at BallTracking/ballnet.pt"
    if getattr(va, "H", None) is None or (getattr(va, "court_report", None) or {}).get("rejected"):
        return None, "no court map"
    import cv2
    cap = cv2.VideoCapture(video)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    if not 1800 <= w <= 2000:
        return None, f"the ball detector was trained on 1080p video and this one is {int(w)} px wide"
    return weights, ""


def top_cut(H, margin: float = 220.0) -> int:
    """Rows above this are skipped by the ball detector. A fixed 180 px cut hid the far ball in flight when the far
    baseline sits high in the picture (IMG_4804: 106 of John's 280 clicked balls were above row 180)."""
    from .court import to_image
    try:
        top = min(to_image(H, 0.0, LENGTH)[1], to_image(H, 20.0, LENGTH)[1])
    except Exception:
        return 0
    return int(max(0, min(180, top - margin)))


def windows(times: list[float], a: float = 0.05, b: float = 1.3, join: float = 0.3) -> list[list[float]]:
    out = []
    for t in sorted(times):
        if out and t + a <= out[-1][1] + join:
            out[-1][1] = max(out[-1][1], t + b)
        else:
            out.append([t + a, t + b])
    return out


def crossing(frames: list[dict], t: float, H, a: float = 0.05, b: float = 1.3, times: list[float] | None = None) -> dict:
    """The best ball-like track starting after the sound: crosses the net by 4+ ft each side? started on which half?
    lag = seconds from the sound to the track's first point (a near-side hit is seen at once; a later start means the
    track probably belongs to a later sound).
    frames sorted by time; pass their times to avoid recomputing."""
    import bisect
    from ballnet.landing import ballistic_score, link
    times = times if times is not None else [f["t"] for f in frames]
    w = frames[bisect.bisect_left(times, t + a):bisect.bisect_right(times, t + b)]
    best, key = {"cross": 0, "fromNear": None, "lag": None}, (0, 0, 0.0)
    for T in link(w):
        tr = T["pts"]
        if len(tr) < 6:
            continue
        ys = [to_court(H, p[1], p[2])[1] for p in tr]
        span = float(np.hypot(tr[-1][1] - tr[0][1], tr[-1][2] - tr[0][2]))
        cross = int(min(ys) < 18 and max(ys) > 26)
        k = (cross, int(ballistic_score(T) > 0.5), span)
        if k > key:
            key, best = k, {"cross": cross, "fromNear": bool(ys[0] < LENGTH / 2), "lag": round(tr[0][0] - t, 3)}
    return best


def formation(slots: dict) -> dict:
    """Serve formation: 3+ players at or behind their own baseline (a near player cut off at the bottom of the picture,
    or not seen, counts as back), at most one more than 11 ft in. The team with a player forward is receiving."""
    depth = lambda slot, c: c["y"] if slot.startswith("A") else LENGTH - c["y"]
    court = {k: v["court"] for k, v in slots.items() if v.get("court")}
    back = sum(1 for k, c in court.items() if c.get("cut") or depth(k, c) < 4) + (4 - len(court))
    fwd = {tm: sum(1 for k, c in court.items() if k.startswith(tm) and depth(k, c) > 11) for tm in "AB"}
    recv = [tm for tm in "AB" if fwd[tm]]
    return {"formation": int(back >= 3 and sum(fwd.values()) <= 1), "receiving": recv[0] if len(recv) == 1 else None}


def shot_paths(frames: list[dict], clips: list[dict], w: int, h: int, fps_out: float = 30.0) -> list:
    """The ball's path after each shot, for the tracer in the app's video player: for every sound in every rally clip,
    the longest ball-like track between it and the next sound (at most 2.5 s). Returns [[t, [[ms, x, y], ...]], ...]:
    t = the sound's time, ms after it, x and y in 1/10000 of the frame's width and height (so any copy of the video
    can draw it). Shots with no moving track seen are left out."""
    import bisect
    from ballnet.landing import ballistic_score, link
    times = [f["t"] for f in frames]
    out = []
    for c in clips:
        ts = [q["t"] for q in c["pops"]]
        for i, t in enumerate(ts):
            end = min(ts[i + 1] if i + 1 < len(ts) else t + 1.3, t + 2.5)
            win = frames[bisect.bisect_left(times, t + 0.03):bisect.bisect_right(times, end)]
            best, key = None, (0, 0.0)
            for T in link(win):
                P = T["pts"]
                if len(P) < 6 or float(np.hypot(P[-1][1] - P[0][1], P[-1][2] - P[0][2])) < 40:
                    continue
                k = (len(P), ballistic_score(T))
                if k > key:
                    key, best = k, P
            if best is None:
                continue
            xy = np.array([[p[1], p[2]] for p in best], float)
            if len(xy) >= 3:  # light smoothing: the detector's peak wobbles by a pixel or two
                xy[1:-1] = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
            pts, last = [], -1.0
            for p, (x, y) in zip(best, xy):
                if p[0] - last >= 1.0 / fps_out - 1e-3:
                    pts.append([int(round((p[0] - t) * 1000)), int(round(x / w * 10000)), int(round(y / h * 10000))])
                    last = p[0]
            out.append([round(t, 3), pts])
    return out


def sound_windows(pops: list[dict]) -> list[list[float]]:
    return windows([p["t"] for p in pops], a=-0.3)  # from 0.3 s before: the visual timeline reads the ball turning at each sound


def annotate(pops: list[dict], va, ball, every: int = 0, log=print) -> list[dict]:
    """Add cross/fromNear/formation/receiving to each pop (in place). Returns the ball detector's frames.
    ball: the video's ballnet.reader.BallReader; every: also read every every-th frame of the whole video in the same
    pass, for a later step (0 = no)."""
    frames = []
    ws = sound_windows(pops)
    log(f"  ball detector: {len(ws)} stretches around the sounds" + (f", and every {every}rd frame of the rest" if every == 3 else ""))
    ball.read(ws, every)
    for a, b in ws:
        frames += ball.window(a, b)
    frames.sort(key=lambda f: f["t"])
    times = [f["t"] for f in frames]
    known = getattr(va, "formations", None) or {}  # read by share.py
    for p in pops:
        p.update(crossing(frames, p["t"], va.H, times=times))
        t = p["t"] - 0.1
        p.update(known[t] if t in known else formation(va.slots_at(t)))
    return frames
