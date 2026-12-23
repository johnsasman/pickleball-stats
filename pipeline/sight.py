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


HIT_LAG = 0.3  # seconds; set on IMG_4789 + IMG_4804 (Dec 23 2026), last-hitter side right 31/40 with John's end marks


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
    best, key = {"cross": 0, "fromNear": None, "lag": None, "hitNear": None}, (0, 0, 0.0)
    hkey = (0, 0.0)
    for T in link(w):
        tr = T["pts"]
        if len(tr) < 6:
            continue
        ys = [to_court(H, p[1], p[2])[1] for p in tr]
        span = float(np.hypot(tr[-1][1] - tr[0][1], tr[-1][2] - tr[0][2]))
        cross = int(min(ys) < 18 and max(ys) > 26)
        bal = int(ballistic_score(T) > 0.5)
        k = (cross, bal, span)
        if k > key:
            key, best = k, {**best, "cross": cross, "fromNear": bool(ys[0] < LENGTH / 2), "lag": round(tr[0][0] - t, 3)}
        # Which side hit it: a ball seen moving at once (within hit_lag s) and up the picture was hit by the near team.
        # Read from the direction in the picture, not from court feet (a ball in the air maps far beyond where it is).
        if tr[0][0] - t <= HIT_LAG and span >= 25 and (bal, span) > hkey:
            hkey, best["hitNear"] = (bal, span), bool(tr[-1][2] < tr[0][2])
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


def annotate(pops: list[dict], va, video: str, weights: str, log=print) -> None:
    """Add cross/fromNear/formation/receiving to each pop (in place)."""
    from ballnet.infer import run as ball_run
    frames = []
    ws = windows([p["t"] for p in pops])
    for i, (a, b) in enumerate(ws):
        frames += ball_run(video, a, b, weights, None, y0=top_cut(va.H))
        if (i + 1) % 25 == 0 or i + 1 == len(ws):
            log(f"  ball detector: {i + 1}/{len(ws)} stretches")
    frames.sort(key=lambda f: f["t"])
    times = [f["t"] for f in frames]
    for p in pops:
        p.update(crossing(frames, p["t"], va.H, times=times))
        p.update(formation(va.slots_at(p["t"] - 0.1)))
