"""Visual timeline (Dec 26 2026): is play going on, read from the whole video rather than only around the sounds.

Sounds from other courts and taps between points are as loud as hits, so sounds alone can't tell when a point is on.
The picture can: in a point the ball flies fast over our court and the players move; between points the ball is held
or rolls slowly, players walk and stand bent over. Two whole-video passes feed it:
  ball_scan  - the ball net on every 3rd frame (best spot per frame)
  pose_scan  - the players 10 times a second
series() turns them into readings per 0.1 s, frame_features() adds the counts over the 10 s around each moment, and a
boosted-trees model (models/timeline.json, made by tools/train_timeline.py) gives each 0.1 s a chance that a point is
on. sound_inputs() hands each sound the chances around it plus its own ball and swing readings (our_court), which the
serve and in-point checks then use as extra inputs.
On John's 8 marked games (each scored by models that never saw it) this took rally ends from 180 to 197 of 236 and
cut stray rallies from 27 to 12.
"""
from __future__ import annotations

import bisect
import math

import numpy as np

DT = 0.1           # seconds per timeline step
BALL_STRIDE = 3    # the ball net runs on every 3rd frame
BALL_MIN = 50      # best spot kept when the net's score (x100) is at least this
WINDOWS = ((-100, -50), (-50, -20), (-20, 0), (0, 20), (20, 50), (50, 100))  # in steps, around each moment
WRISTS = (3 + 2 * 5, 3 + 2 * 6)  # in a sound's pose frames: keypoints 9 and 10 (serve.KP positions 5 and 6)


def ball_scan(video: str, weights: str, y0: int, stride: int = BALL_STRIDE, log=print) -> list[list]:
    """The ball net over the whole video, every stride-th frame: [[ms, [x, y, score x100]], ...] (best spot only,
    [ms] when nothing scored)."""
    import queue
    import threading
    import time
    import cv2
    import torch
    import torch.nn.functional as F
    from ballnet.model import BallNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = BallNet().to(dev)
    net.load_state_dict(torch.load(weights, map_location=dev))
    net.eval()
    q = queue.Queue(maxsize=64)

    def reader():
        cap = cv2.VideoCapture(video)
        i = 0
        while True:
            ok, f = cap.read()  # every frame: each stack is a frame and the ones either side of it
            if not ok:
                break
            q.put((i, np.ascontiguousarray(f[y0:])))
            i += 1
        cap.release()
        q.put(None)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    cap.release()
    threading.Thread(target=reader, daemon=True).start()
    last, out, stack, st, T = [], [], [], [], time.time()

    def flush():
        if not stack:
            return
        x = torch.stack(stack)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            hm = torch.sigmoid(net(x).float())[:, None]
        mx = F.max_pool2d(hm, 9, 1, 4)
        keep = (hm == mx) & (hm > 0.3)
        for k in range(len(stack)):
            pk = keep[k, 0].nonzero()
            if len(pk):
                vals = hm[k, 0][pk[:, 0], pk[:, 1]]
                j = int(torch.argmax(vals))
                out.append([st[k], [int(pk[j, 1]), int(pk[j, 0]) + y0, int(float(vals[j]) * 100)]])
            else:
                out.append([st[k]])
        stack.clear()
        st.clear()

    while True:
        item = q.get()
        if item is None:
            break
        i, f = item
        last = (last + [torch.from_numpy(f).to(dev).permute(2, 0, 1)])[-3:]  # uint8 CHW, uploaded once
        c = i - 1  # the stack centred on frame c is ready once frame c + 1 is in
        if len(last) == 3 and c % stride == 0:
            stack.append(torch.cat(last, 0).float())
            st.append(int(round(1000 * c / fps)))
            if len(stack) == 2:
                flush()
        if i and i % 9000 == 0:
            log(f"  ball over the whole video: {round(i / fps / 60)} min read in {round(time.time() - T)} s")
    flush()
    return out


def pose_scan(video: str, va, dt: float = DT, log=print) -> list[dict]:
    """The players every dt seconds through the whole video: per step {slot: [court x, court y, height, nose y,
    shoulder y, wrist y, hip y, wrist-vs-shoulder x, left wrist x, y, right wrist x, y]}."""
    from .serve import pose_at_sounds
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    marks = [{"t": round(i * dt, 1)} for i in range(int(n / fps / dt))]
    pose_at_sounds(video, va, marks, log=log, offsets=(0.0,))
    return [{s: _slim(v) for s, v in ((m["pose"] or [None])[0] or {}).items()} for m in marks]


def _slim(s: list) -> list:
    k = s[3:]
    P = lambda i: (k[2 * i], k[2 * i + 1])  # noqa: E731  serve.KP order: nose, shoulders, elbows, wrists, hips
    return [round(s[0], 1), round(s[1], 1), int(s[2]), P(0)[1], min(P(1)[1], P(2)[1]), min(P(5)[1], P(6)[1]),
            int((P(7)[1] + P(8)[1]) / 2), int((P(5)[0] + P(6)[0]) / 2 - (P(1)[0] + P(2)[0]) / 2), P(5)[0], P(5)[1], P(6)[0], P(6)[1]]


def _spots(ball: list) -> list[tuple]:
    return [(f[0] / 1000, f[1][0], f[1][1]) for f in ball if len(f) > 1 and f[1][2] >= BALL_MIN]


def series(H, pose: list[dict], ball: list) -> np.ndarray:
    """Readings per 0.1 s step: ball spots, speed, vertical speed, court position, on court, near the net, distance to
    the nearest wrist; players seen, off court, near the net, moving, arm up, bent over."""
    from .court import to_court
    H = np.array(H)
    n = len(pose)
    B = [[] for _ in range(n)]
    for t, x, y in _spots(ball):
        i = int(t / DT)
        if i < n:
            B[i].append((t, x, y))
    F = np.full((n, 16), -1.0)
    prevp = None
    for i in range(n):
        b = B[i]
        F[i, 0] = len(b)
        if len(b) >= 2:
            sp = [math.dist(b[k][1:], b[k - 1][1:]) / max(b[k][0] - b[k - 1][0], 1e-3) for k in range(1, len(b))]
            F[i, 1] = np.median(sp)
            F[i, 2] = (b[-1][2] - b[0][2]) / max(b[-1][0] - b[0][0], 1e-3)
        if b:
            cx, cy = to_court(H, b[-1][1], b[-1][2])
            F[i, 3], F[i, 4] = cx, cy
            F[i, 5] = int(-1 <= cx <= 21 and -1 <= cy <= 45)
            F[i, 6] = int(abs(cy - 22) < 2.5)
            best = 99
            for s in pose[i].values():
                h = max(s[2], 1)
                for wx, wy in ((s[8], s[9]), (s[10], s[11])):
                    if wx > 0:
                        best = min(best, math.dist((wx, wy), b[-1][1:]) / h)
            F[i, 7] = best
        p = pose[i]
        cs = [v[:2] for v in p.values()]
        F[i, 8] = len(cs)
        F[i, 9] = sum(1 for x, y in cs if y < -1 or y > 45)
        F[i, 10] = sum(1 for x, y in cs if 13 < y < 31)
        if prevp:
            mv = [math.dist(p[s][:2], prevp[s][:2]) / DT for s in p if s in prevp]
            F[i, 11] = np.mean(mv) if mv else -1
        F[i, 12] = sum(1 for v in p.values() if v[5] > 0 and v[4] > 0 and v[5] < v[4] - 0.1 * v[2])
        F[i, 13] = sum(1 for v in p.values() if v[3] > 0 and v[6] > 0 and (v[6] - v[3]) / max(v[2], 1) < 0.25)
        prevp = p if p else prevp
    return F


def frame_features(F: np.ndarray, pops: list[dict]) -> np.ndarray:
    """The model's inputs per step: the readings, the sounds in the step, and counts of flying ball, ball held,
    ball still, ball off court, players moving and sounds over six windows from 10 s before to 10 s after."""
    n = len(F)
    snd, sdb = np.zeros(n), np.full(n, -60.0)
    for q in pops:
        i = int(q["t"] / DT)
        if i < n:
            snd[i] += 1
            sdb[i] = max(sdb[i], q.get("db", -60.0))
    fly = (F[:, 1] > 300).astype(float)
    held = ((F[:, 7] >= 0) & (F[:, 7] < 0.3)).astype(float)
    still = ((F[:, 0] >= 2) & (F[:, 1] < 40) & (F[:, 1] >= 0)).astype(float)
    off = (F[:, 5] == 0).astype(float)
    mv = (F[:, 11] > 4).astype(float)
    idx = np.arange(n)
    ctx = []
    for x in (fly, held, still, off, mv, snd):
        C = np.concatenate([[0], np.cumsum(x)])
        for a, b in WINDOWS:
            ctx.append(C[np.clip(idx + b, 0, n)] - C[np.clip(idx + a, 0, n)])
    return np.hstack([F, snd[:, None], sdb[:, None], np.array(ctx).T])


def timeline_probs(model: dict, X: np.ndarray) -> list[float]:
    from .rallies import tree_model_proba
    return tree_model_proba(model, X.tolist())


def our_court(pops: list[dict], ball: list) -> list[list[float]]:
    """Per sound: how hard the fastest wrist moved (for the player's height) in the 0.2 s after it, how much the
    ball's path turned at it (degrees), whether it changed up/down direction, the ball's distance to the nearest
    wrist, and the ball spots within 0.25 s (-1 = not seen). A hit on our court turns the ball by a swinging player."""
    B = _spots(ball)
    bt = [b[0] for b in B]
    out = []
    for q in pops:
        t, fr = q["t"], q.get("pose") or []
        sw = wd = turn = vyc = -1.0
        if len(fr) == 5 and fr[3] and fr[4]:
            for s, s0 in fr[3].items():
                s1 = fr[4].get(s)
                if s1:
                    sw = max(sw, max(math.dist(s0[i:i + 2], s1[i:i + 2]) for i in WRISTS) / max(s0[2], 1))
        lo, hi = bisect.bisect_left(bt, t - 0.25), bisect.bisect_right(bt, t + 0.25)
        pre = [b for b in B[lo:hi] if b[0] < t - 0.02]
        post = [b for b in B[lo:hi] if b[0] > t + 0.02]
        if len(pre) >= 2 and len(post) >= 2:
            v1 = np.array(pre[-1][1:]) - np.array(pre[0][1:])
            v2 = np.array(post[-1][1:]) - np.array(post[0][1:])
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 3 and n2 > 3:
                turn = float(np.degrees(np.arccos(np.clip(v1 @ v2 / n1 / n2, -1, 1))))
                vyc = float(np.sign(v1[1]) != np.sign(v2[1]))
        near = [b for b in B[lo:hi] if abs(b[0] - t) < 0.1]
        if near and len(fr) == 5 and fr[3]:
            bx, by = near[0][1:]
            wd = min(math.dist((s[i], s[i + 1]), (bx, by)) / max(s[2], 1) for s in fr[3].values() for i in WRISTS)
        out.append([sw, turn, vyc, wd, float(len(pre) + len(post))])
    return out


def around(p: list[float], pops: list[dict]) -> list[list[float]]:
    """Per sound: the timeline chance at it and its means over 3 s before, 0-3, 3-6 and 6-10 s after, 3-10 s before."""
    p = np.asarray(p, float)
    t = np.arange(len(p)) * DT
    out = []
    for q in pops:
        T = q["t"]
        i = int(np.searchsorted(t, T))

        def mean(a, b):
            sel = (t >= T + a) & (t < T + b)
            return float(p[sel].mean()) if sel.any() else -1.0
        out.append([float(p[min(i, len(p) - 1)]) if len(p) else -1.0, mean(-3, 0), mean(0, 3), mean(3, 6), mean(6, 10), mean(-10, -3)])
    return out


def sound_inputs(pops: list[dict], p: list[float], ball: list) -> None:
    """Give each sound its extra inputs for the serve and in-point checks (in place): pop["vis"]."""
    ps = sorted(pops, key=lambda q: q["t"])
    for q, a, b in zip(ps, our_court(ps, ball), around(p, ps)):
        q["vis"] = [round(float(v), 4) for v in a + b]


def load_timeline_model() -> dict | None:
    import json
    import os
    try:
        with open(os.path.join(os.path.dirname(__file__), "models", "timeline.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
