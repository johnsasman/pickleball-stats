"""Pose serve check: is this sound a serve? (Dec 24 2026)

Sounds and ball crossings alone can't tell a serve from a ball hit over to the server before the point. The players
can: at a serve they stand still, the hitter is behind the baseline, and the other team has one player back and one
up. pose_at_sounds reads the players' poses just before and at each sound; a small boosted-trees model
(models/serve_check.json, made by tools/train_serve_check.py from John's marked games) gives each sound a chance of
being the serve, and restructure() moves rally starts and splits merged rallies with it.
"""
from __future__ import annotations

import math

OFFSETS = (-0.6, -0.4, -0.2, 0.0, 0.2)  # seconds around each sound where the players are read
KP = (0, 5, 6, 7, 8, 9, 10, 11, 12)      # keypoints kept: nose, shoulders, elbows, wrists, hips
SLOTS = ("A:left", "A:right", "B:left", "B:right")
MISSING = -99.0                          # the model's value for "not seen"
START_MIN = 0.5    # a sound in the first START_SEC of a rally this likely to be the serve becomes its start...
START_SEC = 5.0
START_MARGIN = 0.2  # ...when the rally's first sound is less likely by at least this much
SPLIT_MIN = 0.9    # a sound this likely to be a serve starts a new rally (splits merged rallies, finds lone serves)


def reading(va, frame) -> dict:
    """{slot: [court x, court y, height px, keypoint x, y, ...]} of the players in one picture."""
    from .vision import split_teams_court
    return {s: [round(q["court"]["x"], 2), round(q["court"]["y"], 2), round(float(q["height"]), 1)] +
            [int(c) for j in KP for c in q["kp"][j][:2]] for s, q in split_teams_court(va.people(frame)).items() if q.get("court")}


def pose_frames(pops: list[dict], fps: float, offsets=None) -> dict:
    """{frame number: [(which pop, which offset), ...]}: the frames pose_at_sounds reads."""
    want = {}
    for j, p in enumerate(pops):
        for k, o in enumerate(OFFSETS if offsets is None else offsets):
            if p["t"] + o > 0:
                want.setdefault(int(round((p["t"] + o) * fps)), []).append((j, k))
    return want


def pose_at_sounds(video: str, va, pops: list[dict], log=print, offsets=None) -> int:
    """Add 'pose' to each pop: for each offset, {slot: [court x, court y, height px, keypoint x, y, ...]}.
    One pass through the video (seeking HEVC frame by frame is far slower), or none when share.py read these frames
    already. Returns frames read."""
    import cv2
    offsets = OFFSETS if offsets is None else offsets
    if getattr(va, "H", None) is None:
        return 0
    cap = cv2.VideoCapture(video)
    want = pose_frames(pops, cap.get(cv2.CAP_PROP_FPS) or 59.94, offsets)
    for p in pops:
        p["pose"] = [None] * len(offsets)
    known = getattr(va, "poses", None) or {}
    if known and all(i in known or i >= va.frames for i in want):
        cap.release()
        for i, at in want.items():
            for j, k in at if i in known else ():
                pops[j]["pose"][k] = known[i]
        return sum(i in known for i in want)
    last, i, n = max(want) if want else -1, 0, 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                fr = reading(va, f)
                for j, k in want[i]:
                    pops[j]["pose"][k] = fr
                n += 1
                if n % 500 == 0:
                    log(f"  players read at {n}/{len(want)} moments")
        i += 1
    cap.release()
    return n


def pose_features(frames: list) -> list[float]:
    """The model's pose inputs for one sound, from its frames at OFFSETS (missing values = MISSING)."""
    nan = float("nan")
    F = list(frames or []) + [None] * (len(OFFSETS) - len(frames or []))
    f0, fm = F[3], F[0]
    if not f0:
        return [MISSING] * 22
    pos = {s: f0[s][:2] for s in SLOTS if s in f0}
    nA = sum(1 for s in pos if s[0] == "A")
    backA = sum(1 for s, p in pos.items() if s[0] == "A" and p[1] < 2)
    backB = sum(1 for s, p in pos.items() if s[0] == "B" and p[1] > 42)
    upA = sum(1 for s, p in pos.items() if s[0] == "A" and 10 < p[1] < 22)
    upB = sum(1 for s, p in pos.items() if s[0] == "B" and 22 < p[1] < 34)
    mv = [math.hypot(f0[s][0] - fm[s][0], f0[s][1] - fm[s][1]) for s in SLOTS if fm and s in f0 and s in fm]

    def wrists(fr, s):
        if not fr or s not in fr:
            return None
        k = fr[s][3:]
        return [(k[10], k[11]), (k[12], k[13])]  # left, right wrist (5th and 6th kept keypoints)

    best, bv = None, 0.0
    for s in SLOTS:
        a, b, c = wrists(F[2], s), wrists(F[3], s), wrists(F[4], s)
        if a is None or b is None:
            continue
        h = f0[s][2] or 1
        v = max(math.hypot(b[w][0] - a[w][0], b[w][1] - a[w][1]) for w in (0, 1))
        if c is not None:
            v = max(v, max(math.hypot(c[w][0] - b[w][0], c[w][1] - b[w][1]) for w in (0, 1)))
        v /= h
        if v > bv:
            bv, best = v, s
    hs = best[0] if best else None
    hy = pos[best][1] if best else nan
    hback = float(hy < 1) if hs == "A" else float(hy > 43) if hs == "B" else nan
    if best:
        k, h = f0[best][3:], f0[best][2] or 1
        wy_min = min(k[11], k[13])
        wy = (wy_min - (k[15] + k[17]) / 2) / h
        wsh = (wy_min - (k[3] + k[5]) / 2) / h
    else:
        wy = wsh = nan
    hteam_back = backA if hs == "A" else backB if hs == "B" else nan
    oth_back = backB if hs == "A" else backA if hs == "B" else nan
    oth_up = upB if hs == "A" else upA if hs == "B" else nan
    out = [nA, len(pos) - nA, backA, backB, upA, upB, sum(mv) / len(mv) if mv else nan, max(mv) if mv else nan,
           {"A": 0, "B": 1}.get(hs, nan), hy, hback, bv, wy, wsh, hteam_back, oth_back, oth_up,
           len(pos), backA + backB, upA + upB, hy if hs == "A" else 44 - hy if hs == "B" else nan, 0]
    return [MISSING if (v != v) else float(v) for v in out]


def load_serve_model(vis: bool = False) -> dict | None:
    """The serve check; vis=True: the one that also reads the visual timeline (models/serve_vis.json)."""
    return _load("serve_vis.json" if vis else "serve_check.json")


def serve_probs(pops: list[dict], model: dict) -> dict:
    """{sound time: chance it is the serve}, from the sound features plus the pose features."""
    from .rallies import sound_features, tree_model_proba
    ps = sorted(pops, key=lambda q: q["t"])
    X = [a + pose_features(q.get("pose")) + _vis(q, model) for a, q in zip(sound_features(ps), ps)]
    return dict(zip([q["t"] for q in ps], tree_model_proba(model, X)))


VIS_LEN = 11  # timeline.sound_inputs: 5 ball-and-swing readings, 6 timeline chances


def _vis(q: dict, model: dict) -> list[float]:
    """The visual timeline inputs for models trained with them (model["vis"]); not seen = -1."""
    if not model.get("vis"):
        return []
    v = q.get("vis")
    return list(v) if v and len(v) == VIS_LEN else [-1.0] * VIS_LEN


def restructure(clips: list[dict], pops: list[dict], prob: dict, rp=None) -> list[dict]:
    """Rally starts and splits from the serve chances. Returns the new clip list (sorted)."""
    from .rallies import RallyParams
    rp = rp or RallyParams()
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    p = lambda q: prob.get(q["t"], 0.0)
    used = {q["t"] for c in clips for q in c["pops"]}
    out = []
    for c in clips:
        g = list(c["pops"])
        if not g:
            continue
        cand = [i for i, q in enumerate(g) if q["t"] - g[0]["t"] <= START_SEC]
        best = max(cand, key=lambda i: p(g[i]))
        if p(g[best]) > START_MIN and p(g[0]) < p(g[best]) - START_MARGIN:
            g = g[best:]
        cuts = [0] + [i for i in range(1, len(g)) if p(g[i]) > SPLIT_MIN]
        for a, b in zip(cuts, cuts[1:] + [len(g)]):
            out.append(mk(g[a:b]))
    for q in pops:  # a likely serve outside every rally: a serve fault or an ace the sounds missed
        if q["t"] not in used and p(q) > SPLIT_MIN:
            out.append(mk([q]))
    out.sort(key=lambda c: c["pops"][0]["t"])
    return out


IN_POINT_MIN = 0.5     # trailing sounds less likely than this to be part of a point are dropped
NOT_SERVE_MAX = 0.2    # a rally is dropped when its first sound looks this little like a serve...
NOT_RALLY_MEAN = 0.3   # ...and its sounds on average look this little like a point (sounds between points)


def load_in_point_model(vis: bool = False) -> dict | None:
    return _load("in_point_vis.json" if vis else "in_point.json")


def in_point_probs(pops: list[dict], model: dict) -> dict:
    """{sound time: chance it is part of a point}, same inputs as the serve check."""
    return serve_probs(pops, model)


def prune(clips: list[dict], serve_p: dict, point_p: dict, rp=None) -> tuple[list[dict], int, int]:
    """Drop sounds after the point and rallies that are only sounds between points (learned in-point check, Dec 24).
    Returns (clips, sounds dropped, rallies dropped)."""
    from .rallies import RallyParams
    rp = rp or RallyParams()
    out, n_s, n_r = [], 0, 0
    for c in clips:
        g = list(c["pops"])
        while len(g) > 1 and point_p.get(g[-1]["t"], 1.0) < IN_POINT_MIN:
            g.pop()
            n_s += 1
        mean = sum(point_p.get(q["t"], 1.0) for q in g) / len(g)
        if serve_p.get(g[0]["t"], 1.0) < NOT_SERVE_MAX and mean < NOT_RALLY_MEAN:
            n_r += 1
            continue
        out.append({**c, "pops": g, "tEnd": round(g[-1]["t"] + rp.tail_sec, 2)})
    return out, n_s, n_r


EXTEND_MIN = 0.7    # a sound after a rally's last one, this likely to be part of a point (and not a serve)...
EXTEND_NOT_SERVE = 0.5
EXTEND_GAP = 3.0    # ...and within this long of the rally's last sound joins the rally (quiet dinks the rules cut off)


def extend(clips: list[dict], pops: list[dict], serve_p: dict, point_p: dict, rp=None) -> tuple[list[dict], int]:
    """Give back to each rally the later sounds the rules left out but the in-point check says belong to the point
    (up to the next rally's first sound). Returns (clips, sounds added)."""
    from .rallies import RallyParams
    rp = rp or RallyParams()
    ps = sorted(pops, key=lambda q: q["t"])
    out, n = [], 0
    for k, c in enumerate(clips):
        g = list(c["pops"])
        nxt = clips[k + 1]["pops"][0]["t"] if k + 1 < len(clips) else float("inf")
        for q in ps:
            if not (g[-1]["t"] < q["t"] < nxt) or point_p.get(q["t"], 0.0) <= EXTEND_MIN or serve_p.get(q["t"], 1.0) >= EXTEND_NOT_SERVE:
                continue
            if q["t"] - g[-1]["t"] > EXTEND_GAP:
                break
            g.append(q)
            n += 1
        out.append({**c, "pops": g, "tEnd": round(g[-1]["t"] + rp.tail_sec, 2)})
    return out, n


REJOIN_GAP = 0.8  # a one-sound rally followed this soon by the next rally's first sound is the same point


def rejoin(clips: list[dict], gap: float = REJOIN_GAP, rp=None) -> tuple[list[dict], int]:
    """Join a lone serve to the rally that starts right after it (Dec 26: a stray sound 0.2-0.7 s after a serve had
    been starting a new rally, cutting the point off after one hit). Returns (clips, rallies joined)."""
    from .rallies import RallyParams
    rp = rp or RallyParams()
    out, n = [], 0
    for c in clips:
        if out and len(out[-1]["pops"]) <= 1 and c["pops"] and c["pops"][0]["t"] - out[-1]["pops"][-1]["t"] < gap:
            g = out[-1]["pops"] + list(c["pops"])
            out[-1] = {**out[-1], "pops": g, "tEnd": round(g[-1]["t"] + rp.tail_sec, 2)}
            n += 1
        else:
            out.append(c)
    return out, n


LONE_MIN = 0.4  # a rally of one sound is kept only when that sound is at least this likely to be a serve


def drop_lone(clips: list[dict], serve_p: dict) -> tuple[list[dict], int]:
    """Drop one-sound rallies whose sound doesn't look like a serve (Dec 26: a stray sound between points became a
    made-up serve fault and threw off the score for the rest of the game). Returns (clips, rallies dropped)."""
    out = [c for c in clips if len(c["pops"]) > 1 or serve_p.get(c["pops"][0]["t"], 1.0) >= LONE_MIN]
    return out, len(clips) - len(out)


# Second look (Dec 24): each sound's serve and in-point chances are worked out again from its own readings plus its
# neighbours' first-look chances (a serve is followed by sounds that are in the point; sounds between points come in
# loose clusters). Models: models/serve_ctx.json and models/in_point_ctx.json, made by tools/train_second_look.py.
CTX_NEIGHBOURS = (-3, -2, -1, 1, 2, 3)
CTX_SEC = 4.0


def context_features(pops: list[dict], serve_p: dict, point_p: dict) -> list[list[float]]:
    """Per sound (in time order): for each neighbour -3..+3 its serve chance, in-point chance and distance in seconds
    (-1, -1, 99 past either end), the highest serve chance in the CTX_SEC before and after, and its own two chances."""
    ts = sorted(q["t"] for q in pops)
    s = [serve_p[t] for t in ts]
    i = [point_p[t] for t in ts]
    n, out = len(ts), []
    for j, t in enumerate(ts):
        row = []
        for d in CTX_NEIGHBOURS:
            k = j + d
            row += [s[k], i[k], abs(ts[k] - t)] if 0 <= k < n else [-1.0, -1.0, 99.0]
        before = [s[k] for k in range(n) if t - CTX_SEC < ts[k] < t]
        after = [s[k] for k in range(n) if t < ts[k] < t + CTX_SEC]
        row += [max(before) if before else -1.0, max(after) if after else -1.0, s[j], i[j]]
        out.append(row)
    return out


def _load(name: str) -> dict | None:
    import json
    import os
    try:
        with open(os.path.join(os.path.dirname(__file__), "models", name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


DEEP = 5.0  # feet between a team's two players, front to back, before the deeper one counts as the receiver


def receiver(pose) -> dict:
    """{team: side} of each team's deeper player at the serve, when the other is well up the court. The receiver waits at
    the baseline with their partner at the kitchen, so for the receiving team this is also the side the serve comes from."""
    at = pose[3] if len(pose or []) > 3 and pose[3] else {}
    out = {}
    for team in "AB":
        depth = {side: abs(at[f"{team}:{side}"][1] - 22) for side in ("left", "right") if f"{team}:{side}" in at}
        if len(depth) == 2 and abs(depth["left"] - depth["right"]) >= DEEP:
            out[team] = max(depth, key=depth.get)
    return out


def second_look(pops: list[dict], serve_p: dict, point_p: dict) -> tuple[dict, dict, bool]:
    """(serve chances, in-point chances, done) after the second look; the first-look chances when its models are missing."""
    from .rallies import sound_features, tree_model_proba
    vis = any(q.get("vis") for q in pops)
    ms, mi = (_load("serve_ctx_vis.json"), _load("in_point_ctx_vis.json")) if vis else (_load("serve_ctx.json"), _load("in_point_ctx.json"))
    if not (ms and mi) or not pops:
        return serve_p, point_p, False
    ps = sorted(pops, key=lambda q: q["t"])
    X = [a + pose_features(q.get("pose")) + _vis(q, ms) + c for a, q, c in zip(sound_features(ps), ps, context_features(ps, serve_p, point_p))]
    ts = [q["t"] for q in ps]
    return dict(zip(ts, tree_model_proba(ms, X))), dict(zip(ts, tree_model_proba(mi, X))), True


def swing_side(frames: list | None) -> str | None:
    """Team ("A" near / "B" far, as the slots were read) of the player whose wrist moved most, for its height, from
    the sound to 0.2 s after it: who swung. On John's 26 tagged hits (IMG_4804) it named the right side 23 times."""
    if not frames or len(frames) < 5:
        return None
    a, b = OFFSETS.index(0.0), OFFSETS.index(0.2)
    f0, f1 = frames[a], frames[b]
    if not f0 or not f1:
        return None
    wi = [3 + 2 * KP.index(9), 3 + 2 * KP.index(10)]
    best = None
    for slot, s0 in f0.items():
        s1 = f1.get(slot)
        if not s1:
            continue
        d = max(math.dist(s0[i:i + 2], s1[i:i + 2]) for i in wi) / max(s0[2], 1.0)
        if best is None or d > best[0]:
            best = (d, slot)
    return best[1].split(":")[0] if best else None
