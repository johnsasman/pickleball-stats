"""Group paddle pops into rallies."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RallyParams:
    max_gap_sec: float = 3.2   # longest normal gap between two shots (a high lob can approach this)
    min_pops: int = 1          # a serve fault or an ace is a single pop
    lead_sec: float = 1.5      # video kept before the serve
    tail_sec: float = 1.5      # video kept after the last pop


def segment(pops: list[dict], p: RallyParams | None = None) -> list[dict]:
    """Return [{'tStart', 'tEnd', 'pops': [...]}]. A new rally starts after any gap longer than max_gap_sec."""
    p = p or RallyParams()
    out: list[list[dict]] = []
    for pop in sorted(pops, key=lambda q: q["t"]):
        if out and pop["t"] - out[-1][-1]["t"] <= p.max_gap_sec:
            out[-1].append(pop)
        else:
            out.append([pop])
    return [{"tStart": round(max(0.0, g[0]["t"] - p.lead_sec), 2), "tEnd": round(g[-1]["t"] + p.tail_sec, 2), "pops": g}
            for g in out if len(g) >= p.min_pops]


@dataclass
class ActivityParams:
    """Rally boundaries from sound plus the video's ready-stance timeline (players crouched and wide while the ball is live).
    Activity is scaled by the video's own busy level (95th percentile), so thresholds are fractions of it.
    Tuned on the first real clip (M0002, Dec 2026): 4 of 4 rally boundaries right there; untested elsewhere."""
    max_gap_sec: float = 4.5      # a gap this long always ends a rally (quiet dinks can leave ~4 s without a sound)
    quiet_gap_sec: float = 1.8    # a shorter gap ends one if the players are not in ready stance across it
    gap_act: float = 0.16
    trim_act: float = 0.14        # trailing sounds with nobody in ready stance are not part of the rally
    keep_act: float = 0.4         # a clip whose busiest 2 s (inside the clip) stay below this is noise, not a rally
    serve_pops: int = 4           # a short quiet clip just before a rally is its serve and return (players upright)
    serve_sec: float = 2.5
    serve_min_gap: float = 0.5    # ...but only if its sounds are spaced like shots, not a ball bounced before serving
    juggle_max_gap: float = 0.45  # 4+ sounds this close and this evenly spaced: a ball bounced on a paddle between points
    juggle_spread: float = 0.06
    min_shot_gap: float = 0.45    # two sounds closer than this in a rally are one shot (bounce + hit, echo): keep the louder


def _act_fn(timeline):
    import numpy as np
    if not timeline:
        return None
    T = np.array([x[0] for x in timeline], float)
    A = np.array([x[1] for x in timeline], float)
    sm = [A[(T >= t - 1) & (T <= t + 1)].mean() for t in T[:: max(1, len(T) // 2000)]]
    p95 = float(np.percentile(sm, 95)) if sm else 0.0
    if p95 <= 0:
        return None
    A = A / p95

    def act(a, b):
        sel = (T >= a) & (T <= b)
        return float(A[sel].mean()) if sel.any() else 0.0
    return act


def drop_juggling(ps: list[dict], p: ActivityParams) -> list[dict]:
    """Remove runs of 4+ sounds at a steady, very short spacing (a ball bounced on a paddle between points)."""
    import numpy as np
    out, i = [], 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1]["t"] - ps[j]["t"] <= p.juggle_max_gap:
            j += 1
        run = ps[i:j + 1]
        gaps = np.diff([q["t"] for q in run])
        if len(run) >= 4 and float(np.std(gaps)) <= p.juggle_spread:
            pass  # drop the run
        else:
            out.extend(run)
        i = j + 1
    return out


def segment_with_activity(pops: list[dict], timeline: list, p: ActivityParams | None = None, rp: RallyParams | None = None):
    """Return (clips, dropped). Falls back to sound-only segment() when the timeline is empty or flat."""
    p, rp = p or ActivityParams(), rp or RallyParams()
    act = _act_fn(timeline)
    ps = drop_juggling(sorted(pops, key=lambda q: q["t"]), p)
    if act is None or not ps:
        return segment(pops, rp), []
    groups = [[ps[0]]]
    for a, b in zip(ps, ps[1:]):
        g = b["t"] - a["t"]
        if g > p.max_gap_sec or (g > p.quiet_gap_sec and act(a["t"] + 0.3, b["t"] + 1.0) < p.gap_act):
            groups.append([b])
        else:
            groups[-1].append(b)
    pieces = []
    for g in groups:
        tail = []
        while len(g) > p.serve_pops and act(g[-1]["t"] - 0.75, g[-1]["t"] + 1.5) < p.trim_act:
            tail.insert(0, g.pop())
        pieces.append(g)
        if tail:
            pieces.append(tail)

    def busiest(g):
        a, b = g[0]["t"], g[-1]["t"] + 0.5
        best, t = 0.0, a
        while t <= b:
            best = max(best, act(max(a, t - 1), min(b, t + 1)))
            t += 0.25
        return best
    scored = [(g, busiest(g)) for g in pieces]
    kept, used = [], set()
    for i, (g, s) in enumerate(scored):
        if s < p.keep_act:
            continue
        # A short quiet piece right before a rally is its serve and return (the server and receiver stand upright).
        if i > 0:
            d, ds = scored[i - 1]
            spaced = all(y["t"] - x["t"] >= p.serve_min_gap for x, y in zip(d, d[1:]))
            if ds < p.keep_act and 2 <= len(d) <= p.serve_pops and spaced and d[-1]["t"] - d[0]["t"] <= p.serve_sec and 0 < g[0]["t"] - d[-1]["t"] <= p.serve_sec:
                g = d + g
                used.add(i - 1)
        kept.append(g)
    dropped = [g for i, (g, s) in enumerate(scored) if s < p.keep_act and i not in used]
    def thin(g):
        out = [g[0]]
        for q in g[1:]:
            if q["t"] - out[-1]["t"] < p.min_shot_gap:
                if q.get("rise", 0) > out[-1].get("rise", 0):
                    out[-1] = q
            else:
                out.append(q)
        return out
    kept = [thin(g) for g in kept]
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    return [mk(g) for g in kept if len(g) >= rp.min_pops], [mk(g) for g in dropped]


@dataclass
class RhythmParams:
    """Rally boundaries from the rhythm of the paddle hits alone. Used when the loudness split has already removed the
    bounces, so the remaining sounds are (nearly) all paddle hits. Tuned on IMG_4789 (Dec 2026, John's serve/point-over
    marks): 16 of 19 points clean vs 9 for segment_with_activity. Parameters were read off the same 19 points, so this
    is not yet an honest held-out score."""
    max_gap_sec: float = 2.0       # within a rally, consecutive hits were at most ~1.7 s apart
    serve_gap_lo: float = 1.1      # serve -> return took 1.2-1.6 s on every marked point (deep ball plus a bounce)
    serve_gap_hi: float = 1.65
    min_shot_gap: float = 0.45     # closer sounds are one shot (keep the louder)


def segment_by_rhythm(pops: list[dict], p: RhythmParams | None = None, rp: RallyParams | None = None):
    """Return (clips, dropped). Groups hits separated by gaps <= max_gap_sec; inside a group the serve is the first hit
    followed by the next one serve_gap_lo..serve_gap_hi s later, so paddle taps and balls hit back before the serve
    are left out. Groups with no such pair are set aside as noise (this also drops one-sound serve faults: flagged
    for review by their absence, a known limit)."""
    p, rp = p or RhythmParams(), rp or RallyParams()
    ps = []
    for q in sorted(pops, key=lambda q: q["t"]):
        if ps and q["t"] - ps[-1]["t"] < p.min_shot_gap:
            if q.get("db", 0) > ps[-1].get("db", 0):
                ps[-1] = q
        else:
            ps.append(q)
    if not ps:
        return [], []
    groups = [[ps[0]]]
    for a, b in zip(ps, ps[1:]):
        (groups.append([b]) if b["t"] - a["t"] > p.max_gap_sec else groups[-1].append(b))
    kept, dropped = [], []
    for g in groups:
        st = next((i for i in range(len(g) - 1) if p.serve_gap_lo <= g[i + 1]["t"] - g[i]["t"] <= p.serve_gap_hi), None)
        if st is None:
            dropped.append(g)
            continue
        if st:
            dropped.append(g[:st])
        kept.append(g[st:])
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    return [mk(g) for g in kept], [mk(g) for g in dropped]


@dataclass
class SightParams:
    """Rally boundaries from paddle sounds plus what the camera sees at each sound (segment_by_sight).
    Built Dec 21 2026 on two of John's games (IMG_4789: 19/19 serves found, 1 extra; IMG_4804: 16/21, 4 extra;
    the rhythm rule had 16/19 and 8/21 with 20 extra). Both games were used to build it: not yet tested on a third."""
    min_shot_gap: float = 0.45   # sounds closer than this are one hit (the louder one is kept)
    quiet_sec: float = 4.0       # a serve has no ball crossing the net in the seconds before it
    max_gap_sec: float = 2.6     # a rally ends at the first longer silence (2.6 not 2.0 since Dec 21: lobs)...
    after_cross: int = 1         # ...and at most this many sounds after the last ball seen crossing the net, each from
                                 # the other half than the sound before it (the reply). A sound from the same half as
                                 # the last crossing ball is that team picking the ball up, not a shot.
    serve_lo: float = 1.1        # when the first crossing is the return, the serve is a formation sound this long before it
    serve_hi: float = 2.1
    tap_sec: float = 1.0         # a crossing sound whose ball shows up late, followed this soon by a crossing sound from the
    tap_lag: float = 0.4         # same half whose ball shows up at once: the first was a pre-serve bounce or tap (its window
    serve_lag: float = 0.4       # caught the serve's ball late), the second is the serve. Near half: late >= tap_lag s,
    far_tap_lag: float = 0.3     # at once < serve_lag s. Far half (its ball is small and often found late anyway): late
    far_serve_lag: float = 0.1   # >= far_tap_lag, at once < far_serve_lag, so a far serve then its bounce isn't taken.
                                 # Widened Dec 23 2026 for IMG_4794 (10 of 12 serves started 0.4-1.6 s early on such sounds).
    quick_tap_sec: float = 0.7   # two near-half crossing sounds this close: the first was a tap or feed, the second the
                                 # serve (no real reply comes back from the same half this fast).
    feed_sec: float = 1.8        # a crossing sound from the receiving half with no serve before it, followed this soon
                                 # by a crossing sound from the serving half: the receivers fed the ball to the server,
                                 # and the second sound is the serve. Both added Dec 23 2026 (IMG_4794 replay: +3 serves).
    fault_db: float = -30.0      # a serve into the net: a loud sound in serve formation with no ball over the net and
    fault_alone: float = 4.0     # no other sound louder than fault_quiet_db within fault_alone s, outside any rally, is a
    fault_quiet_db: float = -36.0  # one-shot rally (serve fault). Added Dec 23 2026 (IMG_4790: 2 of 4 missed serves).


def segment_by_sight(pops: list[dict], p: SightParams | None = None, rp: RallyParams | None = None):
    """Return (clips, dropped). Each pop carries what vision saw right after it:
      cross  - a ball-like track after the sound crosses the net (court y 22) by 4+ ft each side
      fromNear - that track started on the near half (True), far half (False) or unknown (None)
      formation - serve formation: 3+ players at or behind their baseline (or out of view), at most 1 forward
      receiving - the team with a player forward ('A'/'B'), or None
    A rally starts at a crossing sound in serve formation with no other crossing in the quiet_sec before it. If the
    crossing ball came from the receiving team's half, that sound is the return: the serve is the loudest formation
    sound serve_lo..serve_hi s earlier (the net often loses the serve's ball). Between points the ball is bounced,
    collected and fed back; those sounds rarely send a ball across the net from a serve formation."""
    p, rp = p or SightParams(), rp or RallyParams()
    k = []
    for q in sorted(pops, key=lambda q: q["t"]):
        if k and q["t"] - k[-1]["t"] < p.min_shot_gap:
            # keep the one that sent a ball over the net, else the louder
            if (bool(q.get("cross")), q.get("db", 0)) > (bool(k[-1].get("cross")), k[-1].get("db", 0)):
                k[-1] = q
        else:
            k.append(q)
    n = len(k)

    def quiet(i):
        return not any(k[j].get("cross") and 0 < k[i]["t"] - k[j]["t"] <= p.quiet_sec for j in range(max(0, i - 12), i))

    starts = []
    for i in range(n):
        if not (k[i].get("cross") and k[i].get("formation") and quiet(i)):
            continue
        near = k[i].get("fromNear")
        side = None if near is None else ("A" if near else "B")
        if side is None or k[i].get("receiving") is None or side != k[i]["receiving"]:
            nx = k[i + 1] if i + 1 < n else None
            lag, nlag = k[i].get("lag"), (nx or {}).get("lag")
            if (nx and nx["t"] - k[i]["t"] <= p.tap_sec and nx.get("cross") and nx.get("formation")
                    and nx.get("fromNear") == near and lag is not None and nlag is not None
                    and (lag >= p.tap_lag and nlag < p.serve_lag if near else lag >= p.far_tap_lag and nlag < p.far_serve_lag)
                    or nx and near and nx["t"] - k[i]["t"] <= p.quick_tap_sec and nx.get("cross") and nx.get("formation")
                    and nx.get("fromNear") is True):
                starts.append(i + 1)  # a tap or bounce just before the serve: its window caught the serve's ball late
            else:
                starts.append(i)  # the ball came from the serving side: this sound is the serve
            continue
        c = [j for j in range(max(0, i - 6), i) if k[j].get("formation") and p.serve_lo <= k[i]["t"] - k[j]["t"] <= p.serve_hi and quiet(j)]
        nx = k[i + 1] if i + 1 < n else None
        if (not c and nx and nx["t"] - k[i]["t"] <= p.feed_sec and nx.get("cross") and nx.get("formation")
                and nx.get("fromNear") is not None and nx.get("fromNear") != near):
            starts.append(i + 1)  # the receiving team fed the ball over to the server: the next sound is the serve
            continue
        starts.append(max(c, key=lambda j: k[j].get("db", -99)) if c else i)
    starts = sorted(set(starts))
    clips, used = [], set()
    for s in starts:
        if clips and k[s]["t"] <= clips[-1][-1]["t"]:
            continue
        e, last_x = s, s
        while e + 1 < n and k[e + 1]["t"] - k[e]["t"] <= p.max_gap_sec and (e + 1) not in starts:
            e += 1
            if k[e].get("cross"):
                last_x = e
        end = last_x
        for j in range(last_x + 1, min(e, last_x + p.after_cross) + 1):
            if k[j].get("fromNear") is not None and k[j].get("fromNear") == k[end].get("fromNear"):
                break
            end = j
        e = end
        clips.append(k[s:e + 1])
        used.update(range(s, e + 1))
    for i in range(n):  # serve faults into the net: no ball crosses, so nothing above starts a rally there
        q = k[i]
        if (i in used or q.get("cross") or not q.get("formation") or q.get("db", -99) < p.fault_db
                or any(c[0]["t"] - 1 <= q["t"] <= c[-1]["t"] + 3 for c in clips)
                or any(j != i and abs(k[j]["t"] - q["t"]) < p.fault_alone and k[j].get("db", -99) > p.fault_quiet_db for j in range(max(0, i - 15), min(n, i + 15)))):
            continue
        clips.append([q])
        used.add(i)
    clips.sort(key=lambda c: c[0]["t"])
    dropped, cur = [], []
    for i in range(n):
        if i in used:
            if cur:
                dropped.append(cur)
                cur = []
            continue
        if cur and k[i]["t"] - cur[-1]["t"] > p.max_gap_sec:
            dropped.append(cur)
            cur = []
        cur.append(k[i])
    if cur:
        dropped.append(cur)
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    return [mk(g) for g in clips], [mk(g) for g in dropped]


# ---------- rally ends: a small learned check on the last sounds of each rally ----------
# Sounds after a point (the ball fed back, picked up, bounced) often hang on the end of a rally. A boosted-tree model
# trained on John's marked games (pipeline/models/end_trim.json, made by tools/train_end_trim.py) gives each sound the
# chance that it is part of a point; trailing sounds below END_TRIM_MIN are dropped. Uses only what every sound already
# carries (loudness, net crossing, side, formation, spacing), so it costs nothing to run. Dec 23 2026: trained on four
# games (leave-one-game-out ends 62 -> 66 of 99), held-out IMG_4790 ends 12 -> 14 of 26.
END_TRIM_MIN = 0.4


def sound_features(pops: list[dict]) -> list[list[float]]:
    """Per sound (pops sorted by time): the inputs of the end-trim model. Keep in step with tools/train_end_trim.py."""
    import numpy as np
    t = np.array([q["t"] for q in pops], float)
    g = lambda j, k, d: (pops[j].get(k) if 0 <= j < len(pops) else d)
    out = []
    for i, q in enumerate(pops):
        out.append([q.get("db", -60), q.get("rise", 0), q.get("cross") or 0, {True: 1, False: 0}.get(q.get("fromNear"), 0.5),
                    q.get("lag") if q.get("lag") is not None else 2, q.get("formation") or 0,
                    t[i] - t[i - 1] if i else 9, t[i + 1] - t[i] if i + 1 < len(t) else 9,
                    t[i] - t[i - 2] if i > 1 else 9, t[i + 2] - t[i] if i + 2 < len(t) else 9,
                    g(i - 1, "cross", 0) or 0, g(i + 1, "cross", 0) or 0, g(i - 1, "db", -60), g(i + 1, "db", -60),
                    g(i - 1, "formation", 0) or 0, g(i + 1, "formation", 0) or 0,
                    int(np.sum(np.abs(t - t[i]) < 2.5)),
                    sum(bool(pops[j].get("cross")) for j in range(max(0, i - 4), i)),
                    sum(bool(pops[j].get("cross")) for j in range(i + 1, min(len(pops), i + 5)))])
    return out


def tree_model_proba(model: dict, X) -> list[float]:
    """Chance of class 1 from boosted trees saved as JSON ({base, trees: [[node, ...]]}; node = [feature, threshold,
    left, right, value], feature -1 for a leaf). Plain numpy, so processing needs no scikit-learn."""
    import math
    out = []
    for x in X:
        raw = model["base"]
        for tree in model["trees"]:
            n = 0
            while tree[n][0] >= 0:
                f, thr, left, right, _ = tree[n]
                n = left if x[f] <= thr else right
            raw += tree[n][4]
        out.append(1.0 / (1.0 + math.exp(-raw)))
    return out


def trim_ends(clips: list[dict], pops: list[dict], model: dict | None, rp: "RallyParams | None" = None, min_p: float = END_TRIM_MIN) -> int:
    """Drop trailing sounds the model says came after the point (in place). Returns how many were dropped."""
    if not model or not clips:
        return 0
    rp = rp or RallyParams()
    ps = sorted(pops, key=lambda q: q["t"])
    p = dict(zip([q["t"] for q in ps], tree_model_proba(model, sound_features(ps))))
    n = 0
    for c in clips:
        g = c["pops"]
        while len(g) > 1 and p.get(g[-1]["t"], 1.0) < min_p:
            g.pop()
            n += 1
        c["tEnd"] = round(g[-1]["t"] + rp.tail_sec, 2)
    return n


def load_end_model() -> dict | None:
    import json
    import os
    path = os.path.join(os.path.dirname(__file__), "models", "end_trim.json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
