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
