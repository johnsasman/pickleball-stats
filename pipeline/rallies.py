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
    keep_act: float = 0.5         # a clip whose busiest 2 s stay below this is noise, not a rally
    serve_pops: int = 4           # a short quiet clip just before a rally is its serve and return (players upright)
    serve_sec: float = 3.0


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


def segment_with_activity(pops: list[dict], timeline: list, p: ActivityParams | None = None, rp: RallyParams | None = None):
    """Return (clips, dropped). Falls back to sound-only segment() when the timeline is empty or flat."""
    p, rp = p or ActivityParams(), rp or RallyParams()
    act = _act_fn(timeline)
    ps = sorted(pops, key=lambda q: q["t"])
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
        best, t = 0.0, g[0]["t"] - 0.5
        while t <= g[-1]["t"] + 0.5:
            best = max(best, act(t - 1, t + 1))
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
            if ds < p.keep_act and len(d) <= p.serve_pops and d[-1]["t"] - d[0]["t"] <= p.serve_sec and 0 < g[0]["t"] - d[-1]["t"] <= p.serve_sec:
                g = d + g
                used.add(i - 1)
        kept.append(g)
    dropped = [g for i, (g, s) in enumerate(scored) if s < p.keep_act and i not in used]
    mk = lambda g: {"tStart": round(max(0.0, g[0]["t"] - rp.lead_sec), 2), "tEnd": round(g[-1]["t"] + rp.tail_sec, 2), "pops": g}
    return [mk(g) for g in kept if len(g) >= rp.min_pops], [mk(g) for g in dropped]
