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
