"""Tell the two partners on each team apart by how they look, without shirt colors set up in advance.

At every serve the video sees each team's two players in their left/right slots. Each player gets an
appearance vector (torso and leg colors). Within a match, partners almost always look different somehow, so we
split each team's sightings into two consistent "looks" (look 0 and look 1). Which look is which player is not
known yet: infer.py tries both ways and keeps the one that fits the scoring rules best.

Clips get obs["rightLook"] = {"A": 0|1, "B": 0|1} (which look stood on the right) and obs["lookConf"].
"""
from __future__ import annotations

import numpy as np


def _vec(look):
    return None if look is None else np.asarray(look, dtype=float)


def label_looks(clips: list[dict], iters: int = 6) -> dict:
    """Adds rightLook/lookConf to each clip's obs. Returns a small report per team."""
    report = {}
    for team in "AB":
        pairs = []  # (clip index, right vector, left vector)
        for i, c in enumerate(clips):
            look = (c.get("obs") or {}).get("look") or {}
            r, l = _vec(look.get(f"{team}:right")), _vec(look.get(f"{team}:left"))
            if r is not None and l is not None:
                pairs.append((i, r, l))
        if len(pairs) < 2:
            report[team] = {"sightings": len(pairs)}
            continue
        # start from the first sighting, then alternate: assign each rally's pair to the closer arrangement, re-average
        m0, m1 = pairs[0][1].copy(), pairs[0][2].copy()
        assign = {}
        for _ in range(iters):
            s0, s1, n = np.zeros_like(m0), np.zeros_like(m1), 0
            for i, r, l in pairs:
                keep = np.linalg.norm(r - m0) + np.linalg.norm(l - m1)
                swap = np.linalg.norm(r - m1) + np.linalg.norm(l - m0)
                right_look = 0 if keep <= swap else 1
                margin = abs(keep - swap) / (keep + swap + 1e-6)
                assign[i] = (right_look, margin)
                a, b = (r, l) if right_look == 0 else (l, r)
                s0 += a; s1 += b; n += 1
            m0, m1 = s0 / n, s1 / n
        sep = float(np.linalg.norm(m0 - m1))
        for i, (rl, margin) in assign.items():
            obs = clips[i]["obs"]
            obs.setdefault("rightLook", {})[team] = rl
            # how sure: a clear margin on this rally and partners that look different overall
            conf = float(min(0.95, 0.5 + margin * 2) * min(1.0, sep / 20)) if sep > 0 else 0.5
            if (obs.get("lookFrom") or {}).get(team):
                conf *= 0.85  # looks taken after the serve (see vision.analyze_rally)
            obs.setdefault("lookConf", {})[team] = round(conf, 2)
        _lock_sides(clips, team, m0, m1)
        report[team] = {"sightings": len(pairs), "separation": round(sep, 1)}
    return report


def _lock_sides(clips: list[dict], team: str, m0, m1, min_margin: float = 0.12) -> None:
    """Follow each team's left/right through every rally, so hits go to whoever is really on that side.

    Partners keep their sides through almost every point. The exception is planned (stacking: they switch right
    after the serve or return) or rare (a lob chase). So the arrangement starts as it was at the serve and only flips
    when two hits in a row clearly show the partners the other way round. Each shot gets
    obs["shots"][k]["swapped"][team] = True when the partners stand opposite to how they stood at the serve.
    """
    for c in clips:
        obs = c.get("obs") or {}
        shots = obs.get("shots") or []
        serve_rl = (obs.get("rightLook") or {}).get(team)
        if serve_rl is None or not shots:
            continue
        mr, ml = (m0, m1) if serve_rl == 0 else (m1, m0)  # who was on the right / left at the serve
        reads = []
        for so in shots:
            lk = so.get("looks") or {}
            r, l = _vec(lk.get(f"{team}:right")), _vec(lk.get(f"{team}:left"))
            if r is None or l is None:
                reads.append(None)
                continue
            keep = np.linalg.norm(r - mr) + np.linalg.norm(l - ml)
            swap = np.linalg.norm(r - ml) + np.linalg.norm(l - mr)
            margin = abs(keep - swap) / (keep + swap + 1e-6)
            reads.append(None if margin < min_margin else bool(swap < keep))
        state = False
        out = []
        for k in range(len(shots)):
            if k >= 2 and reads[k] is not None and reads[k] != state:
                nxt = next((x for x in reads[k + 1:] if x is not None), None)
                if nxt == reads[k]:
                    state = reads[k]
            out.append(state if k >= 2 else False)
        for so, sw in zip(shots, out):
            so.setdefault("swapped", {})[team] = sw


def apply_mapping(clips: list[dict], teams: dict, mapping: dict) -> None:
    """mapping = {"A": pid wearing look 0, "B": ...}. Fills obs["right"] (player on the right per team),
    which the decoder scores against the rules."""
    for c in clips:
        obs = c.get("obs")
        if not obs or "rightLook" not in obs:
            continue
        right = {}
        for team, look in obs["rightLook"].items():
            p0 = mapping[team]
            p1 = next(p for p in teams[team] if p != p0)
            right[team] = p0 if look == 0 else p1
        obs["right"] = right
        # The server's identity follows from who is on the right plus the server's side, so it is not added again.
