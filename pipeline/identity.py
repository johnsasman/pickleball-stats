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
        _lock_sides(clips, team, _end_refs(clips, pairs, assign, m0, m1))
        report[team] = {"sightings": len(pairs), "separation": round(sep, 1)}
    return report


MIN_END = 5       # rallies needed at one end to learn how the partners look there
SWAP_READS = 3    # hits read after the partners change sides, at least ...
SWAP_SHARE = 0.8  # ... and this share of them, to the end of the rally, must show them the other way round


def _end_refs(clips: list[dict], pairs: list, assign: dict, m0, m1) -> dict:
    """{flipped: (look 0, look 1)}: how the partners look at each end. The same clothes read differently near the camera
    (sun, a player partly out of the picture) and across the net, so each end gets its own averages when it has enough
    rallies."""
    out = {}
    for f in (False, True):
        g = [((r, l) if assign[i][0] == 0 else (l, r)) for i, r, l in pairs if bool(clips[i]["obs"].get("flipped")) == f]
        out[f] = (np.median([a for a, _ in g], 0), np.median([b for _, b in g], 0)) if len(g) >= MIN_END else (m0, m1)
    return out


def _lock_sides(clips: list[dict], team: str, refs: dict, min_margin: float = 0.12) -> None:
    """Follow each team's left/right through every rally, so hits go to whoever is really on that side.

    Partners keep their sides through almost every point. The exception is planned (stacking: they switch right
    after the serve or return) or rare (a lob chase). So the arrangement stays as it was at the serve unless nearly all
    the readable hits from some point to the end of the rally show the partners the other way round, and most hits
    before it did not (Dec 30: two hits
    in a row used to be enough, and on 6 marked games all 7 changes it made were wrong). Each shot gets
    obs["shots"][k]["swapped"][team] = True when the partners stand opposite to how they stood at the serve.
    """
    for c in clips:
        obs = c.get("obs") or {}
        shots = obs.get("shots") or []
        serve_rl = (obs.get("rightLook") or {}).get(team)
        if serve_rl is None or not shots:
            continue
        m0, m1 = refs[bool(obs.get("flipped"))]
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
        at = None  # the first hit after a change of sides
        for k in range(2, len(shots)):
            rest, was = ([x for x in part if x is not None] for part in (reads[k:], reads[:k]))
            # the hits before it must show the sides of the serve, or the look at the serve was simply misread
            if reads[k] and sum(was) < len(was) / 2 and len(rest) >= SWAP_READS and sum(rest) >= SWAP_SHARE * len(rest):
                at = k
                break
        out = [at is not None and k >= at for k in range(len(shots))]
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
