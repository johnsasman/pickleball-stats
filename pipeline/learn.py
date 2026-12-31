"""Learn from review corrections.

Every match John reviews leaves three files in Drive:
  Data/matches/<id>.json        what the system guessed
  Data/logs/<id>.debug.json     the raw readings behind the guess (every candidate paddle sound, the serve readings)
  App/corrections/<id>.json     the match after his fixes (written by the web app)

Rallies he reviewed (review.reviewed) are labelled examples. This module compares guesses with fixes, writes an
accuracy report, and refits a few settings, saved to App/model.json and used by the next notebook run:
  - how loud a sound must be to count as a paddle hit (from hits he added and sounds he removed)
  - the timing gaps that separate drives, drops and lobs on the third shot, and dinks
  - how often the video reads the server's side and the server correctly (used when decoding the score)
Each fitted value is blended with the default in proportion to how much evidence there is, so one odd match
can't swing it. Only rallies he actually opened count; matches marked "don't learn" (match.learn == false) are skipped.
It does not retrain the pose model: that needs thousands of labelled frames.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import fields

from .scoring import apply, rally_winner, snapshot, start_state

DEFAULTS = {
    "rise_db": 14.0,
    "drive_max_gap": 0.90, "drop_min_gap": 1.25, "lob_min_gap": 2.30, "dink_min_gap": 1.10,
    "q_server_side": 0.85, "q_server_id": 0.75,
}
# How many labelled examples count as much as the default (more evidence -> the fit takes over).
PRIOR_WEIGHT = {"rise_db": 40, "gaps": 15, "q": 30}
MIN_EXAMPLES = {"rise_db": 25, "third": 8, "dink": 15, "q": 10}


def _read(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _blend(default, fit, n, k):
    return round((n * fit + k * default) / (n + k), 3)


def _merge_players(root: str):
    """A function that rewrites merged duplicate players' ids to the player who was kept (see engine/players.js), so a
    fix saved after a merge isn't counted as a wrong hitter against the file written before it."""
    players = _read(os.path.join(root, "App", "players.json"), []) or []
    to = {p["id"]: p["mergedInto"] for p in players if isinstance(p, dict) and p.get("mergedInto")}

    def final(pid):
        seen = set()
        while pid in to and pid not in seen:
            seen.add(pid)
            pid = to[pid]
        return pid

    def walk(x):
        if isinstance(x, str):
            return final(x)
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {final(k): walk(v) for k, v in x.items()}
        return x
    return walk if to else (lambda x: x)


def labelled_matches(root: str) -> list[dict]:
    """[{id, original, corrected, debug}] for every corrected match that may be learned from."""
    out = []
    cdir = os.path.join(root, "App", "corrections")
    gone = set(_read(os.path.join(root, "App", "deleted.json"), []) or [])
    if not os.path.isdir(cdir):
        return out
    merged = _merge_players(root)
    for f in sorted(os.listdir(cdir)):
        if not f.endswith(".json"):
            continue
        mid = f[:-5]
        corrected = _read(os.path.join(cdir, f))
        original = _read(os.path.join(root, "Data", "matches", f"{mid}.json"))
        if not corrected or not original or mid in gone or corrected.get("learn") is False:
            continue
        debug = _read(os.path.join(root, "Data", "logs", f"{mid}.debug.json"), {}) or {}
        out.append({"id": mid, "original": merged(original), "corrected": merged(corrected), "debug": debug})
    return out


def _pairs(m: dict):
    """(original rally, corrected rally, corrected snapshot) for each reviewed rally, matched by start time."""
    orig = {round(r.get("tStart", -1), 2): r for g in m["original"]["games"] for r in g["rallies"]}
    c = m["corrected"]
    fmt = c.get("format") or {}
    for g in c["games"]:
        st = g.get("start") or {}
        sc = st.get("score") or {}
        s = start_state(c["teams"], st["servingTeam"], st["right"], (sc.get("A", 0), sc.get("B", 0)),
                        st.get("serverNumber", 2), st.get("server"))
        for r in g["rallies"]:
            snap = snapshot(s, c["teams"])
            if (r.get("review") or {}).get("reviewed"):
                yield orig.get(round(r.get("tStart", -1), 2)), r, snap
            w = rally_winner(r)
            if not s.over:
                s = apply(s, w, c["teams"], fmt.get("pointsToWin", 11), fmt.get("winBy", 2))


def _clip_obs(m: dict) -> dict:
    return {round(c.get("tStart", -1), 2): c.get("obs") or {} for c in (m["debug"].get("clips") or [])}


def _threshold(neg, pos):
    """Boundary b between two lists of numbers (neg below, pos above) with the fewest misplaced."""
    cands = sorted(set(neg + pos))
    best = None
    for i in range(len(cands) - 1):
        b = (cands[i] + cands[i + 1]) / 2
        err = sum(x >= b for x in neg) + sum(x < b for x in pos)
        if best is None or err < best[0]:
            best = (err, b)
    return None if best is None else best[1]


def fit(matches: list[dict]) -> tuple[dict, dict]:
    """Return (settings, report)."""
    report = {"matches": [], "examples": {}}
    sounds_pos, sounds_neg, hits_unheard = [], [], 0
    gaps = {"drive": [], "drop": [], "lob": []}
    dink_gaps, nondink_gaps = [], []
    side_ok = side_n = id_ok = id_n = 0
    for m in matches:
        obs_by_t = _clip_obs(m)
        cands = m["debug"].get("candidates") or m["debug"].get("pops") or []
        acc = {"rallies": 0, "winner": 0, "shotCount": 0, "hitters": 0, "hittersN": 0, "third": 0, "thirdN": 0}
        for o, c, snap in _pairs(m):
            acc["rallies"] += 1
            if o is None:
                continue
            ow, cw = rally_winner(o), rally_winner(c)
            acc["winner"] += ow == cw
            acc["shotCount"] += len(o.get("shots") or []) == len(c.get("shots") or [])
            if len(o.get("shots") or []) == len(c.get("shots") or []):
                for a, b in zip(o["shots"], c["shots"]):
                    if b.get("hitter"):
                        acc["hittersN"] += 1
                        acc["hitters"] += a.get("hitter") == b.get("hitter")
            cs = c.get("shots") or []
            if len(cs) >= 3 and cs[2].get("type") in gaps:
                acc["thirdN"] += 1
                acc["third"] += len(o.get("shots") or []) >= 3 and o["shots"][2].get("type") == cs[2]["type"]
            # Paddle sounds: candidates near a true hit are hits, the rest in the rally window are not.
            times = [s["t"] for s in cs if s.get("t") is not None and s.get("tFrom") != "guess"]
            lo, hi = c.get("tStart", 0) - 0.5, c.get("tEnd", c.get("tStart", 0)) + 0.5
            near = [p for p in cands if lo <= p["t"] <= hi and "rise" in p]
            for p in near:
                (sounds_pos if any(abs(p["t"] - t) <= 0.3 for t in times) else sounds_neg).append(p["rise"])
            hits_unheard += sum(1 for t in times if not any(abs(p["t"] - t) <= 0.3 for p in near))
            # Shot-type timing (only gaps between two real hit times)
            tt = [s.get("t") if s.get("tFrom") != "guess" else None for s in cs]
            if len(cs) >= 4 and tt[2] is not None and tt[3] is not None and cs[2].get("type") in gaps:
                gaps[cs[2]["type"]].append(tt[3] - tt[2])
            for k in range(3, len(cs) - 1):
                if tt[k - 1] is None or tt[k] is None or tt[k + 1] is None:
                    continue
                g = min(tt[k] - tt[k - 1], tt[k + 1] - tt[k])
                (dink_gaps if cs[k].get("type") == "dink" else nondink_gaps).append(g)
            # Serve readings vs the corrected serve situation
            ob = obs_by_t.get(round(c.get("tStart", -1), 2), {})
            if ob.get("serverSide"):
                side_n += 1
                side_ok += ob["serverSide"] == snap["serverSide"]
            if ob.get("server"):
                id_n += 1
                id_ok += ob["server"] == snap["server"]
        pct = lambda a, n: round(100 * a / n) if n else None
        report["matches"].append({"id": m["id"], "reviewedRallies": acc["rallies"], "winnerRightPct": pct(acc["winner"], acc["rallies"]),
                                  "shotCountRightPct": pct(acc["shotCount"], acc["rallies"]), "hittersRightPct": pct(acc["hitters"], acc["hittersN"]),
                                  "thirdShotTypeRightPct": pct(acc["third"], acc["thirdN"])})

    s = dict(DEFAULTS)
    ex = report["examples"]
    ex["sounds"] = {"hits": len(sounds_pos), "notHits": len(sounds_neg), "hitsNotHeardAtAll": hits_unheard}
    if len(sounds_pos) >= MIN_EXAMPLES["rise_db"] and sounds_neg:
        b = _threshold(sounds_neg, sounds_pos)
        if b is not None:
            s["rise_db"] = _blend(DEFAULTS["rise_db"], b, len(sounds_pos) + len(sounds_neg), PRIOR_WEIGHT["rise_db"])
    ex["thirdShots"] = {k: len(v) for k, v in gaps.items()}
    if len(gaps["drive"]) >= MIN_EXAMPLES["third"] and len(gaps["drop"]) >= MIN_EXAMPLES["third"]:
        b = _threshold(gaps["drive"], gaps["drop"])
        n = len(gaps["drive"]) + len(gaps["drop"])
        s["drive_max_gap"] = _blend(DEFAULTS["drive_max_gap"], b - 0.1, n, PRIOR_WEIGHT["gaps"])
        s["drop_min_gap"] = _blend(DEFAULTS["drop_min_gap"], b + 0.1, n, PRIOR_WEIGHT["gaps"])
    if len(gaps["lob"]) >= 3 and len(gaps["drop"]) >= MIN_EXAMPLES["third"]:
        b = _threshold(gaps["drop"], gaps["lob"])
        s["lob_min_gap"] = _blend(DEFAULTS["lob_min_gap"], b, len(gaps["lob"]) + len(gaps["drop"]), PRIOR_WEIGHT["gaps"])
    # Keep the timing rules in a sensible order: drive < drop < lob.
    s["drive_max_gap"] = min(s["drive_max_gap"], s["drop_min_gap"] - 0.1)
    s["lob_min_gap"] = max(s["lob_min_gap"], s["drop_min_gap"] + 0.3)
    ex["dinks"] = {"dinks": len(dink_gaps), "other": len(nondink_gaps)}
    if len(dink_gaps) >= MIN_EXAMPLES["dink"] and len(nondink_gaps) >= MIN_EXAMPLES["dink"]:
        b = _threshold(nondink_gaps, dink_gaps)
        s["dink_min_gap"] = _blend(DEFAULTS["dink_min_gap"], b, len(dink_gaps) + len(nondink_gaps), PRIOR_WEIGHT["gaps"])
    ex["serveReadings"] = {"serverSide": side_n, "server": id_n}
    if side_n >= MIN_EXAMPLES["q"]:
        s["q_server_side"] = min(0.97, max(0.55, _blend(DEFAULTS["q_server_side"], side_ok / side_n, side_n, PRIOR_WEIGHT["q"])))
    if id_n >= MIN_EXAMPLES["q"]:
        s["q_server_id"] = min(0.95, max(0.4, _blend(DEFAULTS["q_server_id"], id_ok / id_n, id_n, PRIOR_WEIGHT["q"])))
    report["readingAccuracy"] = {"serverSidePct": round(100 * side_ok / side_n) if side_n else None,
                                 "serverPct": round(100 * id_ok / id_n) if id_n else None}
    return s, report


def update(root: str) -> dict | None:
    """Refit from all corrections and save App/model.json. Returns the model, or None when there is nothing to learn from."""
    matches = labelled_matches(root)
    if not matches:
        return None
    settings, report = fit(matches)
    model = {
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "basedOn": {"matches": [m["id"] for m in matches], "reviewedRallies": sum(x["reviewedRallies"] for x in report["matches"])},
        "settings": settings, "defaults": DEFAULTS, "report": report,
    }
    os.makedirs(os.path.join(root, "App"), exist_ok=True)
    with open(os.path.join(root, "App", "model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)
    return model


def apply_settings(model: dict | None, pop_params, infer_params):
    """Copy learned settings onto the parameter objects (only fields they have)."""
    if not model:
        return []
    changed = []
    for obj in (pop_params, infer_params):
        names = {f.name for f in fields(obj)}
        for k, v in (model.get("settings") or {}).items():
            if k in names and getattr(obj, k) != v:
                changed.append(f"{k} {getattr(obj, k)} -> {v}")
                setattr(obj, k, v)
    return changed


def describe(model: dict) -> list[str]:
    lines = [f"Learning from {len(model['basedOn']['matches'])} reviewed match(es), {model['basedOn']['reviewedRallies']} reviewed rallies."]
    for m in model["report"]["matches"]:
        bits = [f"winners {m['winnerRightPct']}%" if m["winnerRightPct"] is not None else None,
                f"shot counts {m['shotCountRightPct']}%" if m["shotCountRightPct"] is not None else None,
                f"hitters {m['hittersRightPct']}%" if m["hittersRightPct"] is not None else None,
                f"third-shot types {m['thirdShotTypeRightPct']}%" if m["thirdShotTypeRightPct"] is not None else None]
        lines.append(f"  {m['id']}: {m['reviewedRallies']} reviewed; system had right: " + (", ".join(b for b in bits if b) or "n/a"))
    ex = model["report"]["examples"]
    lines.append(f"  Labelled sounds: {ex['sounds']['hits']} hits, {ex['sounds']['notHits']} not hits; third shots {ex['thirdShots']}.")
    changed = [f"{k} {model['defaults'][k]} -> {v}" for k, v in model["settings"].items() if v != model["defaults"][k]]
    lines.append("  Settings changed from defaults: " + (", ".join(changed) if changed else "none yet (needs more reviewed rallies)."))
    lines.append("  These are rates on reviewed rallies only, which are mostly the ones the system flagged, so they understate overall accuracy.")
    return lines
