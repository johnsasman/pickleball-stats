"""Turn detected rallies (pops + what the video saw) into a scored match file.

The key idea: who serves next tells you who won the rally. If the same player serves again, the servers won;
if the partner serves, server 1 lost; if the other team serves, it was a side-out. The video gives a noisy
reading of the serving team, the server and who stands on the right for every rally. A decoder searches all
the score sequences the rules allow and keeps the one that best explains those readings. It can also decide
that a clip was not a real rally (warm-up, a ball from the next court) or that a rally was missed entirely.

Once each rally's winner is known, the last good shot follows from the shot count:
the team that hit the last shot either won (a winner) or lost (that shot was the error).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from .identity import apply_mapping
from .scoring import State, apply, other, snapshot, start_record, start_state


@dataclass
class InferParams:
    p_junk: float = 0.02          # prior that a detected clip is not a real rally
    p_missed: float = 0.08        # prior that a real rally was missed entirely before a clip
    q_server_id: float = 0.75     # how often the video names the right server, when it names one
    q_right: float = 0.80         # how often it gets who stands on the right
    q_server_side: float = 0.85   # how often it gets which side the server stands on
    beam: int = 1500
    drop_min_gap: float = 1.25    # shot 3 to shot 4 longer than this: drop
    drive_max_gap: float = 0.90   # shorter than this: drive
    lob_min_gap: float = 2.30     # longer than this: lob
    dink_min_gap: float = 1.10    # both gaps around a shot at least this: dink
    speedup_max_gap: float = 0.60 # a fast shot right after a dink: speed-up
    flag_below: float = 0.70          # flag a rally when the hitters or shot count are less sure than this
    flag_ending_below: float = 0.85   # or when the rally's winner is less sure than this


def _log(x):
    return math.log(max(x, 1e-9))


def emission(obs: dict | None, snap: dict, teams: dict, p: InferParams) -> float:
    """Log-likelihood ratio of the video's reading of a rally's serve, given the true serve situation."""
    if not obs:
        return 0.0
    lr = 0.0
    t = obs.get("servingTeam")
    if t:
        q = min(max(obs.get("servingTeamConf", 0.7), 0.5), 0.97)
        lr += _log(q / 0.5) if t == snap["servingTeam"] else _log((1 - q) / 0.5)
    side = obs.get("serverSide")
    if side:
        lr += _log(p.q_server_side / 0.5) if side == snap["serverSide"] else _log((1 - p.q_server_side) / 0.5)
    s = obs.get("server")
    if s:
        lr += _log(p.q_server_id / 0.25) if s == snap["server"] else _log((1 - p.q_server_id) / 3 / 0.25)
    for team, pid in (obs.get("right") or {}).items():
        if pid:
            q = min(max((obs.get("lookConf") or {}).get(team, p.q_right), 0.5), 0.95)
            lr += _log(q / 0.5) if pid == snap["right"][team] else _log((1 - q) / 0.5)
    return lr


def _starts(teams):
    for serving in "AB":
        for ra in teams["A"]:
            for rb in teams["B"]:
                yield serving, {"A": ra, "B": rb}


def decode(clips: list[dict], setup: dict, p: InferParams | None = None) -> list[dict]:
    return decode_scored(clips, setup, p)[0]


def decode_scored(clips: list[dict], setup: dict, p: InferParams | None = None) -> tuple[list[dict], float]:
    """Return one action per clip: {'kind': 'junk'} or {'kind': 'real', 'winner', 'hidden': [...], 'newGame': start|None}."""
    p = p or InferParams()
    teams = setup["teams"]
    fmt = {"pointsToWin": 11, "winBy": 2, "gamesToWin": 2, **(setup.get("format") or {})}
    ptw, wb, gtw = fmt["pointsToWin"], fmt["winBy"], fmt["gamesToWin"]
    fg = setup.get("firstGameStart")
    if fg and not setup.get("midGame"):
        nodes = {((), start_state(teams, fg["servingTeam"], fg["right"])): (0.0, None, None)}  # key -> (logp, prev key, action)
    else:
        # The video starts mid-game. Who stands where is worked out from the video. The score can't be: only its
        # parity shows in the positions. So use the score call entered at setup ("4-2-1", serving team first) if
        # there is one, otherwise allow any score (then only the answer key can pin it down).
        mg = setup.get("midGameStart") or {}
        call = [int(x) for x in str(mg.get("call") or "").replace(" ", "").split("-") if x.isdigit()]
        nodes = {}
        # The server and the receiver on the right (if entered) pin down who is who; the appearance labels alone
        # can't, because nothing in the video says which of two partners is which player.
        want_server = mg.get("server")
        want_serving = mg.get("servingTeam") or next((t for t in "AB" if want_server in teams[t]), None)
        recv_right = mg.get("receiverRight")
        for serving, right in _starts(teams):
            if want_serving and serving != want_serving:
                continue
            recv = "B" if serving == "A" else "A"
            if recv_right and recv_right in teams[recv] and right[recv] != recv_right:
                continue
            for number in (1, 2):
                if len(call) == 3 and number != call[2]:
                    continue
                for server in teams[serving]:
                    if want_server and server != want_server:
                        continue
                    for a in range(ptw):
                        for b in range(ptw):
                            mine, theirs = (a, b) if serving == "A" else (b, a)
                            if len(call) >= 2 and (mine, theirs) != (call[0], call[1]):
                                continue
                            nodes[((), start_state(teams, serving, right, (a, b), number, server))] = (0.0, None, None)
    history = []
    for clip in clips:
        obs = clip.get("obs")
        new = {}
        seen = bool(obs and (obs.get("servingTeam") or obs.get("server") or obs.get("serverSide")))
        # A clip where the video saw no serve set-up is as likely noise as a rally.
        junk_prior = _log(p.p_junk if seen else 0.2)
        real_prior = _log(1 - p.p_junk if seen else 0.8)

        def push(key, lp, prev, act):
            if key not in new or new[key][0] < lp:
                new[key] = (lp, prev, act)

        for key, (lp, _, _) in nodes.items():
            done, s = key
            push(key, lp + junk_prior, key, {"kind": "junk"})
            wins = {t: sum(1 for g in done if (g[0] > g[1]) == (t == "A")) for t in "AB"}
            if s.over and max(wins.values()) >= gtw:
                continue  # match over: only junk from here
            # candidate states the real rally could be served from
            pre = [(done, s, [], 0.0)]
            if history and not s.over:  # a rally the audio missed, just before this clip
                for w in ("servers", "receivers"):
                    h = apply(s, w, teams, ptw, wb)
                    pre.append((done + ((h.score,) if h.over else ()), h, [w], _log(p.p_missed / 2)))
                pre[0] = (done, s, [], _log(1 - p.p_missed))
            cands = []
            for d, st, hidden, prior in pre:
                if st.over:
                    w2 = {t: sum(1 for g in d if (g[0] > g[1]) == (t == "A")) for t in "AB"}
                    if max(w2.values()) >= gtw:
                        continue
                    for serving, right in _starts(teams):
                        cands.append((d, start_state(teams, serving, right), {"newGame": (serving, right), "hidden": hidden}, prior + _log(1 / 8)))
                else:
                    cands.append((d, st, {"newGame": None, "hidden": hidden}, prior))
            for d, st, extra, prior in cands:
                snap = snapshot(st, teams)
                e = emission(obs, snap, teams, p)
                for w in ("servers", "receivers"):
                    ns = apply(st, w, teams, ptw, wb)
                    nd = d + ((ns.score,) if ns.over else ())
                    ns_key = (nd, ns)
                    push(ns_key, lp + real_prior + prior + e + _log(0.5), key, {"kind": "real", "winner": w, **extra})
        if len(new) > p.beam:
            new = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[: p.beam])
        history.append(new)
        nodes = new

    # Final scoring: prefer finished games, and the answer key when there is one.
    key_scores = [tuple(x) for x in ((setup.get("answerKey") or {}).get("scores") or [])]

    def final_bonus(key):
        done, s = key
        if key_scores:
            got = list(done) + ([] if s.over or s.score == (0, 0) else [s.score])
            miss = sum(1 for i in range(max(len(got), len(key_scores)))
                       if i >= len(got) or i >= len(key_scores) or tuple(got[i]) != key_scores[i])
            return -8.0 * miss
        wins = {t: sum(1 for g in done if (g[0] > g[1]) == (t == "A")) for t in "AB"}
        return 3.0 if max(wins.values()) >= gtw else (1.0 if s.over else 0.0)

    if not history:
        return [], 0.0
    best = max(history[-1], key=lambda k: history[-1][k][0] + final_bonus(k))
    best_score = history[-1][best][0] + final_bonus(best)
    first = None
    actions = []
    for i in range(len(history) - 1, -1, -1):
        lp, prev, act = history[i][best]
        actions.append(act)
        best = prev
        first = prev
    actions.reverse()
    if actions:
        actions[0] = {**actions[0], "startState": first[1]}
    return actions, best_score


# ---------- building the match file ----------

def _to_players(d: dict, snap: dict, teams: dict) -> dict:
    """Video readings keyed by court slot ("A:right") become keyed by player, using who the scoring says
    started the rally on that side. Readings already keyed by player pass through."""
    out = {}
    for k, v in (d or {}).items():
        if ":" in k:
            team, side = k.split(":")
            r = snap["right"][team]
            k = r if side == "right" else next(p for p in teams[team] if p != r)
        out[k] = v
    return out


def _slot_names(snap, teams):
    out = {}
    for team in "AB":
        r = snap["right"][team]
        out[f"{team}:right"] = r
        out[f"{team}:left"] = next(p for p in teams[team] if p != r)
    return out


def _hitter(team_pids, shot_obs):
    if not shot_obs:
        return None, 0.0
    sp = {pid: v for pid, v in shot_obs.get("speeds", {}).items() if pid in team_pids}
    if not sp:
        return None, 0.0
    ranked = sorted(sp.items(), key=lambda kv: -kv[1])
    top, v = ranked[0]
    v2 = ranked[1][1] if len(ranked) > 1 else 0.0
    sep = 0.6 if len(ranked) == 1 else min(0.95, 0.5 + (v - v2) / max(v, 1e-6) * 0.5)
    conf = sep * shot_obs.get("idConf", {}).get(top, 0.7)
    return top, round(conf, 2)


def shot_types(times: list[float], p: InferParams) -> list[str | None]:
    n = len(times)
    gaps = [times[i + 1] - times[i] for i in range(n - 1)]
    types: list[str | None] = [None] * n
    if n >= 4:
        g = gaps[2]
        types[2] = "lob" if g >= p.lob_min_gap else "drop" if g >= p.drop_min_gap else "drive" if g <= p.drive_max_gap else None
    for k in range(3, n):  # 0-based index k is shot k+1; dinks and speed-ups start at shot 4
        before = gaps[k - 1]
        after = gaps[k] if k < n - 1 else None
        if before < p.dink_min_gap:
            continue  # this shot answered a fast ball
        if after is None or after >= p.dink_min_gap:
            types[k] = "dink"
        elif after <= p.speedup_max_gap and k >= 4 and types[k - 1] == "dink":
            types[k] = "speedup"  # a soft exchange, then this ball comes back fast
    return types


def build_rally(clip, snap, winner, teams, p: InferParams, next_check: float) -> dict:
    pops = clip["pops"]
    obs = clip.get("obs") or {}
    sobs = obs.get("shots") or []
    n = len(pops)
    serving, receiving = snap["servingTeam"], snap["receivingTeam"]
    W = serving if winner == "servers" else receiving
    types = shot_types([q["t"] for q in pops], p)
    shots, hconf, parity_bad = [], {}, 0
    for k in range(1, n + 1):
        team = serving if k % 2 else receiving
        so = sobs[k - 1] if k - 1 < len(sobs) else None
        if so:
            so = {**so, "speeds": _to_players(so.get("speeds"), snap, teams), "wings": _to_players(so.get("wings"), snap, teams),
                  "sides": _to_players(so.get("sides"), snap, teams) or {pid: slot.split(":")[1] for slot, pid in _slot_names(snap, teams).items()}}
        if k == 1:
            h, c = snap["server"], 0.95
        elif k == 2:
            h, c = snap["returner"], 0.95
        else:
            h, c = _hitter(teams[team], so)
        if so and so.get("speeds") and k >= 3:
            fastest = max(so["speeds"], key=so["speeds"].get)
            if fastest not in teams[team] and so["speeds"][fastest] > 1.5 * max([so["speeds"].get(x, 0) for x in teams[team]] + [1e-6]):
                parity_bad += 1
        hconf[k] = c
        side = snap["serverSide"] if k <= 2 else ((so or {}).get("sides") or {}).get(h)
        shots.append({"n": k, "t": pops[k - 1]["t"], "hitter": h, "type": types[k - 1],
                      "wing": ((so or {}).get("wings") or {}).get(h), "courtSide": side})
    last_team = serving if n % 2 else receiving
    last = shots[-1]["hitter"]
    if last_team == W:
        lgs, ending = n, {"type": "winner", "player": last, "missLocation": None}
    else:
        lgs = n - 1
        ending = {"type": "serve_fault" if n == 1 else "unforced_error", "player": last, "missLocation": None}
    conf = {
        "ending": round(next_check, 2),
        "hitters": round(hconf.get(n, 0.0) if n >= 3 else 0.95, 2),
        "shots": 0.5 if parity_bad else 0.85,
    }
    return {
        "tStart": clip["tStart"], "tEnd": clip["tEnd"], "shots": shots, "lastGoodShot": lgs, "ending": ending,
        "confidence": conf, "review": {"flagged": conf["ending"] < p.flag_ending_below or min(conf["hitters"], conf["shots"]) < p.flag_below,
                   "edited": False, "reviewed": False},
    }


def _margins(seq, teams, fmt, p: InferParams, has_key: bool, depth: int = 3) -> list[float]:
    """How much better the chosen winner of each rally explains the video than the best local alternative.

    For rally j we flip its winner and let the next few rallies take any winners, looking for a detour that
    rejoins the chosen score sequence. Classic case: "server 1 loses, then server 2 wins" and "server 1 wins,
    then loses" end in the same place; only who served the middle rally tells them apart.
    Returns a log-likelihood margin per entry (big = sure).
    """
    ptw, wb = fmt["pointsToWin"], fmt["winBy"]
    em = [emission(e["obs"], snapshot(e["state"], teams), teams, p) for e in seq]
    out = [6.0] * len(seq)

    def found(j, end, sc):  # a detour over rallies j..end-1 that scores sc relative to the chosen path
        for m in range(j, min(end, len(seq))):
            out[m] = min(out[m], -sc)

    for j, e in enumerate(seq):
        flip = "receivers" if e["winner"] == "servers" else "servers"
        frontier = [(apply(e["state"], flip, teams, ptw, wb), 0.0)]
        for k in range(1, depth + 1):
            i = j + k
            nxt = []
            for st, sc in frontier:
                if i >= len(seq):  # ran off the end of the video
                    if not has_key and not st.over:
                        found(j, i, sc)
                    continue
                if seq[i]["newGame"]:
                    continue  # don't follow detours across games
                if st == seq[i]["state"]:
                    found(j, i, sc)
                    continue
                if st.over:
                    continue
                gain = emission(seq[i]["obs"], snapshot(st, teams), teams, p) - em[i]
                for w in ("servers", "receivers"):
                    nxt.append((apply(st, w, teams, ptw, wb), sc + gain))
            frontier = nxt
            if not frontier:
                break
    return out


def build_match(clips: list[dict], setup: dict, actions: list[dict], p: InferParams | None = None) -> tuple[dict, dict]:
    p = p or InferParams()
    teams = setup["teams"]
    fmt = {"pointsToWin": 11, "winBy": 2, "gamesToWin": 2, **(setup.get("format") or {})}
    s = actions[0]["startState"] if actions and actions[0].get("startState") else start_state(teams, setup["firstGameStart"]["servingTeam"], setup["firstGameStart"]["right"])
    s0 = s
    has_key = bool((setup.get("answerKey") or {}).get("scores"))
    ignored, seq = [], []
    # 1) the chosen sequence of rallies, with the scoring state before each
    for clip, act in zip(clips, actions):
        if act["kind"] == "junk":
            ignored.append({"tStart": clip["tStart"], "tEnd": clip["tEnd"], "pops": len(clip["pops"])})
            continue
        for w in act["hidden"]:
            seq.append({"clip": clip, "state": s, "winner": w, "obs": None, "hidden": True, "newGame": None})
            s = apply(s, w, teams, fmt["pointsToWin"], fmt["winBy"])
        if act["newGame"]:
            serving, right = act["newGame"]
            s = start_state(teams, serving, right)
        seq.append({"clip": clip, "state": s, "winner": act["winner"], "obs": clip.get("obs"), "hidden": False, "newGame": act["newGame"]})
        s = apply(s, act["winner"], teams, fmt["pointsToWin"], fmt["winBy"])
    margins = _margins(seq, teams, fmt, p, has_key)
    # 2) the rallies themselves
    games = [{"start": start_record(s0), "rallies": []}]
    missed = 0
    for e, mg in zip(seq, margins):
        if e["newGame"]:
            serving, right = e["newGame"]
            games.append({"start": {"servingTeam": serving, "right": dict(right)}, "rallies": []})
        snap = snapshot(e["state"], teams)
        clip = e["clip"]
        if e["hidden"]:
            missed += 1
            w = e["winner"]
            games[-1]["rallies"].append({
                "tStart": clip["tStart"], "tEnd": clip["tStart"],
                "shots": [{"n": 1, "t": clip["tStart"], "hitter": snap["server"], "type": None, "wing": None, "courtSide": snap["serverSide"]}],
                "lastGoodShot": 1 if w == "servers" else 0,
                "ending": {"type": "winner" if w == "servers" else "serve_fault", "player": snap["server"], "missLocation": None},
                "confidence": {"ending": 0.2}, "review": {"flagged": True, "edited": False, "reviewed": False},
                "note": "The scoring says a rally happened here that the audio missed. Fill in what happened.",
            })
            continue
        conf = min(0.97, 1 / (1 + math.exp(-mg)))
        games[-1]["rallies"].append(build_rally(clip, snap, e["winner"], teams, p, conf))
    if not games[-1]["rallies"] and len(games) > 1:
        games.pop()
    match = {k: setup[k] for k in ("id", "date", "startTime", "venue", "temperatureF", "teams", "shirts", "cameraSide", "answerKey") if k in setup}
    match["format"] = fmt
    match["video"] = setup.get("video")
    match["status"] = "processed"
    match["games"] = games
    flagged = sum(r["review"]["flagged"] for g in games for r in g["rallies"])
    summary = {"clips": len(clips), "rallies": sum(len(g["rallies"]) for g in games), "games": len(games),
               "ignoredClips": len(ignored), "missedRallies": missed, "flagged": flagged, "ignored": ignored}
    return match, summary


def infer_match(clips: list[dict], setup: dict, p: InferParams | None = None) -> tuple[dict, dict]:
    p = p or InferParams()
    teams = setup["teams"]
    if any("rightLook" in (c.get("obs") or {}) for c in clips):
        # Which "look" is which player is unknown: try all four pairings and keep the one the rules like best.
        best = None
        for a0 in teams["A"]:
            for b0 in teams["B"]:
                apply_mapping(clips, teams, {"A": a0, "B": b0})
                actions, score = decode_scored(clips, setup, p)
                if best is None or score > best[0]:
                    best = (score, {"A": a0, "B": b0}, actions)
        apply_mapping(clips, teams, best[1])
        match, summary = build_match(clips, setup, best[2], p)
        summary["looks"] = best[1]
        return match, summary
    return build_match(clips, setup, decode(clips, setup, p), p)


def params_dict(p: InferParams) -> dict:
    return asdict(p)
