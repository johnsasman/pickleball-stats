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
from functools import lru_cache

from . import miss, who
from .ending import decide, load_model, load_reach_model, place_miss
from .court import NET_Y
from .identity import apply_mapping
from . import shottype
from .setup_error import is_setup
from .scoring import State, apply, other, snapshot, start_record, start_state

KITCHEN = 7.0  # feet from the net to the kitchen line
ending_model = lru_cache(maxsize=1)(load_model)
reach_model = lru_cache(maxsize=1)(load_reach_model)
miss_model = lru_cache(maxsize=1)(miss.load_model)


@dataclass
class InferParams:
    p_junk: float = 0.02          # prior that a detected clip is not a real rally
    p_missed: float = 0.08        # prior that a real rally was missed entirely before a clip
    p_replay: float = 0.03        # prior that a real rally was a do-over (let, ball rolled on): nothing changes
    q_call: float = 0.90          # how often a score call read from the audio is right
    call_floor: float = 0.10      # chance a reading names a given wrong-but-nearby score
    q_server_id: float = 0.75     # how often the video names the right server, when it names one
    q_right: float = 0.80         # how often it gets who stands on the right
    q_server_side: float = 0.6   # how far to trust which side the server seems to stand on (0.85 until Dec 26: it made up unseen points; 0.6: winners 206 vs 204 offline)
    q_receiver: float = 0.9      # the same from who of the receivers is deep at the serve (serve.receiver)
    q_served: float = 0.9        # the same from whose hand the ball was at when it was served (225 right, 4 wrong of 245; replaces q_server_side)
    beam: int = 1500
    drop_min_gap: float = 1.25    # shot 3 to shot 4 longer than this: drop
    drive_max_gap: float = 0.90   # shorter than this: drive
    lob_min_gap: float = 2.30     # longer than this: lob
    dink_min_gap: float = 1.10    # both gaps around a shot at least this: dink
    speedup_max_gap: float = 0.60 # a fast shot right after a dink: speed-up
    kitchen_forward: float = 0.70     # a player this far from their baseline toward their kitchen line (0..1) is "up"
    speedup_speed_ratio: float = 1.8  # a swing this much faster than the rally's dinks is a speed-up
    flag_below: float = 0.70          # flag a rally when the hitters or shot count are less sure than this
    flag_ending_below: float = 0.85   # or when the rally's winner is less sure than this
    # Where the last shot ended (ball net after the last hit; obs["landing"][team that hit last]). Chance that the last
    # hitter's team won: 'in' = it bounced in their opponents' court, 'out' = outside it, 'none' = no bounce seen
    # (usually the net). Set from IMG_4789 (Dec 2026, 19 points; tuned on the same video).
    q_land_in: float = 0.85
    q_land_out: float = 0.15
    q_land_none: float = 0.30
    # Who hit each shot from each sound's ball direction plus back and forth (shot_teams; Dec 25).
    use_hit_side: bool = True
    q_ball_side: float = 0.95  # the same when the side comes from following the ball (hits.py), and its same-side-twice chance
    p_ball_slip: float = 0.05
    q_hit_side: float = 0.85   # how far to trust who swung at each sound (right on 91% of 176 tagged real hits; 0.70 until Dec 27)
    p_side_slip: float = 0.20  # chance the next sound is from the same side (a stray or missed sound; 0.10 until Dec 27)
    last_alternates: bool = False
    # Teams take turns, so two hits in a row by one team mean a stray sound or a hit nobody heard (back_and_forth).
    return_gap: tuple = (0.8, 2.0)  # seconds from the serve to the next hit when it is the return (229 marked: 0.81 to 2.58, 98% under 1.8)
    p_ball_unheard: float = 0.2     # p_ball_slip that far apart: the hit between them was missed, and the last one keeps its team
    unheard_gap: float = 1.5        # two hits by one team at least this far apart (after the serve) had another in between
    serve_short: float = 1.2        # feet past the kitchen line: a serve seen landing shorter may be a fault (206 good ones: 2.15 or more)


def _log(x):
    return math.log(max(x, 1e-9))


def served_from(obs: dict | None) -> dict:
    """{team: the side ("right" / "left") of its player whose hand the ball was closer to at the serve}, from who.py."""
    first = ((obs or {}).get("shots") or [None])[0] or {}
    out = {}
    for t in "AB":
        d = sorted((v, k.split(":")[1]) for k, v in (first.get("ballDist") or {}).items() if k.startswith(t + ":") and v is not None)
        if len(d) == 2:
            out[t] = d[0][1]
    return out


def emission(obs: dict | None, snap: dict, teams: dict, p: InferParams) -> float:
    """Log-likelihood ratio of the video's reading of a rally's serve, given the true serve situation."""
    if not obs:
        return 0.0
    lr = 0.0
    t = obs.get("servingTeam")
    if t:
        q = min(max(obs.get("servingTeamConf", 0.7), 0.5), 0.97)
        lr += _log(q / 0.5) if t == snap["servingTeam"] else _log((1 - q) / 0.5)
    side, hand = obs.get("serverSide"), (obs["served"] if "served" in obs else served_from(obs)).get(snap["servingTeam"])
    if hand:
        lr += _log(p.q_served / 0.5) if hand == snap["serverSide"] else _log((1 - p.q_served) / 0.5)
    elif side:
        lr += _log(p.q_server_side / 0.5) if side == snap["serverSide"] else _log((1 - p.q_server_side) / 0.5)
    deep = (obs.get("receiver") or {}).get(snap["receivingTeam"])  # the receiver stands diagonally across from the server
    if deep:
        lr += _log(p.q_receiver / 0.5) if deep == snap["serverSide"] else _log((1 - p.q_receiver) / 0.5)
    s = obs.get("server")
    if s:
        lr += _log(p.q_server_id / 0.25) if s == snap["server"] else _log((1 - p.q_server_id) / 3 / 0.25)
    call = obs.get("call")  # [serving team's score, receivers', server number] heard before the serve
    if call and len(call) == 3:
        sc = snap["score"]
        want = (sc[0], sc[1]) if snap["servingTeam"] == "A" else (sc[1], sc[0])
        right = (call[0], call[1], call[2]) == (want[0], want[1], snap["serverNumber"])
        q = min(max(obs.get("callConf", p.q_call), 0.5), 0.97)
        # A misheard call is usually one number off, so it can look like a neighbouring score: keep the weight modest.
        lr += _log(q / p.call_floor) if right else _log((1 - q) / (1 - p.call_floor))
    for team, pid in (obs.get("right") or {}).items():
        if pid:
            q = min(max((obs.get("lookConf") or {}).get(team, p.q_right), 0.5), 0.95)
            lr += _log(q / 0.5) if pid == snap["right"][team] else _log((1 - q) / 0.5)
    return lr


def shot_teams(obs: dict | None, snap: dict, n: int, p: InferParams) -> list[str]:
    """Which team hit each shot. The serve is the serving team's; after that shots go back and forth, but a stray
    sound (a bounce, a paddle tap) or a missed one flips every later shot. Who swung at each sound (obs["hitSide"],
    the team of the fastest wrist, from serve.swing_side; None when unseen) is right ~80% of the time on its own (weighted at 70% here: it kept the winner-vs-error count closest), so the most likely
    sequence of both is taken (Viterbi). Plain back and forth when there are no readings."""
    serving, receiving = snap["servingTeam"], snap["receivingTeam"]
    seen = (obs or {}).get("hitSide") or []
    if not p.use_hit_side or not any(seen[1:n]):
        return [serving if k % 2 else receiving for k in range(1, n + 1)]
    other = {serving: receiving, receiving: serving}
    q, eps = (p.q_ball_side, p.p_ball_slip) if obs.get("hitSideFrom") == "ball" else (p.q_hit_side, p.p_side_slip)
    V = {serving: 0.0, receiving: -1e9}
    back = []
    at = [(so or {}).get("t") for so in obs.get("shots") or []]
    ts, ball = at[:2], obs.get("hitSideFrom") == "ball"
    returned = len(ts) == 2 and None not in ts and p.return_gap[0] <= ts[1] - ts[0] < p.return_gap[1]
    for k in range(1, n):
        o = seen[k] if k < len(seen) else None
        if k == 1 and returned:  # the serve is always the other team's to return, wherever the ball seemed to be
            V = {serving: -1e9, receiving: 0.0}
            back.append({serving: serving, receiving: serving})
            continue
        nv, b = {}, {}
        # long enough for the other team's hit to have been missed in between: then the ball's side decides
        e = p.p_ball_unheard if ball and k > 1 and k < len(at) and None not in at[k - 1:k + 1] and at[k] - at[k - 1] >= p.unheard_gap else eps
        for t in (serving, receiving):
            cand = {u: V[u] + _log(e if u == t else 1 - e) for u in (serving, receiving)}
            b[t] = max(cand, key=cand.get)
            nv[t] = cand[b[t]] + (0.0 if o is None else _log(q if o == t else 1 - q))
        V = nv
        back.append(b)
    t = max(V, key=V.get)
    out = [t]
    for b in reversed(back):
        t = b[t]
        out.append(t)
    out.reverse()
    out[0] = serving
    if p.last_alternates and n >= 2:
        out[-1] = other[out[-2]]
    return out


def back_and_forth(ts: list[float], teams: list[str], p: InferParams) -> list[tuple]:
    """A rally's hits with the teams taking turns: [(number in the list, or None for a hit nobody heard; team; time)].
    Two hits by one team close together are one hit and a stray sound: the first stays (it was the one at the hitter's
    hand in all 7 marked cases). Further apart, the other team's hit between them was missed and is put back halfway."""
    out = [(0, teams[0], ts[0])]
    for k in range(1, len(ts)):
        i, team, t = out[-1]
        if teams[k] == team:
            if ts[k] - t < (p.return_gap[1] if i == 0 else p.unheard_gap):
                continue
            out.append((None, "B" if team == "A" else "A", round((t + ts[k]) / 2, 3)))
        out.append((k, teams[k], ts[k]))
    return out


def short_serve(rally: dict, servers_won: bool, p: InferParams) -> bool:
    """Whether the serve was a fault that landed in the kitchen: seen landing there or too near its line to call, and the
    receivers won within two more touches. A serve that near the line which was played on was good."""
    land = rally["shots"][0].get("land") or {}
    touches = len(rally["shots"]) + bool(rally["ending"].get("touch"))
    return (not servers_won and touches <= 3 and land.get("by") == "seen" and abs(land["y"] - NET_Y) - KITCHEN < p.serve_short)


def dead_last(rally: dict, obs: dict, by_winner: bool) -> bool:
    """Drops a last hit by the team that won when the ball was already dead (flight.already_dead), in place: the point had
    ended with the other team's shot before it. When that shot was the serve, it was a fault: in the 8 marked games no
    return won the point by itself, and all 5 rallies that read so were serve faults. Except when a sound after the
    return turned out to be nothing (touch.flown_by, "played"): IMG_4791 0:58, a return winner."""
    shots = rally["shots"]
    if not by_winner or len(shots) < 2 or not (obs.get("dead") or len(shots) == 2 and not obs.get("played")):
        return False
    shots.pop()
    rally.update(lastGoodShot=len(shots) - 1, ending={"type": "serve_fault" if len(shots) == 1 else "error", "player": shots[-1]["hitter"],
                                                     "missLocation": (obs.get("dead") or {}).get("miss")})
    rally["review"]["flagged"] = True
    return True


def landing_lp(obs: dict | None, snap: dict, n_pops: int, winner: str, p: InferParams) -> float:
    """Log-probability of the rally's winner given what the ball did after the last hit (ending.py), or else where that
    shot landed (0.5 each way without a reading)."""
    land, won = (obs or {}).get("landing"), (obs or {}).get("won")
    if not (land or won) or winner not in ("servers", "receivers") or n_pops < 1:
        return _log(0.5)
    last_team = shot_teams(obs, snap, n_pops, p)[-1]
    q = won.get(last_team) if won else {"in": p.q_land_in, "out": p.q_land_out, "none": p.q_land_none}.get((land.get(last_team) or {}).get("result"))
    if q is None:
        return _log(0.5)
    last_won = (winner == "servers") == (last_team == snap["servingTeam"])
    return _log(q if last_won else 1 - q)


def _starts(teams):
    for serving in "AB":
        for ra in teams["A"]:
            for rb in teams["B"]:
                yield serving, {"A": ra, "B": rb}


# ---------- teams switching ends ----------
# Vision names the team nearest the camera "A" for the whole video. When the teams change ends, the near team is
# really team B until they change back. The setup says when that happens (setup["switchEnds"]): after each game,
# and/or when the leading team first reaches the midpoint (6 in a game to 11, 8 to 15, 11 to 21), in every game or
# only the deciding one. A review fix can instead list the exact times (setup["endSwitchTimes"]).

_SW = {"A": "B", "B": "A"}


def switch_rule(setup: dict) -> dict | None:
    se = setup.get("switchEnds") or {}
    return se if (se.get("betweenGames") or se.get("midpoint") in ("every", "deciding")) else None


def switch_count(done: tuple, s: State, rule: dict, fmt: dict, start_max: int = 0) -> int:
    """How many times the teams have changed ends before a rally served from state s (games done so far in done)."""
    mid = (fmt["pointsToWin"] + 1) // 2
    deciding = 2 * fmt["gamesToWin"] - 2

    def mid_here(i):
        return rule.get("midpoint") == "every" or (rule.get("midpoint") == "deciding" and i == deciding)

    n = 0
    for i, g in enumerate(done):
        if rule.get("betweenGames"):
            n += 1
        if mid_here(i) and max(g) >= mid and not (i == 0 and start_max >= mid):
            n += 1
    if not s.over and mid_here(len(done)) and max(s.score) >= mid and not (len(done) == 0 and start_max >= mid):
        n += 1
    return n


def _swk(k):
    return _SW[k[0]] + k[1:] if isinstance(k, str) and k[:1] in _SW and (len(k) == 1 or k[1] == ":") else k


def _swd(d):
    return {_swk(k): v for k, v in d.items()} if isinstance(d, dict) else d


def swap_obs(obs: dict | None) -> dict | None:
    """The same video reading with teams A and B exchanged (for rallies played after the teams changed ends).
    Left/right need no change: vision already reads them from each team's own point of view."""
    if not obs:
        return obs
    o = dict(obs)
    if o.get("servingTeam") in _SW:
        o["servingTeam"] = _SW[o["servingTeam"]]
    for k in ("look", "right", "rightLook", "lookConf", "landing", "after", "reach", "miss", "won", "receiver"):
        if k in o:
            o[k] = _swd(o[k])
    if o.get("shots"):
        o["shots"] = [{**so, **{k: _swd(so[k]) for k in ("speeds", "wings", "looks", "feet", "sides", "swapped", "ballDist", "ballSide", "court") if k in so}} for so in o["shots"]]
    if o.get("hitSide"):
        o["hitSide"] = [_SW.get(x, x) for x in o["hitSide"]]
    o["flipped"] = not o.get("flipped", False)
    return o


def _strip_looks(obs: dict | None) -> dict | None:
    """Drop what label_looks worked out (it must be redone once the teams' ends are known)."""
    if not obs:
        return obs
    o = {k: v for k, v in obs.items() if k not in ("rightLook", "lookConf", "right")}
    if o.get("shots"):
        o["shots"] = [{k: v for k, v in so.items() if k != "swapped"} for so in o["shots"]]
    return o


def _start_max(setup: dict) -> int:
    mg = setup.get("midGameStart") or {}
    call = [int(x) for x in str(mg.get("call") or "").replace(" ", "").split("-") if x.isdigit()]
    return max(call[:2]) if setup.get("midGame") and len(call) >= 2 else 0


def action_flips(clips: list[dict], setup: dict, actions: list[dict], rule: dict) -> list[int]:
    """1 for each clip played with the teams at the other ends from the start of the video, else 0."""
    teams = setup["teams"]
    fmt = {"pointsToWin": 11, "winBy": 2, "gamesToWin": 2, **(setup.get("format") or {})}
    sm = _start_max(setup)
    s = actions[0]["startState"] if actions and actions[0].get("startState") else None
    if s is None:
        return [0] * len(clips)
    done, out = (), []
    for act in actions:
        if act["kind"] != "junk":
            for w in act["hidden"]:
                if not s.over:
                    s = apply(s, w, teams, fmt["pointsToWin"], fmt["winBy"])
                    done += (s.score,) if s.over else ()
            if act["newGame"]:
                s = start_state(teams, *act["newGame"])
        out.append(switch_count(done, s, rule, fmt, sm) % 2)
        if act["kind"] != "junk" and act["winner"] != "replay" and not s.over:
            s = apply(s, act["winner"], teams, fmt["pointsToWin"], fmt["winBy"])
            done += (s.score,) if s.over else ()
    return out


def forced_flips(clips: list[dict], times: list) -> list[int]:
    return [sum(1 for t in times if float(t) <= c["tStart"] + 0.05) % 2 for c in clips]


def decode(clips: list[dict], setup: dict, p: InferParams | None = None) -> list[dict]:
    return decode_scored(clips, setup, p)[0]


def decode_scored(clips: list[dict], setup: dict, p: InferParams | None = None) -> tuple[list[dict], float]:
    """Return one action per clip: {'kind': 'junk'} or {'kind': 'real', 'winner', 'hidden': [...], 'newGame': start|None}."""
    p = p or InferParams()
    teams = setup["teams"]
    fmt = {"pointsToWin": 11, "winBy": 2, "gamesToWin": 2, **(setup.get("format") or {})}
    ptw, wb, gtw = fmt["pointsToWin"], fmt["winBy"], fmt["gamesToWin"]
    rule = switch_rule(setup) if setup.get("endSwitchTimes") is None else None
    sm = _start_max(setup)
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
        obs_sw = swap_obs(obs) if rule else None  # how the reading looks if the teams have changed ends
        obs, obs_sw = ({**o, "served": served_from(o)} if o else o for o in (obs, obs_sw))
        new = {}
        seen = bool(obs and (obs.get("servingTeam") or obs.get("server") or obs.get("serverSide") or obs.get("call")))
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
                o = obs_sw if rule and switch_count(d, st, rule, fmt, sm) % 2 else obs
                e = emission(o, snap, teams, p)
                if seen and not extra["newGame"]:
                    # a do-over: a real serve, but the next rally starts from the very same spot
                    push((d, st), lp + real_prior + prior + e + _log(p.p_replay), key, {"kind": "real", "winner": "replay", **extra})
                for w in ("servers", "receivers"):
                    ns = apply(st, w, teams, ptw, wb)
                    nd = d + ((ns.score,) if ns.over else ())
                    ns_key = (nd, ns)
                    push(ns_key, lp + real_prior + prior + e + landing_lp(o, snap, len(clip.get("pops") or []), w, p), key, {"kind": "real", "winner": w, **extra})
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

def _to_players(d: dict, snap: dict, teams: dict, swapped: dict | None = None) -> dict:
    """Video readings keyed by court slot ("A:right") become keyed by player, using who the scoring says
    started the rally on that side. Readings already keyed by player pass through."""
    out = {}
    for k, v in (d or {}).items():
        if ":" in k:
            team, side = k.split(":")
            r = snap["right"][team]
            if (swapped or {}).get(team):  # partners switched sides during the rally (stacking, a lob chase)
                r = next(p for p in teams[team] if p != r)
            k = r if side == "right" else next(p for p in teams[team] if p != r)
        out[k] = v
    return out


def _slot_names(snap, teams, swapped=None):
    out = {}
    for team in "AB":
        r = snap["right"][team]
        if (swapped or {}).get(team):
            r = next(p for p in teams[team] if p != r)
        out[f"{team}:right"] = r
        out[f"{team}:left"] = next(p for p in teams[team] if p != r)
    return out


def _hitter(team_pids, shot_obs):
    if not shot_obs:
        return None, 0.0
    near = sorted((d, pid) for pid, d in (shot_obs.get("ballDist") or {}).items() if pid in team_pids)
    if near:  # the partner whose hand the ball was at (who.py)
        d = near[0][0]
        if len(near) > 1:
            return near[0][1], round(min(0.95, 0.5 + 0.5 * (near[1][0] - d) / max(near[1][0], 1e-6)), 2)
        return near[0][1], 0.8 if d < 0.5 else 0.5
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


def court_depths(clips: list[dict], near: str = "A") -> dict | None:
    """Where each team's baseline and kitchen line sit in the picture, learned from where players stand all match.

    Players spend their time between the baseline and the kitchen line and rarely past either, so the extremes of
    their foot positions mark the two lines (near team: low in the picture = baseline; far team: the reverse).
    Needs a fixed camera. Returns {team: (baseline_y, kitchen_y)} as fractions of picture height, or None.
    """
    import numpy as np
    ys = {"A": [], "B": []}
    for c in clips:
        for so in (c.get("obs") or {}).get("shots") or []:
            for slot, y in (so.get("feet") or {}).items():
                # after the teams change ends, slot "B:..." is the one near the camera: count it with the near team
                ys[_SW[slot[0]] if (c.get("obs") or {}).get("flipped") else slot[0]].append(y)
    if min(len(v) for v in ys.values()) < 40:
        return None
    far = "B" if near == "A" else "A"
    out = {near: (float(np.percentile(ys[near], 97)), float(np.percentile(ys[near], 5))),
           far: (float(np.percentile(ys[far], 3)), float(np.percentile(ys[far], 95)))}
    if any(abs(b - k) < 0.03 for b, k in out.values()):
        return None  # players barely move up and down the picture: can't tell
    return out


def all_up(so: dict | None, depths: dict | None, p: InferParams) -> bool | None:
    """True when all four players stand near their kitchen lines at this shot (a dink exchange), None if unknown."""
    if not so or not depths:
        return None
    feet = so.get("feet") or {}
    if len(feet) < 4:
        return None
    for slot, y in feet.items():
        base, kit = depths[slot[0]]
        if (base - y) / (base - kit) < p.kitchen_forward:
            return False
    return True


def kitchen_types(types: list, ups: list, hspeed: list, times: list, p: InferParams) -> list:
    """Refine dinks and speed-ups using where the players stand and how hard the hitter swung.

    With all four players up at the kitchen, a soft shot is a dink even when the timing alone was unsure, and a
    sudden hard swing (or a fast reply) out of a dink exchange is a speed-up. A shot hit with a team back is not a dink.
    """
    out = list(types)
    n = len(types)
    dink_speeds = [hspeed[k] for k in range(n) if out[k] == "dink" and hspeed[k] is not None]
    ref = sorted(dink_speeds)[len(dink_speeds) // 2] if dink_speeds else None
    for k in range(3, n):  # shot 4 on
        if ups[k] is None or out[k] == "lob":
            continue
        if not ups[k]:
            if out[k] == "dink":
                out[k] = None
            continue
        before = times[k] - times[k - 1]
        after = times[k + 1] - times[k] if k < n - 1 else None
        hard = ref is not None and hspeed[k] is not None and hspeed[k] >= p.speedup_speed_ratio * ref
        fast_reply = after is not None and after <= p.speedup_max_gap
        if out[k - 1] == "dink" and (hard or (fast_reply and before >= 0.8 * p.dink_min_gap)):
            out[k] = "speedup"
        elif out[k] is None and before >= 0.8 * p.dink_min_gap and (after is None or after >= 0.8 * p.dink_min_gap) and not hard:
            out[k] = "dink"
    return out


def build_rally(clip, snap, winner, teams, p: InferParams, next_check: float, depths: dict | None = None) -> dict:
    pops = clip["pops"]
    obs = clip.get("obs") or {}
    sobs = obs.get("shots") or []
    n = len(pops)
    serving, receiving = snap["servingTeam"], snap["receivingTeam"]
    W = serving if winner == "servers" else receiving
    types = shot_types([q["t"] for q in pops], p)
    shots, hconf, parity_bad = [], {}, 0
    ups, hspeed, flew = [], [], []
    steams = shot_teams(obs, snap, n, p)
    sobs = [dict(so or {}) for so in [*sobs, *[None] * n][:n]]
    for k, side in enumerate((obs.get("hitSide") or [])[:n]):
        if k and side and side != steams[k]:  # its flight and landing were read as the other team's
            sobs[k] = {x: v for x, v in sobs[k].items() if x not in ("flight", "mph", "land")}
    turns = back_and_forth([q["t"] for q in pops], steams, p)
    if [i for i, _, _ in turns] != list(range(n)):
        parity_bad += 1  # for the review
        for (i, _, _), j in zip(turns, [*(x[0] for x in turns[1:]), n]):
            if i is not None and j != i + 1:  # its flight was read up to the wrong next hit
                sobs[i] = {x: v for x, v in sobs[i].items() if x not in ("flight", "mph")}
        cut = turns[-1][0] != n - 1
        pops = [pops[i] if i is not None else {"t": t} for i, _, t in turns]
        sobs, steams, n = [sobs[i] if i is not None else {} for i, _, _ in turns], [t for _, t, _ in turns], len(turns)
        if cut:  # the ball after the rally was read from the sound that went
            obs = {**obs, "after": None, "reach": None, "miss": None, "dead": None}
        types = shot_types([q["t"] for q in pops], p)
    for k in range(1, n + 1):
        team = steams[k - 1]
        so = sobs[k - 1] if k - 1 < len(sobs) else None
        if so:
            sw = so.get("swapped")
            so = {**so, "speeds": _to_players(so.get("speeds"), snap, teams, sw), "wings": _to_players(so.get("wings"), snap, teams, sw),
                  "ballDist": _to_players(so.get("ballDist"), snap, teams, sw), "ballSide": _to_players(so.get("ballSide"), snap, teams, sw), "court": _to_players(so.get("court"), snap, teams, sw),
                  "sides": _to_players(so.get("sides"), snap, teams, sw) or {pid: slot.split(":")[1] for slot, pid in _slot_names(snap, teams, sw).items()}}
        if k == 1:
            h, c = snap["server"], 0.95
        elif k == 2 and team == receiving:
            h, c = snap["returner"], 0.95
        else:
            h, c = _hitter(teams[team], so)
        if so and so.get("speeds") and k >= 3:
            fastest = max(so["speeds"], key=so["speeds"].get)
            if fastest not in teams[team] and so["speeds"][fastest] > 1.5 * max([so["speeds"].get(x, 0) for x in teams[team]] + [1e-6]):
                parity_bad += 1
        hconf[k] = c
        side = snap["serverSide"] if (k == 1 or (k == 2 and team == receiving)) else ((so or {}).get("sides") or {}).get(h)
        ups.append(all_up(sobs[k - 1] if k - 1 < len(sobs) else None, depths, p))
        hspeed.append(((so or {}).get("speeds") or {}).get(h))
        flew.append({"t": pops[k - 1]["t"], "hitter": h, "spots": (so or {}).get("court") or {}, "flight": (so or {}).get("flight")})
        shots.append({"n": k, "t": pops[k - 1]["t"], "hitter": h, "type": types[k - 1],
                      "wing": ((so or {}).get("wings") or {}).get(h), "courtSide": side})
        if (so or {}).get("mph"):
            shots[-1]["mph"] = so["mph"]  # estimated, off the paddle (speed.py)
        if (so or {}).get("land"):
            shots[-1]["land"] = so["land"]  # where it came down, for "Review close calls" (landing.py)
        flew[-1]["shot"] = shots[-1]
        b = ((so or {}).get("ballSide") or {}).get(h)
        if b:
            shots[-1]["ball"] = b  # for who.wings, which takes it out again
        bounced = (flew[k - 2]["flight"] or {}).get("bounced") if k >= 4 else None  # shots 2 and 3 must bounce
        if bounced is not None:
            shots[-1]["contact"] = "bounce" if bounced else "volley"
        if flew[-1]["spots"]:  # where all four stood, for the shot map: the next hitter's spot is where this shot was played
            shots[-1]["spots"] = {pid: [round(c[0], 1), round(c[1], 1), *c[2:]] for pid, c in flew[-1]["spots"].items()}
    if depths and any(u is not None for u in ups):
        for sh, t in zip(shots, kitchen_types(types, ups, hspeed, [q["t"] for q in pops], p)):
            sh["type"] = t
    if any(f["flight"] for f in flew):  # the ball was followed: John's definitions instead of the rhythm of the sounds
        for sh, t in zip(shots, shottype.name(flew, teams)):
            sh["type"] = t or (sh["type"] if sh["n"] == 3 else None)
    last_team = steams[-1]
    last = shots[-1]["hitter"]
    if winner == "replay":
        lgs, ending = n, {"type": "replay", "player": None}
    elif last_team == W:
        lgs, ending = n, {"type": "winner", "player": last, "missLocation": None}
    else:
        lgs = n - 1
        ending = {"type": "serve_fault" if n == 1 else "error", "player": last, "missLocation": None}
    # The app scores a rally from the last good shot's number (odd = servers won). The teams take turns (back_and_forth),
    # so that number always fits the decided winner.
    conf = {
        "ending": round(next_check, 2),
        "hitters": round(hconf.get(n, 0.0) if n >= 3 else 0.95, 2),
        "shots": 0.5 if parity_bad else 0.85,
    }
    rally = {
        "tStart": clip["tStart"], "tEnd": clip["tEnd"], "shots": shots, "lastGoodShot": lgs, "ending": ending,
        "confidence": conf, "review": {"flagged": conf["ending"] < p.flag_ending_below or min(conf["hitters"], conf["shots"]) < p.flag_below,
                   "edited": False, "reviewed": False},
    }
    if winner == "replay" or not dead_last(rally, obs, last_team == W):
        decide(rally, (obs.get("after") or {}).get(last_team), last_team == W, ending_model(),  # winner or error, from the ball
               (obs.get("reach") or {}).get(last_team), reach_model())  # ... and how hard it was to reach
        place_miss(rally, obs.get("miss"), W, last_team, miss_model())
    if winner != "replay" and short_serve(rally, W == serving, p):
        rally.update(shots=shots[:1], lastGoodShot=0, ending={"type": "serve_fault", "player": shots[0]["hitter"], "missLocation": "short"})
        rally["review"]["flagged"] = True  # so close to the line that it is worth a look
        shots = rally["shots"]
    out = rally["ending"].get("missLocation") in ("wide_left", "wide_right", "long")
    for sh, so in zip(shots, sobs):  # it touched the net's tape and made it over: played on, won the point or went out
        if so.get("tape") and winner != "replay" and (sh["n"] < n or n <= rally["lastGoodShot"] or out):
            sh["netCord"] = True
    for k in range(2, n):  # a hit that was handed to its hitter; the app needs every one in case the ending is corrected
        if is_setup(flew[k - 1], flew[k]):
            flew[k]["shot"]["handed"] = True
    lgs = rally["lastGoodShot"]
    if rally["ending"]["type"] == "winner" and lgs >= 3 and shots[lgs - 1].get("handed"):
        rally["ending"]["setupError"] = True
    return rally


def _margins(seq, teams, fmt, p: InferParams, has_key: bool, depth: int = 3) -> list[float]:
    """How much better the chosen winner of each rally explains the video than the best local alternative.

    For rally j we flip its winner and let the next few rallies take any winners, looking for a detour that
    rejoins the chosen score sequence. Classic case: "server 1 loses, then server 2 wins" and "server 1 wins,
    then loses" end in the same place; only who served the middle rally tells them apart.
    Returns a log-likelihood margin per entry (big = sure).
    """
    ptw, wb = fmt["pointsToWin"], fmt["winBy"]
    em = [emission(e["obs"], snapshot(e["state"], teams), teams, p) for e in seq]
    npop = [len((e.get("clip") or {}).get("pops") or []) for e in seq]
    lw = [landing_lp(e["obs"], snapshot(e["state"], teams), npop[i], e["winner"], p) for i, e in enumerate(seq)]
    out = [6.0] * len(seq)

    def found(j, end, sc):  # a detour over rallies j..end-1 that scores sc relative to the chosen path
        for m in range(j, min(end, len(seq))):
            out[m] = min(out[m], -sc)

    for j, e in enumerate(seq):
        if e["winner"] == "replay":
            out[j] = 0.0  # always ask: a do-over is a guess from the next serve
            continue
        flip = "receivers" if e["winner"] == "servers" else "servers"
        frontier = [(apply(e["state"], flip, teams, ptw, wb), landing_lp(e["obs"], snapshot(e["state"], teams), npop[j], flip, p) - lw[j])]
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
                snap_i = snapshot(st, teams)
                gain = emission(seq[i]["obs"], snap_i, teams, p) - em[i]
                for w in ("servers", "receivers"):
                    nxt.append((apply(st, w, teams, ptw, wb), sc + gain + landing_lp(seq[i]["obs"], snap_i, npop[i], w, p) - lw[i]))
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
    depths = court_depths(clips, near="A")  # vision puts the camera-side team in slots "A:..."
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
        d = {"A": depths["B"], "B": depths["A"]} if depths and (clip.get("obs") or {}).get("flipped") else depths
        games[-1]["rallies"].append(build_rally(clip, snap, e["winner"], teams, p, conf, d))
    if not games[-1]["rallies"] and len(games) > 1:
        games.pop()
    who.wings([r for g in games for r in g["rallies"]])
    match = {k: setup[k] for k in ("id", "date", "startTime", "venue", "temperatureF", "weather", "teams", "shirts", "cameraSide", "answerKey", "switchEnds") if k in setup}
    # what the setup said, so "Process again" in the app can rebuild it
    match["setup"] = {k: setup[k] for k in ("firstGameStart", "midGame", "midGameStart", "court") if k in setup}
    match["format"] = fmt
    match["video"] = setup.get("video")
    match["status"] = "processed"
    match["games"] = games
    flagged = sum(r["review"]["flagged"] for g in games for r in g["rallies"])
    summary = {"clips": len(clips), "rallies": sum(len(g["rallies"]) for g in games), "games": len(games),
               "ignoredClips": len(ignored), "missedRallies": missed, "flagged": flagged, "ignored": ignored}
    return match, summary


def _infer_plain(clips: list[dict], setup: dict, p: InferParams) -> tuple[dict, dict, list[dict], float]:
    """(match, summary, the action per clip, how well it fits)."""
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
        return match, summary, best[2], best[0]
    actions, score = decode_scored(clips, setup, p)
    match, summary = build_match(clips, setup, actions, p)
    return match, summary, actions, score


SWITCH_MARGIN = 2.0  # how much better one change of ends must explain the clothes than none (summed over rallies)


def _pair_dist(p, q) -> float:
    import numpy as np
    return min(np.linalg.norm(p[0] - q[0]) + np.linalg.norm(p[1] - q[1]), np.linalg.norm(p[0] - q[1]) + np.linalg.norm(p[1] - q[0]))


def video_flips(readings: list) -> list[int] | None:
    """Where the teams changed ends, from the players' clothes alone: the pair near the camera starts to look like the
    pair that was far away at the start. Returns 0/1 per clip for one change of ends, or None if the clothes don't show
    one clearly. Used only as a starting point for infer_match, which keeps whichever start explains the match best."""
    import numpy as np

    def pair(o, t):
        lk = (o or {}).get("look") or {}
        a, b = lk.get(f"{t}:left"), lk.get(f"{t}:right")
        return (np.array(a, float), np.array(b, float)) if a is not None and b is not None else None

    N, F = [pair(o, "A") for o in readings], [pair(o, "B") for o in readings]
    idx = [i for i in range(len(readings)) if N[i] is not None and F[i] is not None]
    if len(idx) < 6:
        return None
    ref = idx[:3]
    s = {}
    for i in idx:
        same = np.mean([_pair_dist(N[i], N[j]) + _pair_dist(F[i], F[j]) for j in ref])
        swap = np.mean([_pair_dist(N[i], F[j]) + _pair_dist(F[i], N[j]) for j in ref])
        s[i] = (same - swap) / (same + swap + 1e-6)  # > 0: the ends look swapped from the start
    none = sum(-v for v in s.values())
    fit, k = max((sum(-v if i < k else v for i, v in s.items()), k) for k in range(1, len(readings)))
    if fit - none < SWITCH_MARGIN:
        return None
    return [0 if i < k else 1 for i in range(len(readings))]


LATE_SWITCH = 2  # rallies the players may play on before they remember to change ends
LATE_FIT = 2.0   # how much better (log odds) a late change of ends must explain the match


def infer_match(clips: list[dict], setup: dict, p: InferParams | None = None) -> tuple[dict, dict]:
    p = p or InferParams()
    rule = switch_rule(setup)
    times = setup.get("endSwitchTimes")
    if not (rule or times) or not any(c.get("obs") for c in clips):
        return _infer_plain(clips, setup, p)[:2]
    # Teams change ends during the video. 1) Find where, from the serving team, server side and score calls alone
    # (appearance labels mix all four players up until the ends are known). 2) Relabel those clips so "A" is always
    # the same team, redo the appearance labels, and score as usual. 3) If the final scores move a switch, repeat.
    from .identity import label_looks
    orig = [_strip_looks(c.get("obs")) for c in clips]
    has_looks = any((o or {}).get("look") for o in orig)
    fixed = {k: v for k, v in setup.items() if k not in ("switchEnds", "endSwitchTimes")}

    def settle(readings, flips, hold=False):
        """((settled?, fit), match, summary, actions, the flips those give, readings) reached from these flips, or with
        just these flips (hold)."""
        for _ in range(3):
            for c, o, f in zip(clips, readings, flips):
                c["obs"] = swap_obs(o) if f else (dict(o) if o else o)
            if has_looks:
                label_looks(clips)
            match, summary, actions, score = _infer_plain(clips, fixed, p)
            again = flips if times or hold else action_flips(clips, setup, actions, rule)
            out = (again == flips, score), match, summary, actions, again, [c["obs"] for c in clips]
            if again == flips:
                break
            flips = again
        return out

    guess = lambda readings: forced_flips(clips, times) if times else action_flips(
        clips, setup, decode([{**c, "obs": o} for c, o in zip(clips, readings)], setup, p), rule)
    best = settle(orig, guess(orig))
    if not times and any((o or {}).get("receiver") for o in orig):
        # A wrong first guess can confirm itself: also start from where the readings without the receiver end up.
        less = [{k: v for k, v in o.items() if k != "receiver"} if o else o for o in orig]
        flips = settle(less, guess(less))[4]
        if flips != best[4]:
            best = max(best, settle(orig, flips), key=lambda b: b[0])
    vf = video_flips(orig) if rule and not times else None
    if vf and vf != best[4]:  # where the players' clothes say the teams changed ends: one more place to start from
        best = max(best, settle(orig, vf), key=lambda b: b[0])
    if vf and vf != best[4] and sum(vf) < sum(best[4]) <= sum(vf) + LATE_SWITCH:
        # The players forgot and changed ends a rally or two after the score said so (IMG_4795 5:03): the clothes show it,
        # and the whole match must fit better too (forced a rally off, the 5 other marked changes fit 4 to 11 worse).
        late = settle(orig, vf, hold=True)
        if late[0][1] > best[0][1] + LATE_FIT:
            best = late
    _, match, summary, actions, flips, obs = best
    for c, o in zip(clips, obs):
        c["obs"] = o
    match["switchEnds"] = setup.get("switchEnds")
    real = [i for i, a in enumerate(actions) if a["kind"] != "junk"]
    # the first rally at the new ends, for each change (times match the rallies' tStart in the match file)
    match["endSwitches"] = [round(clips[i]["tStart"], 2) for j, i in enumerate(real) if flips[i] != (flips[real[j - 1]] if j else 0)]
    if times:
        match["endSwitchesFrom"] = "review"
    summary["endSwitches"] = len(match["endSwitches"])
    return match, summary


def params_dict(p: InferParams) -> dict:
    return asdict(p)
