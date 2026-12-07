"""Python mirror of engine/scoring.js (doubles side-out scoring). Keep the two in step.

State is an immutable tuple so the decoder in infer.py can use it as a dictionary key.
"""
from __future__ import annotations

from typing import NamedTuple


def other(t: str) -> str:
    return "B" if t == "A" else "A"


class State(NamedTuple):
    serving: str          # 'A' or 'B'
    number: int           # server number, 1 or 2
    server: str           # player id
    score: tuple          # (A points, B points)
    right: tuple          # (player on the right for A, player on the right for B)
    over: bool = False
    winner: str | None = None


def start_state(teams: dict, serving: str, right: dict, score=(0, 0), number: int = 2, server: str | None = None) -> State:
    for t in "AB":
        if right[t] not in teams[t]:
            raise ValueError(f"{right[t]} is not on team {t}")
    return State(serving, number, server or right[serving], tuple(score), (right["A"], right["B"]))


def start_record(s: State) -> dict:
    """The match file's game start for a state (plain 0-0-2 starts keep the short form)."""
    rec = {"servingTeam": s.serving, "right": {"A": s.right[0], "B": s.right[1]}}
    if s.score != (0, 0) or s.number != 2 or s.server != rec["right"][s.serving]:
        rec.update({"score": {"A": s.score[0], "B": s.score[1]}, "serverNumber": s.number, "server": s.server})
    return rec


def partner(teams: dict, pid: str) -> str:
    for t in "AB":
        if pid in teams[t]:
            a, b = teams[t]
            return b if pid == a else a
    raise ValueError(pid)


def snapshot(s: State, teams: dict) -> dict:
    ti = 0 if s.serving == "A" else 1
    recv = other(s.serving)
    side = "right" if s.right[ti] == s.server else "left"
    r_right = s.right[1 - ti]
    returner = r_right if side == "right" else partner(teams, r_right)
    return {
        "servingTeam": s.serving, "receivingTeam": recv, "server": s.server, "serverNumber": s.number,
        "serverSide": side, "returner": returner, "serverPartner": partner(teams, s.server),
        "score": s.score,
        "right": {"A": s.right[0], "B": s.right[1]},
    }


def rally_winner(r: dict) -> str:
    """'servers', 'receivers' or 'replay' (a do-over) for a rally in a match file."""
    if (r.get("ending") or {}).get("type") == "replay":
        return "replay"
    return "servers" if r["lastGoodShot"] % 2 == 1 else "receivers"


def apply(s: State, winner_side: str, teams: dict, points_to_win: int = 11, win_by: int = 2) -> State:
    if winner_side == "replay":
        return s  # a do-over changes nothing: same score, same server, same sides
    if s.over:
        raise ValueError("game already over")
    if winner_side == "servers":
        ti = 0 if s.serving == "A" else 1
        score = list(s.score)
        score[ti] += 1
        right = list(s.right)
        right[ti] = partner(teams, right[ti])
        over = score[ti] >= points_to_win and score[ti] - score[1 - ti] >= win_by
        return State(s.serving, s.number, s.server, tuple(score), tuple(right), over, s.serving if over else None)
    if s.number == 1:
        return s._replace(number=2, server=partner(teams, s.server))
    new = other(s.serving)
    ni = 0 if new == "A" else 1
    return s._replace(serving=new, number=1, server=s.right[ni])
