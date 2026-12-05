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


def start_state(teams: dict, serving: str, right: dict) -> State:
    for t in "AB":
        if right[t] not in teams[t]:
            raise ValueError(f"{right[t]} is not on team {t}")
    return State(serving, 2, right[serving], (0, 0), (right["A"], right["B"]))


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


def apply(s: State, winner_side: str, teams: dict, points_to_win: int = 11, win_by: int = 2) -> State:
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
