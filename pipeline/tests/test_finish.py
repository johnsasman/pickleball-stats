"""The second look at a rally's hits with the ball's path (pipeline/finish.py)."""
import numpy as np
import pytest

from pipeline import finish

H = np.eye(3)


class Fake(finish.Look):
    """A Look with the readings typed in: cost(a, b) of a flight, touches, sounds, bounces."""

    def __init__(self, cost, touches=(), sounds=(), bounce=None, off=0.0, seen=()):
        self.cost, self.hands, self.bounce, self.off, self.ball_seen, self.H = cost, list(touches), bounce, off, seen, H
        self.rows, self.usual = np.array([[t, d, r, d - 10] for t, d, r in sounds], float).reshape(-1, 4), 0.0

    def ball(self, a, b):
        return {k: (*v[1:], True) for k, v in enumerate(self.ball_seen)}, 0.0

    def touches(self, g, stop=None, point=False):
        return [m for m in self.hands if m[0] > g[-1]["t"] + 0.2]

    def flight(self, seen, a, b):
        c = self.cost(round(a, 2), round(b, 2))
        return None if c is None else {"cost": c, "path": np.zeros((9, 3)), "bounce": self.bounce}

    def from_team(self, f, a, t, side):
        return self.off


def clip(*ts):
    return {"tStart": 0.0, "tEnd": ts[-1] + 0.5, "pops": [{"t": t, "db": 0.0, "side": "AB"[k % 2]} for k, t in enumerate(ts)]}


times = lambda c: [q["t"] for q in c["pops"]]


def test_a_hit_moves_from_the_bounce_to_where_the_ball_turned():
    cost = lambda a, b: 3.6 if 2.0 in (a, b) and a == 2.0 else 0.1
    look = Fake(cost, [(2.16, 0.57, 1)], [(2.0, 0, 19)])
    c, moved = finish.at_hand(clip(1.0, 2.0, 3.0), look)
    assert times(c) == [1.0, 2.16, 3.0] and moved == [(2.0, 2.16)]
    look = Fake(cost, [(2.0, 0.9, 1), (2.16, 0.57, 1)], [(2.0, 0, 19)])
    assert finish.at_hand(clip(1.0, 2.0, 3.0), look)[1] == []  # a hand and a sound were at it


def test_an_unheard_last_hit_moves_to_its_sound():
    look = Fake(lambda a, b: 0.1, [(2.0, 0.58, 1)], [(2.3, -5, 21)])
    assert times(finish.at_hand(clip(1.0, 2.0), look)[0]) == [1.0, 2.3]
    look = Fake(lambda a, b: 0.1, [(2.0, 0.93, 1)], [(2.3, -5, 21)])
    assert times(finish.at_hand(clip(1.0, 2.0), look)[0]) == [1.0, 2.0]  # the hand was surely there


@pytest.mark.parametrize("hands, sounds, cost, at", [
    ([(2.5, 0.8, 1)], [], lambda a, b: 0.1 if b <= 2.5 else 4.0, 2.5),              # a hand where the path breaks
    ([(2.5, 0.8, 1)], [], lambda a, b: 0.1, None),                                    # the ball flew on
    ([], [(2.5, -2, 18)], lambda a, b: 6.0 if (a, b) == (2.0, 3.5) else 0.5, 2.5),   # two flights that meet at a sound
    ([], [(2.5, -20, 18)], lambda a, b: 6.0 if (a, b) == (2.0, 3.5) else 0.5, None)])  # too faint
def test_a_missing_hit_before_the_last(hands, sounds, cost, at):
    c, t = finish.split_last(clip(1.0, 2.0, 3.5), Fake(cost, hands, sounds))
    assert t == at
    assert [q["side"] for q in c["pops"]] == (["A", "B", "A", "B"] if at else ["A", "B", "A"]) and bool(c.get("sure")) == bool(at)


@pytest.mark.parametrize("ts, down, land, cost, cut", [
    ((1.0, 2.5, 4.2, 6.0), (3.8, 10, 45.0), (80, 10, 50.0), 0.6, 2),    # landed a foot long, and its flight says so too
    ((1.0, 2.5, 4.2, 6.0), (3.8, 10, 45.0), (80, 10, 43.0), 0.6, None),  # only one of the two says so
    ((1.0, 2.5, 4.2, 6.0), (3.8, 10, 45.0), (80, 10, 50.0), 3.0, None)])  # its flight isn't sure
def test_hits_after_a_long_ball(monkeypatch, ts, down, land, cost, cut):
    c = clip(*ts)
    for q, s in zip(c["pops"], "BABA"):
        q["side"] = s
    monkeypatch.setattr(finish, "bounces", lambda path, t0, h: [(down[0] - finish.SOUND_LAG, *down[1:])])
    look = Fake(lambda a, b: cost, [], [(t, 0, 20) for t in ts], bounce=land)
    c2, gone = finish.over(c, look, 0.5)
    assert gone == ([] if cut is None else list(ts[cut:]))
    assert bool(c2.get("over")) == bool(cut) and (not cut or c2["played"] and c2["tEnd"] == 3.0)


def test_a_last_hit_after_the_second_bounce(monkeypatch):
    c = clip(1.0, 2.0, 4.0)
    monkeypatch.setattr(finish, "bounces", lambda path, t0, h: [(3.1 - finish.SOUND_LAG, 10, 15)])
    sound = [(t, 0, 20) for t in (1.0, 2.0, 4.0)]
    assert finish.over(c, Fake(lambda a, b: 1.3, [], sound, bounce=(66, 10, 15)), 0.5)[1] == [4.0]
    assert finish.over(c, Fake(lambda a, b: 1.3, [], sound, bounce=(96, 10, 15)), 0.5)[1] == []  # its flight bounced elsewhere


@pytest.mark.parametrize("rise, hand, gone", [(3, 0.4, True), (3, 0.66, True), (3, 0.8, False), (9, 0.6, False), (20, 0.1, False)])
def test_a_last_hit_with_no_clear_sound_and_no_clear_hand(monkeypatch, rise, hand, gone):
    monkeypatch.setattr(finish, "bounces", lambda *a: [])
    look = Fake(lambda a, b: 1.0, [(3.0, hand, 1)], [(3.0, -5, rise)])
    assert bool(finish.over(clip(1.0, 2.0, 3.0), look, 0.5)[1]) == gone


def test_a_ball_that_came_down_behind_the_near_line():
    falling = [(t, 10.0, 1000 * (t - 1.0)) for t in np.arange(1.0, 1.3, 1 / 60)] + [(t, 10.0, 290.0) for t in np.arange(1.32, 1.6, 1 / 60)]
    far = np.array([[1, 0, 0], [0, -0.01, 1.0], [0, 0, 1]])  # the picture's y 290 is 1.9 ft behind the line
    near = np.array([[1, 0, 0], [0, -0.01, 3.5], [0, 0, 1]])
    assert finish._long(falling, 1.0, 1.6, far) and not finish._long(falling, 1.0, 1.6, near)
    assert not finish._long(falling, 1.0, 1.4, far)  # hit right away: maybe out of the air


@pytest.mark.parametrize("p, on, cost, off, n", [
    (0.55, 0.3, lambda a, b: 0.1 if b <= 2.6 else 3.0, -2.0, 1),   # the path breaks at a player
    (0.55, 0.3, lambda a, b: 0.1, -2.0, 0),                         # it flew on
    (0.55, 0.3, lambda a, b: 0.1 if b <= 2.6 else 3.0, 12.0, 0),   # nobody near
    (0.55, 0.0, lambda a, b: 0.1 if b <= 2.6 else 3.0, -2.0, 0),   # the point was about over
    (0.75, -0.4, lambda a, b: 0.1 if b <= 2.6 else 3.0, -2.0, 1),  # the same, but the hand is surer
    (0.2, 0.3, lambda a, b: 0.1 if b <= 2.6 else 3.0, -2.0, 0)])
def test_the_loser_s_last_touch(p, on, cost, off, n):
    look = Fake(cost, [(2.6, p, on)], off=off)
    c, new = finish.answers(clip(1.0, 2.0), None, look, 0.5, [])
    assert len(new) == n and len(c["pops"]) == 2 + n
    assert finish.answers({**clip(1.0, 2.0), "over": True}, None, look, 0.5, [])[1] == []
    assert finish.answers(clip(1.0, 2.0), None, look, 0.5, [2.6])[1] == []


def test_the_ball_goes_back_the_other_way():
    there = [(t, -400 * (t - 1), 0) for t in np.arange(0.4, 1, 1 / 60)]
    back = lambda v: there + [(t, v * (t - 1), 0) for t in np.arange(1, 1.4, 1 / 60)]
    assert finish._back(back(300), 1.0 + finish.SOUND_LAG) and not finish._back(back(-300), 1.0 + finish.SOUND_LAG)
