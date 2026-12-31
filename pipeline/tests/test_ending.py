"""How a point ended, from the ball after the last hit (pipeline/ending.py)."""
import copy

import pytest

from pipeline import ending
from pipeline.infer import swap_obs

AFTER = [1.0] + [0.0] * 22


def says(winner):
    return {"trees": [[[-1, 0, 0, 0, 1.0 if winner else 0.0]]]}


def rally(kind, n=4):
    shots = [{"n": k + 1, "t": 1.0 + k, "hitter": "ac"[k % 2]} for k in range(n)]
    return {"shots": shots, "lastGoodShot": n if kind == "winner" else n - 1, "review": {"flagged": False},
            "ending": {"type": kind, "player": shots[-1]["hitter"], "missLocation": None}}


def test_a_touched_great_shot_becomes_a_winner():
    r = rally("error")
    touch = r["shots"][-1]
    assert ending.decide(r, AFTER, False, says(True))
    assert r["ending"] == {"type": "winner", "player": "a", "missLocation": None, "forced": True, "touch": touch}
    assert len(r["shots"]) == r["lastGoodShot"] == 3 and not r["review"]["flagged"]


def test_an_unheard_last_touch_becomes_an_error_to_review():
    r = rally("winner")
    assert ending.decide(r, AFTER, True, says(False))
    assert r["ending"]["type"] == "error" and r["ending"]["player"] is None and r["review"]["flagged"]
    assert r["lastGoodShot"] == len(r["shots"]) == 4  # the point still goes to the same team


@pytest.mark.parametrize("r, after, model", [
    (rally("winner"), AFTER, says(True)), (rally("error"), AFTER, says(False)),  # agrees
    (rally("error"), None, says(True)), (rally("error"), AFTER, None),           # no ball, no model
    (rally("error", 1), AFTER, says(True)),                                      # a serve on its own
    ({**rally("error"), "lastGoodShot": 2}, AFTER, says(True))])                 # the count was already moved
def test_left_alone(r, after, model):
    was = copy.deepcopy(r)
    assert not ending.decide(r, after, True, model) and r == was


def test_the_reading_follows_the_teams_when_they_change_ends():
    assert swap_obs({"after": {"A": [1.0], "B": [0.0]}})["after"] == {"B": [1.0], "A": [0.0]}


def test_ball_after_the_last_hit():
    import numpy as np
    from pipeline.track import SOUND_LAG
    from pipeline.tests.test_flight import court_map
    inv = np.linalg.inv(court_map())
    path = {}
    for k in range(60):  # rolls from 2 ft behind the near baseline's side to 10 ft past the net
        x, y, w = inv @ np.array([10.0, 2 + k * 0.5, 1.0])
        path[k] = (x / w, y / w, True)
    near = ending.ball_after(path, 0.0, court_map(), SOUND_LAG, True)
    far = ending.ball_after(path, 0.0, court_map(), SOUND_LAG, False)
    assert len(near) == len(far) == 7 + 3 * len(ending.SPANS)
    assert near[7] < 0 < near[10] and far[7] > 0 > far[10]  # past the net later on, from the near side's point of view
    assert len(ending.inputs([1.0, *near], [0.0, 1.0], True)) == 26


def test_the_saved_check_loads():
    assert len(ending.load_model()["trees"]) == 300
