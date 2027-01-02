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


def test_several_readings_are_averaged():
    lean = {"trees": [[[1, 0.5, 1, 2, 0], [-1, 0, 0, 0, 0.0], [-1, 0, 0, 0, 1.0]]]}  # a winner when the second input is over 0.5
    yes, no = [1.0, 1.0] + [0.0] * 21, AFTER
    assert ending.decide(rally("error"), [no, yes, yes], False, lean)  # the first reading alone says error
    assert not ending.decide(rally("error"), [yes, no, no], False, lean)


def test_shifted_spots_stay_close_and_repeat():
    import numpy as np
    frames = [{"t": 0.0, "c": [[100, 200, 6, 0.9], [5, 6, 6, 0.5]]}, {"t": 0.1, "c": []}]
    a, b = (ending.shifted(frames, np.random.default_rng(0)) for _ in "ab")
    assert a == b and a[1]["c"] == [] and a[0]["c"][0][2:] == [6, 0.9] and 0 < abs(a[0]["c"][0][0] - 100) < 4
    assert frames[0]["c"][0] == [100, 200, 6, 0.9]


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


def test_who_won_weighs_the_ball_against_the_landing():
    from pipeline.infer import InferParams, landing_lp
    snap, p = {"servingTeam": "A", "receivingTeam": "B"}, InferParams()
    lean = lambda obs, n: landing_lp(obs, snap, n, "servers", p) - landing_lp(obs, snap, n, "receivers", p)
    assert lean({"won": {"A": 0.9, "B": 0.5}}, 3) > 1 and lean({"won": {"A": 0.5, "B": 0.9}}, 2) < -1
    landed_in = {t: {"result": "in"} for t in "AB"}
    assert lean({"landing": landed_in}, 3) > 0 > lean({"landing": landed_in, "won": {"A": 0.2, "B": 0.5}}, 3)
    assert lean({}, 3) == lean(None, 3) == 0
    assert swap_obs({"won": {"A": 0.9, "B": 0.1}})["won"] == {"B": 0.9, "A": 0.1}


def test_the_saved_checks_load():
    from pipeline.serve import _load
    for name, n in (("ending_check.json", 26), ("last_won_check.json", 25)):
        trees = _load(name)["trees"]
        assert len(trees) == 300 and max(node[0] for t in trees for node in t) < n


def test_a_ball_that_drops_over_the_net_landed_in():
    import numpy as np
    from pipeline.track import SOUND_LAG
    from pipeline.tests.test_flight import court_map
    inv = np.linalg.inv(court_map())

    def drop(at, seen=True):  # hit from the far side; comes down (a low point in the picture) at court spot `at`
        path = {}
        for k in range(80):
            x, y, w = inv @ np.array([10.0, max(40 - k * (40 - at) / 40, at), 1.0])
            path[k] = (x / w, y / w - abs(k - 40) * 1.5, seen or k in (0, 40, 79))
        return ending.landed_in(path, 0.0, court_map(), SOUND_LAG)

    assert drop(12.0)
    assert not drop(26.0)               # stopped by the net
    assert not drop(-4.0)               # long
    assert not drop(12.0, seen=False)   # the path was mostly guessed


def test_how_hard_the_ball_was_to_reach_decides_when_it_was_read():
    import numpy as np
    from pipeline import reach
    hard, easy = [1.0] * len(reach.NAMES), [0.0] * len(reach.NAMES)
    k = len(ending.inputs(AFTER, [0.0, 1.0], False)) + 1  # one of the reach inputs
    both = {"trees": [[[k, 0.5, 1, 2, 0], [-1, 0, 0, 0, 0.0], [-1, 0, 0, 0, 1.0]]]}
    assert ending.decide(rally("error"), AFTER, False, says(False), {"lost": hard, "won": easy}, both)
    assert not ending.decide(rally("error"), AFTER, False, says(False), {"lost": easy, "won": hard}, both)
    assert not ending.decide(rally("error"), AFTER, False, says(False), {"lost": hard, "won": hard}, None)  # no reach model
    assert ending.decide(rally("error"), AFTER, False, says(True), None, both)  # not read: the ball after the hit decides
