"""Set-up errors (pipeline/setup_error.py)."""
import numpy as np
import pytest

from pipeline import flight, shottype
from pipeline.infer import InferParams, build_rally
from pipeline.setup_error import is_setup
from pipeline.tests.test_flight import court_map

CAM = flight.camera(court_map(), 1920, 1080)
HIGH = {"met": 6.4, "rise": -4, "mph": 40.0, "deep": 9.0, "top": 6.5}
LONG = {"deep": 8.0, "rise": 35, "mph": 16.0, "top": 7.0, "bounced": False}


def hit(f, y=13.0):
    return {"hitter": "a1", "spots": {"a1": [10.0, y]}, "flight": f}


@pytest.mark.parametrize("before, winner, y, yes", [
    (LONG, HIGH, 13.0, True),
    (LONG, HIGH, 6.0, True),                       # an overhand a few steps back
    (LONG, HIGH, 1.0, False),                      # from the baseline
    (LONG, {**HIGH, "met": 4.0}, 13.0, False),     # not high enough over the net
    (LONG, {**HIGH, "rise": 15}, 13.0, False),     # lifted
    ({**LONG, "deep": -1.0}, HIGH, 13.0, False),   # a good drop, reached over the kitchen
    ({**LONG, "bounced": True}, HIGH, 13.0, False),
    ({"overHead": 0.1}, HIGH, 13.0, True),         # a lob out of the picture: no flight
    ({}, {}, 13.0, False)])
def test_johns_rules(before, winner, y, yes):
    assert is_setup(hit(before), hit(winner, y)) is yes


def test_how_high_the_ball_was_met():
    q = np.array([[10.0, 14.5, 6.0]]) @ np.asarray(CAM["R"]).T + np.asarray(CAM["tv"])
    u, v = CAM["f"] * q[0, 0] / q[0, 2] + CAM["cx"], CAM["f"] * q[0, 1] / q[0, 2] + CAM["cy"]
    path = {i: (float(u), float(v), True) for i in range(28, 33)}
    assert shottype._met_at(0.5 + shottype.SOUND_LAG, (10.0, 13.0), path, 0.0, CAM) == pytest.approx(6.0, abs=0.1)
    assert shottype._met_at(5.0, (10.0, 13.0), path, 0.0, CAM) is None


@pytest.mark.parametrize("winner, hits, ending, setup", [("servers", 3, "winner", True), ("receivers", 3, "error", False)])
def test_only_a_winner_has_a_set_up_error(winner, hits, ending, setup):
    snap = {"servingTeam": "A", "receivingTeam": "B", "server": "a1", "returner": "b1", "serverSide": "right",
            "right": {"A": "a1", "B": "b1"}}
    court = {"A:right": [14, 13], "A:left": [6, 13], "B:right": [6, 31], "B:left": [14, 31]}
    shots = [{"court": court, "speeds": {"A:right": 9.0, "B:right": 9.0}} for _ in range(hits)]
    shots[1]["flight"], shots[2]["flight"] = dict(LONG), dict(HIGH)
    clip = {"tStart": 0, "tEnd": 9, "pops": [{"t": 1.0 + i} for i in range(hits)], "obs": {"shots": shots}}
    r = build_rally(clip, snap, winner, {"A": ["a1", "a2"], "B": ["b1", "b2"]}, InferParams(), 0.9)
    assert r["ending"]["type"] == ending and bool(r["ending"].get("setupError")) is setup
    assert r["shots"][2]["handed"] is True  # kept, so a corrected ending can use it
