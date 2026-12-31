"""Where a missed shot went (pipeline/miss.py)."""
import numpy as np
import pytest

from pipeline import ending, miss
from pipeline.infer import swap_obs
from pipeline.tests.test_flight import court_map
from pipeline.track import SOUND_LAG

ROW = 48


def says(place):
    return {"trees": [[[-1, 0, 0, 0, [float(p == place) for p in miss.PLACES]]]]}


def reading(way=1, over=None):
    r = [0.0] * ROW
    r[0], r[3:9] = way, [*(over or (9, miss.NONE, miss.NONE)), 9, miss.NONE, miss.NONE]
    return r


@pytest.mark.parametrize("over, place", [
    ((1.0, 11.6, 24.8), "long"), ((1.0, -2.0, 10.0), "wide_left"), ((1.0, 22.0, 10.0), "wide_right"),
    ((1.0, 19.8, 23.7), "long"),    # just inside the sideline, past the baseline (IMG_4794 1:17)
    ((1.0, 10.0, 10.0), "net"), ((1.0, 10.0, 60.0), "net")])  # landed in, or far beyond the court: left to the check
def test_a_bounce_outside_a_line_settles_it(over, place):
    assert miss.place(reading(1, over), False, True, 4, says("net")) == place


def test_left_and_right_are_the_hitters():
    assert miss.place(reading(1), False, True, 4, says("wide_left")) == "wide_left"
    assert miss.place(reading(-1), False, True, 4, says("wide_left")) == "wide_right"
    assert miss.place(reading(-1, (1.0, 22.0, 10.0)), False, True, 4, says("net")) == "wide_left"
    assert miss.place(reading(-1), False, True, 4, says("long")) == "long"


def test_nothing_without_the_ball_or_the_model():
    assert miss.place(None, False, True, 4, says("net")) is None and miss.place(reading(), False, True, 4, None) is None


def rally(kind, **more):
    return {"shots": [{"hitter": "a"}] * 4, "ending": {"type": kind, "player": "a", "missLocation": None, **more}}


def test_filled_in_on_misses_only():
    for kind, more, key in (("error", {}, "missLocation"), ("serve_fault", {}, "missLocation"), ("winner", {"forced": True, "touch": {}}, "touchMiss")):
        r = rally(kind, **more)
        ending.place_miss(r, {"A": None, "B": reading()}, "A", "B", says("net"))
        assert r["ending"][key] == "net"
    for kind, reads in (("winner", {"B": reading()}), ("replay", {"B": reading()}), ("error", None), ("error", {"A": reading(), "B": None})):
        r = rally(kind)
        ending.place_miss(r, reads, "A", "B", says("net"))
        assert r["ending"]["missLocation"] is None and "touchMiss" not in r["ending"]


def test_the_reading_follows_the_teams_when_they_change_ends():
    assert swap_obs({"miss": {"A": [1.0], "B": [-1.0]}})["miss"] == {"B": [1.0], "A": [-1.0]}


def ball(spots):
    inv, path = np.linalg.inv(court_map()), {}
    for k, (x, y, up) in enumerate(spots):  # up: pixels above the ground
        u, v, w = inv @ np.array([x, y, 1.0])
        path[k] = (u / w, v / w - up, True)
    return path


def test_a_ball_that_bounces_on_toward_the_net():
    hop = lambda n: [40 * (1 - ((i - n / 2) / (n / 2)) ** 2) for i in range(n)]
    ups = [40 * (1 - (i / 20) ** 2) for i in range(20)] + hop(20) + hop(20)
    on = miss.read(ball([(10, 40 - 0.2 * i, u) for i, u in enumerate(ups)]), 0.0, court_map(), SOUND_LAG, False)
    assert len(on) == ROW and on[0] == -1 and on[-12] >= 1 and on[-10] > 2  # one bounce went on toward the net, by some feet


def test_too_little_of_the_ball_is_not_read():
    assert miss.read({k: (5.0, 5.0, True) for k in range(5)}, 0.0, court_map(), SOUND_LAG, True) is None


def test_the_saved_check_fits_the_reading():
    m = miss.load_model()
    n = ROW + 3
    assert m and all(node[0] < n and (node[0] >= 0 or len(node[4]) == len(miss.PLACES)) for t in m["trees"] for node in t)
