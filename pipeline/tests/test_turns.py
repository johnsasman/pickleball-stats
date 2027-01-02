"""Teams take turns hitting, and a serve that lands in the kitchen is a fault (IMG_4792 2:05 and 8:34)."""
import pytest

from pipeline.infer import InferParams, back_and_forth, build_rally, shot_teams

P, TEAMS = InferParams(), {"A": ["a1", "a2"], "B": ["b1", "b2"]}
SNAP = {"servingTeam": "A", "receivingTeam": "B", "server": "a1", "returner": "b1", "serverSide": "right",
        "right": {"A": "a1", "B": "b1"}}


def rally(ts, sides, winner, land=None, **obs):
    shots = [{"t": t, "speeds": {"A:right": 0.3, "A:left": 0.1, "B:right": 0.3, "B:left": 0.1}} for t in ts]
    if land is not None:
        shots[0]["land"] = {"by": "seen", "x": 6.0, "y": land}
    clip = {"tStart": 0, "tEnd": ts[-1] + 1.5, "pops": [{"t": t} for t in ts],
            "obs": {"shots": shots, "hitSide": list(sides), "hitSideFrom": "ball", **obs}}
    return build_rally(clip, SNAP, winner, TEAMS, P, 0.97)


def team(r):
    return "".join(s["hitter"][0].upper() if s["hitter"] else "-" for s in r["shots"])


def test_a_return_read_as_the_servers_is_the_receivers_error():
    r = rally([127.109, 128.229], "AA", "servers")
    assert team(r) == "AB" and r["shots"][1]["hitter"] == "b1"
    assert (r["lastGoodShot"], r["ending"]["type"], r["ending"]["player"]) == (1, "error", "b1")


def test_the_return_is_the_receivers_when_the_score_is_worked_out_too():
    obs = {"shots": [{"t": 0.0}, {"t": 1.2}], "hitSide": ["A", "A"], "hitSideFrom": "ball"}
    assert shot_teams(obs, SNAP, 2, P) == ["A", "B"]


def test_a_return_nobody_heard_is_put_back():
    r = rally([0.0, 2.5, 3.3], "AAB", "servers")
    assert team(r) == "ABAB" and [s["n"] for s in r["shots"]] == [1, 2, 3, 4]
    assert r["shots"][1]["t"] == 1.25 and r["shots"][1]["hitter"] == "b1"
    assert r["lastGoodShot"] == 3 and r["review"]["flagged"]


@pytest.mark.parametrize("ts, teams, want", [
    ([0, 1.3, 1.8, 2.6], "ABBA", [(0, "A", 0), (1, "B", 1.3), (3, "A", 2.6)]),          # a stray sound right after a hit
    ([0, 1.3, 3.3], "ABB", [(0, "A", 0), (1, "B", 1.3), (None, "A", 2.3), (2, "B", 3.3)]),  # a hit nobody heard
    ([0, 0.6, 1.5], "AAB", [(0, "A", 0), (2, "B", 1.5)]),                               # too soon to be the return
    ([0, 1.3, 2.6], "ABA", [(0, "A", 0), (1, "B", 1.3), (2, "A", 2.6)])])
def test_back_and_forth(ts, teams, want):
    assert back_and_forth(ts, list(teams), P) == want


@pytest.mark.parametrize("winner", ["servers", "receivers"])
@pytest.mark.parametrize("sides, ts", [("AAB", [0, 0.5, 1.4]), ("ABB", [0, 1.3, 1.8]), ("ABAAB", [0, 1.3, 2.6, 3.0, 3.9]), ("AA", [0, 0.5])])
def test_the_ending_always_fits_the_hits(sides, ts, winner):
    r = rally(ts, sides, winner)
    n, e, t = r["lastGoodShot"], r["ending"], team(r)
    assert all(a != b for a, b in zip(t, t[1:])) and (n % 2 == 1) == (winner == "servers")
    assert e["player"] == r["shots"][n - 1 if e["type"] == "winner" else n]["hitter"]


def test_a_serve_in_the_kitchen_is_a_fault():
    for land in (14.67, 16.0):  # four inches past the line, and in the kitchen; from the far side
        r = rally([0.0, 1.58, 3.08], "ABA", "receivers", land)
        assert (len(r["shots"]), r["lastGoodShot"], r["ending"]) == (1, 0, {"type": "serve_fault", "player": "a1", "missLocation": "short"})
        assert r["review"]["flagged"]


@pytest.mark.parametrize("ts, sides, winner, land", [
    ([0, 1.5, 3.0], "ABA", "receivers", 12.5),               # clearly past the line
    ([0, 1.5, 3.0], "ABA", "servers", 14.67),                # the servers won it, so it was no fault
    ([0, 1.5, 3.0, 4.2], "ABAB", "receivers", 14.67)])       # played on
def test_a_serve_that_was_good(ts, sides, winner, land):
    r = rally(ts, sides, winner, land)
    assert r["ending"]["type"] != "serve_fault" and len(r["shots"]) == len(ts)


def test_a_hit_by_the_winners_after_the_ball_was_out_does_not_count():
    r = rally([0.0, 1.5, 3.0, 4.5, 6.0], "ABABA", "servers", dead={"miss": "long"})
    assert team(r) == "ABAB" and r["lastGoodShot"] == 3 and r["review"]["flagged"]
    assert (r["ending"]["type"], r["ending"]["player"], r["ending"]["missLocation"]) == ("error", r["shots"][3]["hitter"], "long")
    r = rally([0.0, 1.5, 3.0, 4.5, 6.0], "ABABA", "receivers", dead={"miss": "long"})  # the losers hit last: their miss stays
    assert team(r) == "ABABA" and r["lastGoodShot"] == 4


def test_a_return_that_won_the_point_was_hit_after_a_serve_fault():
    r = rally([0.0, 1.5], "AB", "receivers")
    assert team(r) == "A" and (r["lastGoodShot"], r["ending"]["type"], r["ending"]["player"]) == (0, "serve_fault", "a1")
    r = rally([0.0, 1.5], "AB", "receivers", played=True)  # a third sound was heard, and the ball flew past it: played on
    assert team(r) == "AB" and r["ending"]["type"] != "serve_fault"
