"""Which partner hit it: the closest hand to the ball (who.py) and the partners' sides through a rally (identity.py)."""
import unittest
from unittest import mock

from pipeline import who
from pipeline.identity import _lock_sides
from pipeline.infer import _hitter, swap_obs


def player(x, y, h=100):
    return [0, 0, h] + [0] * 10 + [x, y, x + 20, y] + [0] * 4


class Who(unittest.TestCase):
    def setUp(self):
        self.path = {k: (500.0, 300.0, True) for k in range(200)}

    def test_closest_hand(self):
        q = {"t": 1.0, "pose": [None, None, None, {"A:left": player(480, 310), "A:right": player(900, 300)}, None]}
        d = who.distances(q, self.path, 0.0)
        self.assertLess(d["A:left"], 0.2)
        self.assertAlmostEqual(d["A:right"], 4.0)

    def test_player_hidden_at_the_hit_is_taken_from_just_before(self):
        q = {"t": 1.0, "pose": [None, None, {"A:left": player(500, 300)}, {"A:right": player(560, 300)}, None]}
        self.assertEqual(who.distances(q, self.path, 0.0), {"A:right": 0.6, "A:left": 0.0})

    def test_no_ball_no_reading(self):
        self.assertEqual(who.distances({"t": 9.0, "pose": [None, None, None, {"A:left": player(1, 1)}, None]}, self.path, 0.0), {})

    def test_closest_fills_the_shots(self):
        q = {"t": 1.0, "pose": [None, None, None, {"A:left": player(480, 310)}, None]}
        clip = {"pops": [q], "obs": {"shots": [{}]}}
        with mock.patch.object(who, "ball_path", return_value=(self.path, 0.0)):
            self.assertEqual(who.closest([clip], [q], lambda a, b: [], None), 1)
        self.assertIn("A:left", clip["obs"]["shots"][0]["ballDist"])

    def test_hand_at_the_ball_beats_the_faster_swing(self):
        so = {"speeds": {"p1": 0.9, "p2": 0.1}, "ballDist": {"p1": 1.4, "p2": 0.1, "p9": 0.0}}
        self.assertEqual(_hitter(["p1", "p2"], so)[0], "p2")
        self.assertEqual(_hitter(["p1", "p2"], {"speeds": so["speeds"]})[0], "p1")

    def test_teams_changing_ends_moves_the_reading(self):
        o = swap_obs({"shots": [{"ballDist": {"A:left": 0.1}}]})
        self.assertEqual(o["shots"][0]["ballDist"], {"B:left": 0.1})


def body(x, near_hand, h=100):
    """A player whose chest is at x, with the named hand ("L"/"R") at the ball (500, 300) and the other far off."""
    lw, rw = ((500, 300), (900, 900)) if near_hand == "L" else ((900, 900), (500, 300))
    return [0, 0, h, x, 200, x - 10, 250, x + 10, 250, 1, 1, 1, 1, *lw, *rw, 1, 1, 1, 1]


class Wing(unittest.TestCase):
    PATH = {k: (500.0, 300.0, True) for k in range(200)}

    def side(self, slot, x, hand="R"):
        return who.ball_sides({"t": 1.0, "pose": [None, None, {slot: body(x, hand)}, None, None]}, self.PATH, 0.0)[slot]

    def test_side_of_the_body_from_the_players_own_view(self):
        self.assertEqual(self.side("A:left", 470), [0.3, "R"])
        self.assertEqual(self.side("B:left", 470), [-0.3, "R"])  # the far side faces the camera

    def test_allows_for_the_camera_behind_the_court(self):  # a ball out in front looks shifted towards the middle
        import numpy as np
        cam = {"f": 920.0, "R": np.array([[1, 0, 0], [0, -0.26, -0.966], [0, 0.966, -0.26]]), "cx": 960, "cy": 540}
        cam["tv"] = -cam["R"] @ np.array([10.0, -8.5, 10.5])
        at = lambda x, y, team="A": who._ahead(cam, [x, y, 400 if team == "A" else 130])
        self.assertLess(at(16, 2), -0.1)
        self.assertGreater(at(4, 2), 0.1)
        self.assertAlmostEqual(at(10, 2), 0)
        self.assertGreater(at(16, 42, "B"), 0)  # the far side's front is towards the camera
        q = {"t": 1.0, "pose": [None, None, {"A:right": [16, 2, *body(510, "R")[2:]]}, None, None]}
        self.assertLess(who.ball_sides(q, self.PATH, 0.0)["A:right"][0], 0)
        self.assertGreater(who.ball_sides(q, self.PATH, 0.0, cam)["A:right"][0], 0)

    def test_a_serve_is_a_forehand(self):
        shots = [{"n": 1, "hitter": "r", "wing": "backhand", "ball": [-0.3, "R"]}, {"n": 2, "hitter": "r", "wing": None, "ball": [-0.3, "R"]}]
        who.wings([{"shots": shots, "ending": {}}])
        self.assertEqual([x["wing"] for x in shots], ["forehand", "backhand"])

    def test_no_reading_without_ball_or_shoulders(self):
        self.assertEqual(who.ball_sides({"t": 9.0, "pose": [None, None, {"A:left": body(470, "R")}, None, None]}, self.PATH, 0.0), {})
        self.assertEqual(who.ball_sides({"t": 1.0, "pose": [None, None, {"A:left": player(500, 300)}, None, None]}, self.PATH, 0.0), {})

    def test_right_and_left_handed(self):
        s = lambda p, b=None, w=None: {"hitter": p, "wing": w, **({"ball": b} if b else {})}
        shots = [s("r", [0.3, "R"]), s("r", [-0.3, "R"]), s("l", [-0.3, "L"]), s("l", [0.3, "L"]), s("r", None, "backhand")]
        touch = s("r", [0.3, "R"])
        who.wings([{"shots": shots, "ending": {"type": "winner", "touch": touch}}])
        self.assertEqual([x["wing"] for x in shots], ["forehand", "backhand", "forehand", "backhand", "backhand"])
        self.assertEqual(touch, {"hitter": "r", "wing": "forehand"})
        self.assertFalse(any("ball" in x for x in shots))


class Sides(unittest.TestCase):
    P, Q = [20.0] * 6, [80.0] * 6

    def swapped(self, order):
        """order: for each hit, whether P stands on the right ('P') or Q does ('Q'); P was read on the right at the serve"""
        shots = [{"looks": {"A:right": self.P if x == "P" else self.Q, "A:left": self.Q if x == "P" else self.P}} for x in order]
        import numpy as np
        ref = (np.array(self.P), np.array(self.Q))
        _lock_sides([{"obs": {"rightLook": {"A": 0}, "shots": shots}}], "A", {False: ref, True: ref})
        return "".join(".S"[s["swapped"]["A"]] for s in shots)

    def test_partners_trading_sides(self):
        self.assertEqual(self.swapped("PPQQQQ"), "..SSSS")

    def test_two_odd_looks_are_not_a_change(self):
        self.assertEqual(self.swapped("PPPQQPPP"), "........")

    def test_a_misread_serve_is_not_a_change(self):
        self.assertEqual(self.swapped("QQQQQQ"), "......")


if __name__ == "__main__":
    unittest.main()
