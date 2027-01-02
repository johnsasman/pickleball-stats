"""Which partner hit it: the closest hand to the ball (who.py) and the partners' sides through a rally (identity.py)."""
import unittest
from unittest import mock

from pipeline import who
from pipeline.identity import _lock_sides
from pipeline.infer import InferParams, _hitter, shot_teams, swap_obs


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


    def test_the_ball_leaves_from_the_hitter(self):
        path = {k: (500.0, 300.0, k < 55) for k in range(50, 57)}  # from a stray spot, filled in by the left player's hand
        path.update({k: (700.0 + 5 * (k - 57), 250.0 - 8 * (k - 57), True) for k in range(57, 80)})  # leaves from the right one's
        q = {"t": 1.0, "pose": [None, None, None, {"A:left": player(500, 300), "A:right": player(690, 280)}, None]}
        d = who.distances(q, path, 0.0)
        self.assertLess(d["A:right"], d["A:left"])


class Followed(unittest.TestCase):
    """One person seen twice for a moment must not swap the partners' names (IMG_4792 2:49)."""

    def looks(self, n=30):
        return [{"A:right": [14.0, 13.0], "A:left": [6.0, 5.0], "B:left": [15.0, 30.0], "B:right": [5.0, 31.0]} for _ in range(n)]

    def test_second_detection_is_not_the_partner(self):
        F = self.looks()
        F[20] = {**F[20], "A:right": [6.3, 4.8], "A:left": [4.0, 6.0]}
        p = who.Partners(F, 0.5, 2.5)
        self.assertEqual(p.names({"A:right": (6.3, 4.8), "A:left": (4.0, 6.0)}, 2.0), {"A:right": "A:left"})
        self.assertEqual(p.names({"A:right": (14, 13), "A:left": (6, 5)}, 1.5), {"A:right": "A:right", "A:left": "A:left"})

    def test_start_on_a_second_detection(self):
        F = self.looks()
        F[0] = {"A:right": [6.0, 5.0], "A:left": [4.0, 6.0]}
        self.assertEqual(who.Partners(F, 0.5, 2.5).names({"A:right": (14, 13)}, 1.0), {"A:right": "A:right"})

    def test_partners_who_really_change_sides_keep_their_names(self):
        F = self.looks(40)
        for i in range(15, 40):  # crossing over two seconds
            k = min(1, (i - 15) / 20)
            a, b = [14 - 8 * k, 13.0], [6 + 8 * k, 1.0]
            F[i] = {"A:right": a if a[0] > b[0] else b, "A:left": b if a[0] > b[0] else a}
        self.assertEqual(who.Partners(F, 0.5, 3.5).names({"A:right": (14, 1), "A:left": (6, 13)}, 3.8), {"A:right": "A:left", "A:left": "A:right"})

    def test_shots_and_poses_are_renamed(self):
        F = self.looks()
        F[20] = {**F[20], "A:right": [6.3, 4.8], "A:left": [4.0, 6.0]}
        me, ghost = [6.3, 4.8, 100], [4.0, 6.0, 90]
        so = {"court": {"A:right": me[:2], "A:left": ghost[:2]}, "speeds": {"A:right": 0.9, "A:left": 0.1}}
        q = who.steady({"t": 2.0, "pose": [None, None, None, {"A:right": me, "A:left": ghost}, None]}, so, who.Partners(F, 0.5, 2.5))
        self.assertEqual(q["pose"][3], {"A:left": me})
        self.assertEqual(so, {"court": {"A:left": me[:2]}, "speeds": {"A:left": 0.9}})

    def test_nobody_seen(self):
        self.assertEqual(who.Partners([{}] * 30, 0.5, 2.5).names({"A:left": (1, 2)}, 1.0), {"A:left": "A:left"})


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

    def test_unread_returns_are_forehands_and_overhands_keep_their_reading(self):
        shots = [{"n": 2, "hitter": "r", "wing": None}, {"n": 2, "hitter": "r", "wing": "backhand"}, {"n": 3, "hitter": "r", "wing": None},
                 {"n": 5, "hitter": "r", "wing": None, "type": "smash", "ball": [-0.3, "R"]}]
        who.wings([{"shots": shots, "ending": {}}])
        self.assertEqual([x["wing"] for x in shots], ["forehand", "backhand", None, "backhand"])

    def test_a_hit_nobody_heard_is_read_from_the_video(self):
        import numpy as np
        a, kp = body(470, "R"), np.zeros((17, 3))
        for n, j in enumerate(who.KP):
            kp[j] = [*a[3 + 2 * n:5 + 2 * n], 0.9 if any(a[3 + 2 * n:5 + 2 * n]) else 0]
        va = mock.Mock(slots_at=lambda t: {"A:left": {"kp": kp, "height": a[2], "court": {"x": a[0], "y": a[1]}}})
        q = {"t": 1.0}
        self.assertEqual(who.ball_sides(who.unheard(q, va), self.PATH, 0.0), {"A:left": self.side("A:left", 470)})
        self.assertNotIn("pose", q)
        self.assertEqual(who.unheard(q, mock.Mock(slots_at=lambda t: {})), q)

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


class MissedHit(unittest.TestCase):
    """A hit nobody recorded must not hand the next one to the other team."""
    SNAP = {"servingTeam": "A", "receivingTeam": "B"}

    def teams(self, ts, side):
        return "".join(shot_teams({"hitSide": list(side), "hitSideFrom": "ball", "shots": [{"t": t} for t in ts]}, self.SNAP, len(ts), InferParams()))

    def test_last_hit_keeps_its_team_after_a_missed_one(self):
        self.assertEqual(self.teams([0, 1.4, 2.8, 4.6], "ABAA"), "ABAA")

    def test_close_together_teams_still_take_turns(self):
        self.assertEqual(self.teams([0, 1.4, 2.8, 3.5, 4.2], "ABAAA"), "ABABA")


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
