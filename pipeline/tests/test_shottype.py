import unittest

import numpy as np

from pipeline import flight, shottype
from pipeline.shottype import name

TEAMS = {"A": ["a1", "a2"], "B": ["b1", "b2"]}
UP, BACK = {"A": 14.0, "B": 30.0}, {"A": 2.0, "B": 42.0}


def shot(t, hitter, mph=None, deep=0.0, rise=20, top=5.0, back=(), **more):
    """A hit with everyone at the kitchen but the players in back."""
    spots = {p: [10.0, (BACK if p in back else UP)[team]] for team, ps in TEAMS.items() for p in ps}
    f = {"mph": mph, "deep": deep, "rise": rise, "top": top, **more} if mph else None
    return {"t": t, "hitter": hitter, "spots": spots, "flight": f}


def types(*later):
    """The types of the shots after a serve, a return and a 3rd-shot drop."""
    return name([shot(0, "b1"), shot(1, "a1"), shot(2, "b1", 15, back=("b1", "b2")), *later], TEAMS)[2:]


class Definitions(unittest.TestCase):
    def test_from_the_back(self):
        self.assertEqual(types(shot(3, "a1", 30, 12, back=("a1",)), shot(4, "b1", 15, back=("b1",)))[1:], ["drive", "drop"])

    def test_slow_but_deep_is_not_a_drop(self):
        self.assertEqual(types(shot(3, "a1", 15, 14, back=("a1",)))[1], "drive")

    def test_dink_speedup_counter_counter_reset_dink(self):
        got = types(shot(3, "a1", 10), shot(4, "b1", 25, 9), shot(5, "a1", 25, 9), shot(6, "b2", 25, 9), shot(7, "a2", 10), shot(8, "b1", 10))
        self.assertEqual(got[1:], ["dink", "speedup", "counter", "counter", "reset", "dink"])

    def test_slow_after_a_fast_hit_is_a_reset(self):  # John: dinks are slow balls not after a fast hit
        self.assertEqual(types(shot(3, "a1", 25), shot(4, "b1", 10), shot(5, "a1", 10))[1:], ["speedup", "reset", "dink"])
        self.assertEqual(types(shot(3, "a1", 30, 12, back=("a1",)), shot(4, "b1", 10))[1:], ["drive", "reset"])
        self.assertEqual(types(shot(3, "a1", 40, 10, -5, 7.0, overHead=0.2), shot(4, "b1", 10))[1:], ["smash", "reset"])

    def test_an_arc_that_comes_down_short_is_slow(self):  # John's tags: soft balls reach 20 mph, hard ones fly flat or deep
        self.assertEqual(types(shot(3, "a1", 21, 2, 25))[1], "dink")
        self.assertEqual(types(shot(3, "a1", 21, 2, 0))[1], "speedup")
        self.assertEqual(types(shot(3, "a1", 21, 2, 25, back=("a1",)))[1], "drop")
        self.assertEqual(types(shot(3, "a1", 15, 8, 30, back=("b1", "b2")))[1], "kdrive")

    def test_high_drop_is_not_a_lob_and_kitchen_drive_is_not_an_overhand(self):
        self.assertEqual(types(shot(3, "a1", 13, 1, 46, 10.9, back=("a1",)))[1], "drop")
        self.assertEqual(types(shot(3, "a1", 30, 6, -6, 6.0, overHead=0.0, back=("b1", "b2")))[1], "kdrive")

    def test_kitchen_drop_and_drive(self):
        back = ("b1", "b2")
        self.assertEqual(types(shot(3, "a1", 12, 1, back=back))[1], "kdrop")
        self.assertEqual(types(shot(3, "a1", 25, 12, back=back))[1], "kdrive")

    def test_the_opponent_who_plays_it_counts(self):
        self.assertEqual(types(shot(3, "a1", 25, 12, back=("b2",)), shot(4, "b2", 15, back=("b2",)))[1], "kdrive")
        self.assertEqual(types(shot(3, "a1", 25, 12, back=("b2",)), shot(4, "b1", 15, back=("b2",)))[1], "speedup")

    def test_lob_and_overhand(self):
        self.assertEqual(types(shot(3, "a1", 12, 12, 50, 15.0), shot(4, "b1", 40, 10, -5, 7.0, overHead=0.2))[1:], ["lob", "smash"])

    def test_a_slower_overhand_needs_the_arm_well_up(self):
        high = lambda up, mph=31: types(shot(3, "a1", 12), shot(4, "b1", mph, 10, 4, 7.0, overHead=up))[-1]  # noqa: E731
        self.assertEqual([high(0.17), high(0.02), high(0.17, 24)], ["smash", "speedup", "speedup"])

    def test_a_ball_that_climbed_out_of_the_picture_is_a_lob(self):
        s = shot(3, "a1", back=("a1",))
        self.assertEqual(types({**s, "flight": {"lob": True}}, shot(5, "b1", 10))[1], "lob")

    def test_soft_arc_taken_in_the_air_at_the_kitchen_is_slow(self):
        for met, want in ((False, "drop"), (True, "drive")):
            self.assertEqual(types(shot(3, "a1", 20, 9, 28, back=("a1",), bounced=met), shot(4, "b1", 10))[1], want)
        self.assertEqual(types(shot(3, "a1", 25, 9, 20, back=("a1",), bounced=False), shot(4, "b1", 10))[1], "drive")

    def test_five_feet_back_is_still_at_the_kitchen(self):
        for y, want in ((10.1, "dink"), (9.5, "drop")):  # 4.9 and 5.5 feet behind the line
            s = shot(3, "a1", 12)
            s["spots"]["a1"] = [10.0, y]
            self.assertEqual(types(s)[1], want)

    def test_no_flight_uses_the_time_between_hits(self):
        self.assertEqual(types(shot(3, "a1"), shot(4.4, "b1", 10))[1], "dink")
        self.assertEqual(types(shot(3, "a1"), shot(3.4, "b1", 10))[1], "speedup")

    def test_third_shot_stays_drive_drop_or_lob(self):
        s = [shot(0, "b1"), shot(1, "a1"), shot(2, "b1", 25, 12, back=("a1", "a2"))]
        self.assertEqual(name(s, TEAMS)[2], "drive")

    def test_serve_return_and_unseen_players(self):
        self.assertEqual(name([shot(0, "b1", 30), shot(1, "a1", 30), {"t": 2, "hitter": "b1", "spots": {}, "flight": None}], TEAMS), [None] * 3)


class Measured(unittest.TestCase):
    CAM = {"f": 920.0, "R": np.array([[1, 0, 0], [0, -0.26, -0.966], [0, 0.966, -0.26]]), "tv": None, "cx": 960, "cy": 540}

    def test_reads_a_flight_back(self):
        cam = {**self.CAM, "tv": -self.CAM["R"] @ np.array([10.0, -8.5, 10.5])}
        for vy, vz, want in ((62.0, 6.0, "drive"), (32.0, 17.0, "drop")):
            q = np.array([[8.0, 2.0, 2.5, 2.0, vy, vz, 0.65, 0.65]])
            P = flight.fly(q, np.array([flight.NONE]), 40)[0]
            Q = P @ cam["R"].T + cam["tv"]
            uv = np.c_[cam["f"] * Q[:, 0] / Q[:, 2] + 960, cam["f"] * Q[:, 1] / Q[:, 2] + 540]
            m = shottype.measure(flight.fit(np.arange(40), uv, 40, cam, ends=((8, 2, 2.5, 2.5), None)))
            s = [shot(0, "b1"), shot(1, "a1"), {**shot(2, "a1", back=("a1",)), "flight": m}]
            self.assertEqual(name(s, TEAMS)[2], want, m)

    def test_reads_a_lob_from_its_first_climb(self):
        cam = {**self.CAM, "tv": -self.CAM["R"] @ np.array([10.0, -8.5, 10.5])}
        for vz, want in ((32.0, True), (17.0, False)):
            P = flight.fly(np.array([[8.0, 2.0, 2.5, 2.0, 24.0, vz, 0.65, 0.65]]), np.array([flight.NONE]), 24)[0]
            Q = P @ cam["R"].T + cam["tv"]
            seen = [(1 - shottype.SOUND_LAG + i / 60, cam["f"] * q[0] / q[2] + 960, cam["f"] * q[1] / q[2] + 540) for i, q in enumerate(Q)]
            shots = [{"court": {"A:left": [8.0, 2.0]}}, {"court": {"B:left": [9.0, 38.0]}}]
            self.assertEqual(shottype._lob([1.0, 2.9], 0, shots, ["A", "B"], seen, [z[0] for z in seen], cam), want)


if __name__ == "__main__":
    unittest.main()


class Bounced(unittest.TestCase):
    def test_an_unread_ball_is_judged_by_the_arm_the_time_and_the_place(self):
        before = [shot(0, "b1"), shot(1, "a1"), shot(2, "b1")]
        how = lambda s: shottype.contact([*before, s], 3)  # noqa: E731
        self.assertEqual(how(shot(4, "a1", 40, overHead=0.1)), "volley")  # taken overhead, after a lob
        self.assertEqual(how(shot(4, "a1", 40, overHead=-0.3)), "bounce")
        self.assertEqual(how(shot(2.8, "a1")), "volley")  # straight back from the kitchen
        self.assertEqual(how(shot(2.8, "a1", back=("a1",))), "bounce")
        self.assertIsNone(shottype.contact(before, 2))

    def test_the_flight_before_a_hit_makes_it_a_volley_or_not(self):
        from pipeline.infer import InferParams, build_rally
        ts = [0.0, 1.2, 2.5, 3.6, 4.6, 5.7]
        shots = [{"speeds": {}, "wings": {}} for _ in ts]
        shots[2]["flight"], shots[3]["flight"], shots[1]["flight"] = {"mph": 15, "deep": 0, "rise": 30, "top": 5, "bounced": True}, \
            {"mph": 25, "deep": 9, "rise": 5, "top": 4, "bounced": False}, None
        snap = {"servingTeam": "A", "receivingTeam": "B", "server": "a1", "serverNumber": 2, "serverSide": "right", "returner": "b1",
                "serverPartner": "a2", "score": (0, 0), "right": {"A": "a1", "B": "b1"}}
        r = build_rally({"tStart": 0, "tEnd": 7, "pops": [{"t": t} for t in ts], "obs": {"shots": shots}}, snap, "receivers", TEAMS, InferParams(), 0.9)
        got = [s.get("contact") for s in r["shots"]]
        self.assertEqual(got[:5], [None, None, None, "bounce", "volley"])


class Spots(unittest.TestCase):
    def test_where_everyone_stood_is_saved_by_player(self):  # the shot map reads it
        from pipeline.infer import InferParams, build_rally
        court = {"A:right": [15.04, -1.26, "cut"], "A:left": [4.0, 14.5], "B:right": [5.0, 45.0], "B:left": [16.0, 30.0]}
        shots = [{"speeds": {}, "wings": {}, "court": court}, {"speeds": {}, "wings": {}, "court": court, "swapped": {"A": True}}, {"speeds": {}, "wings": {}}]
        snap = {"servingTeam": "A", "receivingTeam": "B", "server": "a1", "serverNumber": 2, "serverSide": "right", "returner": "b1",
                "serverPartner": "a2", "score": (0, 0), "right": {"A": "a1", "B": "b1"}}
        r = build_rally({"tStart": 0, "tEnd": 4, "pops": [{"t": t} for t in (0.0, 1.2, 2.5)], "obs": {"shots": shots}}, snap, "servers", TEAMS, InferParams(), 0.9)
        self.assertEqual(r["shots"][0]["spots"], {"a1": [15.0, -1.3, "cut"], "a2": [4.0, 14.5], "b1": [5.0, 45.0], "b2": [16.0, 30.0]})
        self.assertEqual(r["shots"][1]["spots"]["a2"], [15.0, -1.3, "cut"])  # partners traded sides
        self.assertNotIn("spots", r["shots"][2])
