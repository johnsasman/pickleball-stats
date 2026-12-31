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

    def test_kitchen_drop_and_drive(self):
        back = ("b1", "b2")
        self.assertEqual(types(shot(3, "a1", 12, 1, back=back))[1], "kdrop")
        self.assertEqual(types(shot(3, "a1", 25, 12, back=back))[1], "kdrive")

    def test_the_opponent_who_plays_it_counts(self):
        self.assertEqual(types(shot(3, "a1", 25, 12, back=("b2",)), shot(4, "b2", 15, back=("b2",)))[1], "kdrive")
        self.assertEqual(types(shot(3, "a1", 25, 12, back=("b2",)), shot(4, "b1", 15, back=("b2",)))[1], "speedup")

    def test_lob_and_overhand(self):
        self.assertEqual(types(shot(3, "a1", 12, 12, 50, 15.0), shot(4, "b1", 40, 10, -5, 7.0, overHead=0.2))[1:], ["lob", "smash"])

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


if __name__ == "__main__":
    unittest.main()
