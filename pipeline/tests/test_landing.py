import unittest

import numpy as np

from pipeline.flight import fly
from pipeline.landing import sides, spot

CAM = {"f": 900.0, "R": np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), "cx": 960, "cy": 540}
CAM["tv"] = -CAM["R"] @ np.array([10.0, -8.0, 10.5])


class Landing(unittest.TestCase):
    def test_first_bounce_past_the_net(self):
        got = spot([(1.0, 5.0, 40.0), (1.6, 5.0, 46.0)], [], 0.0, None, "A", CAM)
        self.assertEqual((got["t"], got["by"]), (1.0, "seen"))
        self.assertAlmostEqual(got["y"], 40 - 48 * 0.12 / 10.5, places=1)  # moved from the ball's middle to the ground

    def test_own_side_and_net_are_no_landing(self):
        self.assertIsNone(spot([(1.0, 5.0, 10.0), (1.4, 5.0, 40.0)], [], 0.0, None, "A", CAM))
        self.assertIsNone(spot([(1.0, 5.0, 22.5)], [], 0.0, None, "A", CAM))

    def test_a_turn_at_a_hit_is_not_a_bounce(self):
        self.assertIsNone(spot([(0.05, 5.0, 40.0), (0.99, 5.0, 40.0)], [], 0.0, 1.0, "A", CAM))

    def test_missing_sides_follow_from_the_neighbours(self):
        self.assertEqual(sides([None, "A", None, None], 4), ["B", "A", "B", "A"])
        self.assertEqual(sides(None, 2), [None, None])

    def test_flight_fills_in_an_unseen_bounce(self):
        q = np.array([[10, 2, 3, 0, 45, 14, .65, .65]], float)
        down = int(np.argmax(fly(q, np.array([999]), 90)[0][:, 2] < 0.12))
        P = fly(q, np.array([down]), 90)[0]
        Q = P @ CAM["R"].T + CAM["tv"]
        uv = CAM["f"] * Q[:, :2] / Q[:, 2:] + [CAM["cx"], CAM["cy"]]
        seen = [(k / 60, *uv[k]) for k in range(3, 85) if abs(k - down) > 6]
        got = spot([], seen, 0.0, 88 / 60, "A", CAM)
        self.assertEqual(got["by"], "flight")
        self.assertLess(abs(got["y"] - P[down, 1]), 1.5)


if __name__ == "__main__":
    unittest.main()
