import unittest

import numpy as np

from pipeline import flight, speed

R = np.array([[1, 0, 0], [0, -0.26, -0.966], [0, 0.966, -0.26]])
CAM = {"f": 920.0, "R": R, "tv": -R @ np.array([10.0, -8.5, 10.5]), "cx": 960, "cy": 540}


def seen_of(q, n, t, lag=speed._flight.__globals__["SOUND_LAG"]):
    P = flight.fly(np.array([q]), np.array([flight.NONE]), n, speed.DRAG)[0]
    Q = P @ R.T + CAM["tv"]
    uv = np.c_[CAM["f"] * Q[:, 0] / Q[:, 2] + 960, CAM["f"] * Q[:, 1] / Q[:, 2] + 540]
    return P, [(t - lag + i / 60, u, v) for i, (u, v) in enumerate(uv)]


class Speed(unittest.TestCase):
    q = [8.0, 2.0, 2.5, 2.0, 62.0, 6.0, 0.65, 0.65]

    def shots(self, spot=(8.0, 2.0)):
        P, seen = seen_of(self.q, 40, 5.0)
        end = P[36]
        return [{"court": {"A:left": list(spot)}}, {"court": {"B:left": [float(end[0]), float(end[1])]}}], seen

    def test_reads_a_drive(self):
        shots, seen = self.shots()
        v = speed.estimate([5.0, 5.6], 0, shots, ["A", "B"], seen, {**CAM, "drag": speed.DRAG})
        self.assertAlmostEqual(v, np.linalg.norm(self.q[3:6]) * 0.6818, delta=2)

    def test_hit_a_few_frames_off_its_sound_or_at_the_partner(self):
        cam, want = {**CAM, "drag": speed.DRAG}, np.linalg.norm(self.q[3:6]) * 0.6818
        shots, seen = self.shots()
        late = [(t + 0.08, u, v) for t, u, v in seen]
        self.assertAlmostEqual(speed.estimate([5.0, 5.68], 0, shots, ["A", "B"], late, cam), want, delta=4)
        shots[0] = {"court": {"A:right": [17.0, 12.0], "A:left": [8.0, 2.0]}, "ballDist": {"A:right": 0.5, "A:left": 1.0}}
        self.assertAlmostEqual(speed.estimate([5.0, 5.6], 0, shots, ["A", "B"], seen, cam), want, delta=3)

    def test_no_speed_when_the_flight_is_not_clear(self):
        cam = {**CAM, "drag": speed.DRAG}
        shots, seen = self.shots()
        self.assertIsNone(speed.estimate([5.0, 5.6], 0, shots, ["B", "A"], seen, cam))  # going the wrong way
        self.assertIsNone(speed.estimate([5.0, 5.6], 0, shots, ["A", "B"], seen[:10], cam))  # hardly seen
        rng = np.random.default_rng(1)
        noisy = [(t, u + rng.normal(0, 60), v + rng.normal(0, 60)) for t, u, v in seen]
        self.assertIsNone(speed.estimate([5.0, 5.6], 0, shots, ["A", "B"], noisy, cam))


if __name__ == "__main__":
    unittest.main()
