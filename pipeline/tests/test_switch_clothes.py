import unittest

import numpy as np

from pipeline.infer import video_flips


def rally(near, far, rng):
    j = lambda v: list(np.array(v, float) + rng.normal(0, 1.0, len(v)))
    return {"look": {"A:left": j(near[0]), "A:right": j(near[1]), "B:left": j(far[0]), "B:right": j(far[1])}}


class SwitchFromClothes(unittest.TestCase):
    red, blue = ([60, 10, -30], [30, 0, 15]), ([20, 2, -14], [40, 10, -16])

    def test_finds_the_change_of_ends(self):
        rng = np.random.default_rng(0)
        rs = [rally(self.red, self.blue, rng) for _ in range(8)] + [rally(self.blue, self.red, rng) for _ in range(7)]
        self.assertEqual(video_flips(rs), [0] * 8 + [1] * 7)

    def test_no_change_of_ends(self):
        rng = np.random.default_rng(1)
        self.assertIsNone(video_flips([rally(self.red, self.blue, rng) for _ in range(15)]))

    def test_partners_trading_sides_is_not_a_change_of_ends(self):
        rng = np.random.default_rng(2)
        swapped = ((self.red[1], self.red[0]), (self.blue[1], self.blue[0]))
        rs = [rally(*(swapped if i % 2 else (self.red, self.blue)), rng) for i in range(15)]
        self.assertIsNone(video_flips(rs))

    def test_too_few_sightings(self):
        rng = np.random.default_rng(3)
        self.assertIsNone(video_flips([rally(self.red, self.blue, rng)] * 3 + [{}] * 10))


if __name__ == "__main__":
    unittest.main()
