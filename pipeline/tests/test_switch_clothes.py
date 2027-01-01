import unittest
from unittest import mock

import numpy as np

from pipeline import infer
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


class LateSwitch(unittest.TestCase):
    """The score says the teams change ends at rally 8; the clothes show they played one more first."""

    def switched_at(self, late_fit):
        rng = np.random.default_rng(4)
        red, blue = SwitchFromClothes.red, SwitchFromClothes.blue
        clips = [{"tStart": 10.0 * i, "pops": [{"t": 10.0 * i}], "obs": rally(*((red, blue) if i < 9 else (blue, red)), rng)} for i in range(16)]
        fit = {8: 50.0, 9: late_fit}

        def plain(cl, setup, p):
            first = next(i for i in range(16) if cl[i]["obs"]["look"]["A:left"] is not orig[i]["A:left"])
            return {}, {}, [{"kind": "win"}] * 16, fit.get(first, 0.0)

        orig = [c["obs"]["look"] for c in clips]
        with mock.patch.object(infer, "_infer_plain", plain), mock.patch.object(infer, "decode", lambda *a: None), \
                mock.patch.object(infer, "action_flips", lambda *a: [0] * 8 + [1] * 8), mock.patch("pipeline.identity.label_looks"):
            return infer.infer_match(clips, {"switchEnds": {"midpoint": "every"}})[0]["endSwitches"]

    def test_the_clothes_win_when_the_match_fits_better(self):
        self.assertEqual(self.switched_at(55.0), [90.0])

    def test_the_score_wins_otherwise(self):
        self.assertEqual(self.switched_at(50.5), [80.0])


if __name__ == "__main__":
    unittest.main()
