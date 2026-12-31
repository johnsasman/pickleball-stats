import unittest

import numpy as np

from pipeline import strays


def clip(*qs):
    return {"tStart": 0.0, "tEnd": qs[-1]["t"] + 1.5, "pops": list(qs)}


class StrayLastSounds(unittest.TestCase):
    rows = [[1.0, -20, 12, -40],      # serve: sharp, bright
            [2.2, -22, 11, -41],      # return
            [3.4, -25, 10, -42],      # a real last hit
            [10.0, -20, 12, -40], [11.2, -22, 11, -41],
            [12.5, -30, 2.0, -45],    # a yell: slow fade
            [20.0, -20, 12, -40], [21.2, -22, 11, -41],
            [22.4, -26, 10, -60]]     # dull (band 34 dB under loudness)

    def test_keeps_a_real_last_hit(self):
        c = clip({"t": 1.0}, {"t": 2.2}, {"t": 3.4, "lag": 0.9})
        out, gone = strays.drop_last([c], self.rows, 1.5)
        self.assertEqual(gone, [])
        self.assertEqual(len(out[0]["pops"]), 3)

    def test_drops_a_yell(self):
        out, gone = strays.drop_last([clip({"t": 10.0}, {"t": 11.2}, {"t": 12.5, "lag": 0.0})], self.rows, 1.5)
        self.assertEqual(gone, [12.5])
        self.assertEqual(out[0]["tEnd"], 12.7)

    def test_dull_sound_only_when_the_ball_ignored_it(self):
        dull = lambda lag: clip({"t": 20.0}, {"t": 21.2}, {"t": 22.4, "lag": lag})
        self.assertEqual(strays.drop_last([dull(0.05)], self.rows, 1.5)[1], [])
        self.assertEqual(strays.drop_last([dull(0.8)], self.rows, 1.5)[1], [22.4])

    def test_never_touches_serve_and_return(self):
        c = clip({"t": 10.0}, {"t": 12.5, "lag": 1.0})
        self.assertEqual(strays.drop_last([c], self.rows, 1.5)[1], [])

    def test_hit_with_no_sound_is_kept(self):
        c = clip({"t": 10.0}, {"t": 11.2}, {"t": 12.9})  # put back from the ball alone
        self.assertEqual(strays.drop_last([c], self.rows, 1.5)[1], [])

    def test_read_on_a_click_and_a_hum(self):
        sr = 44100
        x = np.random.default_rng(0).normal(0, 1e-4, sr * 3)
        i = sr
        x[i:i + 200] += np.exp(-np.arange(200) / 30) * np.random.default_rng(1).normal(0, 0.5, 200)  # sharp click
        j = 2 * sr
        x[j:j + 4000] += 0.05 * np.sin(2 * np.pi * 400 * np.arange(4000) / sr)  # slow, dull tone
        rows = strays.read(x.astype(np.float32), sr)
        click = min(rows, key=lambda r: abs(r[0] - 1.0))
        self.assertLess(abs(click[0] - 1.0), 0.03)
        self.assertGreater(click[2], strays.DECAY_DB)


if __name__ == "__main__":
    unittest.main()
