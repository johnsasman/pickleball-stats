"""Following one ball (pipeline/track.py), picking the real hits (pipeline/hits.py), and process()'s settings."""
import ast
import math
import os
import unittest

import numpy as np

from pipeline.court import to_court, to_image
from pipeline.hits import likeliest
from pipeline.infer import InferParams, shot_teams
from pipeline.track import SOUND_LAG, ball_path

# a camera behind the near baseline: court corners at (300,1000) (1620,1000) (1200,300) (720,300)
def _homography():
    import cv2
    img = np.float32([[300, 1000], [1620, 1000], [1200, 300], [720, 300]])
    return cv2.getPerspectiveTransform(img, np.float32([[0, 0], [20, 0], [20, 44], [0, 44]])).astype(float)


H = _homography()


def ball(f):
    """Up the picture for a second, hit at frame 60, back down on another line."""
    return (900 + 2.0 * f, 800 - 7.0 * f + 0.02 * f * f) if f <= 60 else (1020 - 3.0 * (f - 60), 452 + 6.0 * (f - 60))


class Track(unittest.TestCase):
    def frames(self, hidden=()):
        out = []
        for f in range(121):
            c = [[100 + 3.0 * f, 420.0, 6, 0.84], [1700.0, 500.0, 6, 0.80]]  # another court's ball, something lying around
            if f not in hidden:
                c = [c[f % 2], [*ball(f), 6, 0.75]]  # never the detector's best spot
            out.append({"t": 5 + f / 60, "c": c})
        return out

    def test_follows_our_ball_not_the_neighbours(self):
        path, _ = ball_path(self.frames(), H, [6 + SOUND_LAG], 0, 99)
        self.assertLess(max(math.dist(path[f][:2], ball(f)) for f in range(121)), 2)

    def test_hidden_at_the_hit(self):
        path, _ = ball_path(self.frames(hidden=range(52, 69)), H, [6 + SOUND_LAG], 0, 99)
        self.assertFalse(path[60][2])
        self.assertLess(max(math.dist(path[f][:2], ball(f)) for f in range(121)), 25)

    def test_no_frames(self):
        self.assertEqual(ball_path([], H, [], 0, 1)[0], {})


class Hits(unittest.TestCase):
    def test_midflight_sound_goes(self):
        P = [[.1, .8, .1], [.1, .1, .8], [.7, .2, .1], [.1, .8, .1]]
        self.assertEqual(likeliest([0, 1.3, 1.8, 2.4], np.array(P)), {0: "A", 1: "B", 3: "A"})

    def test_ball_sides_trusted_more(self):
        snap = {"servingTeam": "A", "receivingTeam": "B"}
        self.assertEqual(shot_teams({"hitSide": ["A", "B", "A", "B"], "hitSideFrom": "ball"}, snap, 4, InferParams()), ["A", "B", "A", "B"])


class Settings(unittest.TestCase):
    def test_scoring_settings_never_overwritten(self):
        """Dec 24-28 2026: process() reused 'ip' for the in-point chances and every match failed at scoring."""
        with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "run.py")) as f:
            fn = next(n for n in ast.parse(f.read()).body if getattr(n, "name", "") == "process")
        sets = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "ip" and isinstance(n.ctx, ast.Store)]
        self.assertEqual(len(sets), 1)


if __name__ == "__main__":
    unittest.main()
