"""How hard the last ball was to reach (pipeline/reach.py), on flights made up from a known camera."""
import numpy as np
import pytest

from pipeline import flight, reach
from pipeline.tests.test_flight import CAM, court_map, see, shot
from pipeline.track import SOUND_LAG

T0, N = 10.0, 40


def player(x, y, tall=200.0):
    px, py = see(np.array([[x, y, 3.0]]))[0]
    return [x, y, tall, 0, 0, 0, 0, 0, int(px) + 30, int(py), int(px) + 35, int(py)]


def rally(start, speed, loser, lost=True):
    """One shot from the far side after an earlier one, and a near player (loser: where at the shot, where at the end)."""
    P = shot(start, speed, N)
    Q = shot((10, 8, 3), (0, 28, 14), 54)  # the ball before it, hit by the near side
    seen = [(T0 - 0.9 + k / 60 - SOUND_LAG, *see(Q[k:k + 1])[0]) for k in range(2, 52)]
    seen += [(T0 + k / 60 - SOUND_LAG, *see(P[k:k + 1])[0]) for k in range(2, N)]
    t1 = T0 + N / 60
    steps = []
    for i in range(140):
        s = np.clip((i * 0.1 - T0) / (N / 60), 0, 1)
        x, y = np.array(loser[0]) * (1 - s) + np.array(loser[1]) * s
        steps.append({"A:left": player(x, y), "B:left": player(start[0], start[1] + 1)})
    times = [T0 - 0.9, T0] + ([t1] if lost else [])
    return dict(zip(reach.NAMES, reach.rally(times, None, seen, reach.Players(steps), CAM, "A" if lost else "B", lost)))


def test_a_fast_ball_far_from_the_loser():
    far = rally((10, 30, 5), (0, -38, 2), ((3, 8), (8, 8)))
    near = rally((10, 30, 5), (0, -38, 2), ((9.5, 8), (9.5, 8)))
    assert far["need"] > near["need"] + 3
    assert far["behind"] == pytest.approx(2, abs=1.1) and far["gap"] == pytest.approx(N / 60, abs=0.02)
    assert far["mph"] == pytest.approx(23, abs=6)


def test_a_high_slow_ball_goes_up_and_slower():
    fast, slow = rally((10, 30, 5), (0, -38, 2), ((9, 8), (9, 8))), rally((10, 30, 2), (0, -24, 14), ((9, 8), (9, 8)))
    assert slow["rise"] > fast["rise"] + 15 and slow["mph"] < fast["mph"]


def test_nobody_touched_it_reads_the_closest_pass():
    r = rally((10, 30, 5), (0, -38, 2), ((3, 8), (3, 8)), lost=False)
    assert 0.1 <= r["gap"] <= reach.LOOK and r["need"] > 0 and r["arm"] == reach.MISSING


def test_read_saves_both_outcomes_for_both_sides(monkeypatch):
    monkeypatch.setattr(reach, "ball_path", lambda *a: ({}, 0.0))
    clips = [{"pops": [{"t": 1.0}, {"t": 2.0}], "obs": {"won": {}}}, {"pops": [{"t": 9.0}]}]
    frames = lambda a, b: [{"t": a + k / 60, "c": []} for k in range(30)]
    assert reach.read(clips, [1.0, 2.0], frames, court_map(), CAM, [{}] * 50) == 1
    got = clips[0]["obs"]["reach"]
    assert "won" in clips[0]["obs"] and "obs" not in clips[1]
    assert all(len(got[t][h]) == len(reach.NAMES) for t in "AB" for h in ("lost", "won"))
