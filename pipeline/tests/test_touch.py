"""A rally's soft last touch, too quiet for the loudness cut (pipeline/touch.py)."""
import numpy as np
import pytest

from pipeline import touch

ROWS = [[1.06, -20, 9, -35], [2.06, -21, 9, -36], [3.06, -37, 4, -45]]


def clip(n=2):
    return {"tStart": 0.0, "tEnd": n + 0.56, "pops": [{"t": k + 1.06, "db": -20.0, "side": "AB"[k % 2]} for k in range(n)]}


def run(monkeypatch, c, found, says, skip=()):
    monkeypatch.setattr(touch, "after", lambda *a: found)
    monkeypatch.setattr(touch, "chances", lambda model, X: np.array([[says[int(x[0])]] * 3 for x in X]))
    return touch.add_last([c], c["pops"], ROWS, None, np.eye(3), [], {}, None, 0.5, list(skip))


def test_adds_the_likeliest_touch_for_the_other_team(monkeypatch):
    out, new = run(monkeypatch, clip(), [(2.7, [0.0], 0.4), (3.0, [1.0], 0.3)], [0.65, 0.9])
    assert new == [3.06]
    last = out[0]["pops"][-1]
    assert last["side"] == "A" and last["silent"] and out[0]["tEnd"] == 3.56 and len(out[0]["pops"]) == 3


@pytest.mark.parametrize("c, found, says, skip", [
    (clip(), [(3.0, [0.0], 0.3)], [0.5], ()),          # not sure enough
    (clip(), [(3.0, [0.0], 0.05)], [0.9], ()),         # the point was just about over
    (clip(), [(3.0, [0.0], 0.3)], [0.9], (3.06,)),     # that sound was already found to be a stray
    (clip(1), [(3.0, [0.0], 0.3)], [0.9], ()),         # a serve on its own
    (clip(), [], [], ())])                             # the ball was not followed
def test_left_alone(monkeypatch, c, found, says, skip):
    out, new = run(monkeypatch, c, found, says, skip)
    assert new == [] and out == [c]


def test_finds_the_moment_the_ball_turns_at_a_hand():
    from pipeline.tests.test_flight import court_map
    inv = np.linalg.inv(court_map())
    path = {}
    for k in range(150):  # away from the near hitter to 38 ft up the court in 1 s, then back
        v = inv @ np.array([10.0, 2 + 36 * (k / 60 if k < 60 else 2 - k / 60), 1.0])
        path[k] = (v[0] / v[2], v[1] / v[2], True)
    x, y = path[60][:2]
    W, tall = np.full((30, 4, 2, 2), np.nan), np.full((30, 4), np.nan)
    W[:, 2], tall[:, 2] = [x, y], 100.0  # the far left player's hands, where the ball turns
    got = touch.moments(path, 0.0, court_map(), W, tall, np.array(ROWS), -20.0, 0.06, True, 2.4)
    assert min(abs(t - 1.0) for t, _ in got) < 0.1 and all(len(row) == 27 for _, row in got)


def test_the_saved_check_reads_27_inputs():
    from pipeline.hits import chances
    m = touch.load_model()
    p = chances(m, np.zeros((2, 27)))
    assert p.shape[0] == 2 and 0 <= p[0, 0] <= 1


def twice(monkeypatch, sides, ts, says):
    """says: {(sounds before it, time): chance}, 0 when not given."""
    now = {}
    def after(before, following, *a):
        t = following["pops"][0]["t"] - 1.0
        now["p"] = says.get((len(before["pops"]), round(t, 2)), 0.0)
        return [(t - 0.06, [0.0], 0.0)]
    monkeypatch.setattr(touch, "after", after)
    monkeypatch.setattr(touch, "chances", lambda model, X: np.array([[now["p"], 0, 0]] * len(X)))
    c = {"pops": [{"t": t, "side": s} for t, s in zip(ts, sides)]}
    out, gone = touch.one_hit([c], c["pops"], ROWS, None, np.eye(3), [], {})
    return [q["t"] for q in out[0]["pops"]], gone


@pytest.mark.parametrize("sides, ts, says, gone", [
    ("ABAAB", [0, 1, 2, 2.5, 3.5], {(2, 2): 0.9}, [2.5]),              # a hit, then a bounce
    ("ABAAB", [0, 1, 2, 2.5, 3.5], {(2, 2.5): 0.9}, [2]),              # a bounce, then the hit
    ("ABAAB", [0, 1, 2, 2.5, 3.5], {(2, 2): 0.9, (3, 2.5): 0.4}, []),  # the second may be the other team's hit
    ("ABAAB", [0, 1, 2, 3.2, 4.5], {(2, 2): 0.9}, []),                 # time enough for a hit in between
    ("ABAAAB", [0, 1, 1.7, 2.8, 3.0, 4.2], {}, [3.0, 1.7]),            # nobody at the ball: the best placed one stays
    ("AABA", [0, 0.5, 1.5, 2.5], {(1, 0.5): 0.1}, [0.5]),              # the serve always stays
    ("ABAA", [0, 1, 2, 2.5], {}, []),                                  # the last hit is the rally's end
    ("ABAB", [0, 1, 1.5, 2.5], {}, [])])
def test_one_hit_is_not_counted_twice(monkeypatch, sides, ts, says, gone):
    left, out = twice(monkeypatch, sides, ts, says)
    assert sorted(out) == sorted(gone) and left == [t for t in ts if t not in gone]


CAM = {"R": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), "tv": np.array([-10.0, 6, 20]), "f": 1000.0, "cx": 960.0, "cy": 540.0}
NET_PX = (960.0, 540.0 + 1000 * (6 - 1.5) / 42)  # the middle of the net, 1.5 ft up, in CAM's picture


@pytest.mark.parametrize("y, z, cost, says, off, gone", [
    (16.0, 5.0, 3.0, 0.9, 300, True),    # the near player is 16 ft behind the ball: it isn't there yet
    (16.0, 5.0, 4.5, 0.9, 300, False),   # the same on a path that fits poorly, with a hand there
    (16.0, 5.0, 4.5, 0.0, 300, True),    # and with no hand there
    (-6.0, 5.0, 3.0, 0.0, 300, True),    # already 6 ft past them, no hand
    (-6.0, 5.0, 3.0, 0.9, 300, False),   # a hand got to it
    (5.0, 3.0, 3.0, 0.0, 300, False),    # right at them
    (21.0, 1.5, 3.0, 0.9, 0, True),      # on the net, where it stays
    (21.0, 1.5, 3.0, 0.9, None, True),   # on the net, not seen again
    (21.0, 1.5, 3.0, 0.9, 300, False),   # on the net's line, but it flies off: a hit
    (21.0, 5.0, 3.0, 0.9, 0, False)])    # above the net
def test_a_last_sound_with_the_ball_nowhere_near_the_team(monkeypatch, y, z, cost, says, off, gone):
    def path(frames, H, sounds, a, b, reach):  # until the sound at 3.06, then `off` pixels from the net (None: not seen)
        return {k: (NET_PX[0], NET_PX[1] + (off or 0), a + k / 60 < 3.0 or off is not None) for k in range(int((b - a) * 60))}, a
    monkeypatch.setattr(touch, "ball_path", path)
    monkeypatch.setattr(touch, "wrists", lambda pops: {})
    # the path through the sound fits badly: only where the ball was at the sound can tell
    monkeypatch.setattr(touch, "fit", lambda i, xy, n, cam: {"cost": cost if n < 64 else 9.0, "path": np.array([[10.0, y, z]] * 200)})
    monkeypatch.setattr(touch, "after", lambda *a: [(3.0, [0.0], 0.5)])
    monkeypatch.setattr(touch, "chances", lambda model, X: np.array([[says] * 3 for _ in X]))
    near = 12.0 if y == 21.0 else 0.0
    pose = [{"A:left": [10.0, near] + [400.0] * 10, "B:left": [10.0, 40.0] + [200.0] * 10}] * 60
    _, t = touch.flown_by([clip(3)], clip(3)["pops"], ROWS, lambda a, b: [0] * 60, np.eye(3), CAM, pose, {}, None, 0.5)
    assert t == ([3.06] if gone else [])


@pytest.mark.parametrize("cost, seen, says, gone", [
    (0.9, 24, 0.1, True),    # the ball flew on, and no hand was there
    (0.9, 24, 0.6, False),   # a hand was there: a soft touch
    (0.3, 24, 0.6, True),    # the very same path: nobody hit it
    (3.0, 24, 0.0, False),   # the ball changed its path
    (0.3, 10, 0.0, False)])  # the ball was hardly seen after the sound
def test_a_last_sound_the_ball_flew_straight_past(monkeypatch, cost, seen, says, gone):
    def path(frames, H, sounds, a, b, reach):  # from before the hit at 2.06 until `seen` frames after the sound at 3.06
        return {k: (900.0 + k, 400.0, k / 60 < 3.04 - a + seen / 60) for k in range(int((b - a) * 60))}, a
    monkeypatch.setattr(touch, "ball_path", path)
    monkeypatch.setattr(touch, "wrists", lambda pops: {})
    monkeypatch.setattr(touch, "fit", lambda *a, **k: {"cost": cost, "path": np.array([[10.0, 5.0, 3.0]] * 200)})
    monkeypatch.setattr(touch, "after", lambda *a: [(3.0, [0.0], 0.5)])
    monkeypatch.setattr(touch, "chances", lambda model, X: np.array([[says] * 3 for _ in X]))
    c = clip(3)
    args = (c["pops"], ROWS, lambda a, b: [0] * 60, np.eye(3), {}, [], {}, None, 0.5)
    out, t = touch.flown_by([c], *args)
    assert t == ([3.06] if gone else []) and len(out[0]["pops"]) == (2 if gone else 3)
    assert bool(out[0].get("played")) == gone and (not gone or out[0]["tEnd"] == 2.56)
    assert touch.flown_by([c], *args, only=[9.0])[1] == []      # not one of the hits to look at
    assert touch.flown_by([clip(2)], *args)[1] == []            # a serve and its return
