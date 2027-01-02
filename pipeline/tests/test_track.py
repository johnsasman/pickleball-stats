"""Following one ball (pipeline/track.py), picking the real hits (pipeline/hits.py), and process()'s settings."""
import ast
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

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

    def test_hard_hit_that_slows_fast_is_not_skipped(self):
        # IMG_4790 at 0:35: flying away from the camera the ball loses a tenth of its picture speed every frame; the
        # tracker used to skip these spots and run ahead of the ball
        up = [[1390 - 21 * f + 0.6 * f * f, 1046 - 70 * (1 - 0.92 ** f) / 0.08] for f in range(1, 21)]
        down = [[1240 + 12 * f, 860 + 14 * f] for f in range(-14, 1)]
        spots = [[x - 18, y - 10] for x, y in down] + up
        frames = [{"t": 5 + k / 60, "c": [[*q, 6, 0.8], [1700.0, 289.0, 6, 0.6]]} for k, q in enumerate(spots)]
        path, _ = ball_path(frames, H, [5 + 14.5 / 60 + SOUND_LAG], 0, 99)
        self.assertTrue(all(path[k][2] for k in range(16, 34)))

    def test_no_frames(self):
        self.assertEqual(ball_path([], H, [], 0, 1)[0], {})


class Hits(unittest.TestCase):
    def test_midflight_sound_goes(self):
        P = [[.1, .8, .1], [.1, .1, .8], [.7, .2, .1], [.1, .8, .1]]
        self.assertEqual(likeliest([0, 1.3, 1.8, 2.4], np.array(P)), {0: "A", 1: "B", 3: "A"})

    def test_return_between_two_clear_hits_of_the_servers_stays(self):
        # IMG_4792 8:10: serve and third shot clearly from the far side, the return between them unsure
        P = [[.02, 0, .98], [.5, .44, .06], [.04, .02, .94], [.09, .86, .05]]
        self.assertEqual(likeliest([0, 1.11, 2.48, 3.25], np.array(P)), {0: "B", 1: "A", 2: "B", 3: "A"})

    def test_ball_sides_trusted_more(self):
        snap = {"servingTeam": "A", "receivingTeam": "B"}
        self.assertEqual(shot_teams({"hitSide": ["A", "B", "A", "B"], "hitSideFrom": "ball"}, snap, 4, InferParams()), ["A", "B", "A", "B"])

    def test_sure_last_shots_stay(self):
        """The hit check drops the rally's last two sounds; the in-point check is sure of the first one only."""
        from pipeline import hits
        pops = [{"t": t, "db": -25.0, "rise": 30.0} for t in (10.0, 11.3, 12.5, 13.8, 15.0)]
        clip = {"pops": list(pops), "tStart": 8.5, "tEnd": 16.5}
        P = np.array([[.1, .8, .1], [.1, .1, .8], [.1, .8, .1], [.7, .2, .1], [.8, .1, .1]])
        with mock.patch.object(hits, "ball_path", return_value=({f: (0.0, 0.0, True) for f in range(60)}, 9.4)), \
                mock.patch.object(hits, "rows", return_value=[]), mock.patch.object(hits, "chances", return_value=P):
            plain, _, _ = hits.clean([clip], pops, [], H, {})
            sure, _, _ = hits.clean([clip], pops, [], H, {}, in_point={13.8: 0.99, 15.0: 0.9})
        self.assertEqual([q["t"] for q in plain[0]["pops"]], [10.0, 11.3, 12.5])
        self.assertEqual([(q["t"], q["side"]) for q in sure[0]["pops"]], [(10.0, "A"), (11.3, "B"), (12.5, "A"), (13.8, "B")])


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class Process(unittest.TestCase):
    def test_video_checks_reach_the_scoring(self):
        """process() with the ball detector and pose checks on (their video reading faked), through to the match file."""
        from scipy.io import wavfile
        from pipeline import run
        from pipeline.tests.test_pipeline import TEAMS, click_track
        serves = [2.0, 14.0, 26.0]
        times = [s + d for s in serves for d in (0, 1.4, 2.6, 3.7)]

        def annotate(pops, va, ball, every=0, log=print):
            for q in pops:
                first = any(abs(q["t"] - s) < 0.2 for s in serves)
                k = min(range(len(times)), key=lambda k: abs(times[k] - q["t"])) % 4
                q.update(cross=1, fromNear=k % 2 == 0, lag=0.1, hitNear=k % 2 == 0, formation=int(first), receiving="B" if first else None)
            return [{"t": f / 60, "c": [[900 + 2 * (f % 90), 700 - 3 * (f % 90), 6, 0.8]]} for f in range(int(32 * 60))]

        def poses(video, va, pops, log=print, offsets=None):
            for q in pops:
                q["pose"] = [{}] * 5

        class Analyzer:
            H = _homography()
            def analyze_rally(self, clip):
                return {"servingTeam": "A", "servingTeamConf": 0.9, "serverSide": None, "seen": 4, "look": {}, "shots": [{"t": q["t"], "speeds": {}, "wings": {}, "looks": {}, "seen": 4, "feet": {}} for q in clip["pops"]]}

        class FakeBall:
            times, net_frames, seconds, reused = None, 0, 0.0, 0
            def __init__(self, *a, **k): pass
            def window(self, a, b): return []

        same = lambda clips, *a, **k: (clips, 0, 0)
        with tempfile.TemporaryDirectory() as root:
            for d in ("Inbox", "App", "Data/matches"):
                os.makedirs(os.path.join(root, d))
            x, sr = click_track(times, dur=32)
            wavfile.write(os.path.join(root, "a.wav"), sr, (x * 32767).astype(np.int16))
            video = os.path.join(root, "Inbox", "v.MOV")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=green:s=320x240:d=32", "-i", os.path.join(root, "a.wav"),
                            "-shortest", "-c:v", "libx264", "-c:a", "aac", video], check=True)
            setup = {"id": "M1", "date": "2026-12-28", "teams": TEAMS, "format": {"pointsToWin": 11, "winBy": 2, "gamesToWin": 1},
                     "firstGameStart": {"servingTeam": "A", "right": {"A": "P1", "B": "P3"}}, "shirts": {}, "video": {"fileName": "v.MOV"}}
            args = SimpleNamespace(no_vision=False, dry_run=False, no_speech=True)
            with mock.patch("pipeline.sight.ball_ready", lambda *a: ("weights", "")), mock.patch("ballnet.reader.BallReader", FakeBall), \
                    mock.patch("pipeline.sight.annotate", annotate), \
                    mock.patch("pipeline.audio.loudness_split", lambda p: -200.0), mock.patch("pipeline.serve.pose_at_sounds", poses), \
                    mock.patch("pipeline.run.visual_timeline", lambda *a: None), mock.patch("pipeline.run.find_landings", lambda *a: None), \
                    mock.patch("pipeline.serve.restructure", lambda c, *a: c), mock.patch("pipeline.serve.prune", same):
                match = run.process(setup, video, root, args, analyzer_factory=Analyzer)
            with open(os.path.join(root, "Data", "logs", "M1.txt")) as f:
                log = f.read()
        self.assertIn("Followed the ball through each rally", log)
        self.assertNotIn("failed", log)
        self.assertGreaterEqual(sum(len(g["rallies"]) for g in match["games"]), 2)


class Settings(unittest.TestCase):
    def test_scoring_settings_never_overwritten(self):
        """Dec 24-28 2026: process() reused 'ip' for the in-point chances and every match failed at scoring."""
        with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "run.py")) as f:
            fn = next(n for n in ast.parse(f.read()).body if getattr(n, "name", "") == "process")
        sets = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "ip" and isinstance(n.ctx, ast.Store)]
        self.assertEqual(len(sets), 1)


if __name__ == "__main__":
    unittest.main()


class Serves(unittest.TestCase):
    def setUp(self):
        from pipeline.rallies import RallyParams
        self.rp = RallyParams()

    def clip(self, ts):
        return {"tStart": 0, "tEnd": 0, "pops": [{"t": t} for t in ts]}

    def test_start_moves_from_a_tap_to_the_serve(self):
        from pipeline.serves import choose
        out, moved, split = choose([self.clip([10.0, 11.0, 12.2, 13.4])], {10.0: 0.1, 11.0: 0.8}, self.rp)
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[11.0, 12.2, 13.4]])
        self.assertEqual((moved, split), (1, 0))

    def test_close_call_keeps_the_start(self):
        from pipeline.serves import choose
        out, moved, _ = choose([self.clip([10.0, 11.0, 12.2])], {10.0: 0.55, 11.0: 0.6}, self.rp)
        self.assertEqual(moved, 0)
        self.assertEqual(len(out[0]["pops"]), 3)

    def test_next_point_split_off(self):
        from pipeline.serves import choose
        out, _, split = choose([self.clip([10.0, 11.2, 12.3, 16.0, 17.3])], {10.0: 0.9, 16.0: 0.85, 11.2: 0.4}, self.rp)
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[10.0, 11.2, 12.3], [16.0, 17.3]])
        self.assertEqual(split, 1)

    def test_formation(self):
        from pipeline.serves import formation
        far = {"B:left": [5, 44.5], "B:right": [15, 43.8], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        self.assertEqual(formation(far), "far")
        self.assertEqual(formation({k: v for k, v in far.items() if k != "A:right"}), "far")  # near receiver out of the picture
        self.assertIsNone(formation({**far, "A:left": [6, 7.0]}))  # receiver mid-court: not ready to return

    def ball(self, pts):
        """{frame: (x, y, seen)} from court (x, y) points, one per frame"""
        from pipeline.court import to_image
        return {k: (*to_image(H, x, y), True) for k, (x, y) in enumerate(pts)}

    def test_ball_in_the_net(self):
        from pipeline.serves import in_net
        fly = [(10, 46 - 24 * k / 45) for k in range(45)] + [(10, 22.5)] * 40   # from the far baseline into the net, then still
        self.assertTrue(in_net(self.ball(fly), 1.0, 1.0, H))
        over = [(10, 46 - 40 * k / 85) for k in range(85)]                        # a serve that carries on over the net
        self.assertFalse(in_net(self.ball(over), 1.0, 1.0, H))
        tap = [(10, 23.0)] * 85                                                     # a ball already at the net (not a serve)
        self.assertFalse(in_net(self.ball(tap), 1.0, 1.0, H))

    def test_net_fault_becomes_a_rally(self):
        from pipeline import serves
        fr = {"B:left": [5, 44.5], "B:right": [15, 43.8], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        pops = [{"t": 5.06, "pose": [fr] * 4}, {"t": 5.2, "pose": [fr] * 4}, {"t": 20.0, "pose": [fr] * 4}]
        fly = [(10, 46 - 24 * k / 45) for k in range(45)] + [(10, 22.5)] * 60
        real = serves.ball_path
        serves.ball_path = lambda frames, H_, ts, a, b, w=None: (self.ball(fly), a + 0.3)
        try:
            out, n = serves.net_faults([self.clip([20.0, 21.3])], pops, [], H, self.rp)
        finally:
            serves.ball_path = real
        self.assertEqual(n, 1)  # 5.2 s is the same serve, not a second rally
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[5.06], [20.0, 21.3]])

    def test_ready_to_serve(self):
        from pipeline.serves import ready_to_serve
        far = {"B:left": [5, 44.5], "B:right": [15, 43.8], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        self.assertTrue(ready_to_serve(far, "far"))
        self.assertFalse(ready_to_serve(far, "near"))                                  # wrong team hitting
        self.assertFalse(ready_to_serve({**far, "B:left": [5, 29.0]}, "far"))         # server's partner up at the kitchen
        self.assertFalse(ready_to_serve({**far, "A:right": [15, 13.0]}, "far"))      # both receivers up

    def test_lone_serve_needs_a_quiet_court(self):
        from pipeline import serves
        far = {"B:left": [5, 44.5], "B:right": [15, 43.8], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        pops = [{"t": 30.06, "pose": [far] * 4}, {"t": 50.06, "pose": [far] * 4}]
        real = (serves.ball_path, serves.serve_flight, serves.came_over)
        serves.ball_path = lambda frames, H_, ts, a, b, w=None: ({}, a)
        serves.serve_flight = lambda path, t0, e, cam: {"half": "far", "ok": True}
        serves.came_over = lambda path, t0, e, H_: False
        try:
            out, n = serves.lone_serves([self.clip([51.5, 52.8])], pops, [], H, {"f": 1}, self.rp)
        finally:
            serves.ball_path, serves.serve_flight, serves.came_over = real
        self.assertEqual(n, 1)  # 50.06 is 1.4 s before a rally starts: a bounce before that serve, not a serve
        self.assertEqual([c["pops"][0]["t"] for c in out], [30.06, 51.5])

    def test_unseen_player_comes_from_the_nearest_sound(self):
        from pipeline import serves
        three = {"B:left": [5, 44.5], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        four = dict(three, **{"B:right": [15, 43.8]})
        pops = [{"t": 10.0, "pose": [four] * 4}, {"t": 11.5, "pose": [three] * 4}, {"t": 20.0, "pose": [dict(four, **{"B:right": [1, 1]})] * 4}]
        self.assertEqual(serves.filled_slots(pops, 1)["B:right"], [15, 43.8])
        self.assertEqual(serves.filled_slots(pops, 1)["B:left"], [5, 44.5])

    def test_tracker_jump_is_not_a_ball_coming_over(self):
        from pipeline import serves
        far, near = to_image(H, 10, 40), to_image(H, 10, 4)
        jump = {k: (*near, True) for k in range(0, 12)}
        jump.update({k: (*far, True) for k in range(90, 102)})  # 1.3 s gap: another ball, not a flight
        self.assertFalse(serves.came_over(jump, 0.0, 2.6, H))
        fly = {k: (*to_image(H, 10, 4 + 3 * (k - 30)), True) for k in range(30, 43)}
        fly.update({k: (*far, True) for k in range(43, 60)})
        self.assertTrue(serves.came_over(fly, 0.0, 2.6, H))

    def test_serve_inside_a_rally_moves_its_start(self):
        from pipeline import serves
        far = {"B:left": [5, 44.5], "B:right": [15, 43.8], "A:left": [6, 14.0], "A:right": [15, 0.5]}
        pops = [{"t": t, "pose": [far] * 4} for t in (40.0, 40.7, 42.0, 43.2, 60.0, 61.3)]
        real = (serves.ball_path, serves.serve_flight, serves.came_over)
        serves.ball_path = lambda frames, H_, ts, a, b, w=None: ({}, a)
        ok_at = {40.7, 60.0, 61.3}  # 40.7: the serve after a stray sound; 61.3 flies like one, but 60.0 was the serve
        serves.serve_flight = lambda path, t0, e, cam: {"half": "far", "ok": round(e + serves.SOUND_LAG, 2) in ok_at}
        serves.came_over = lambda path, t0, e, H_: False
        try:
            out, moved, split = serves.serves_inside([self.clip([40.0, 42.0, 43.2]), self.clip([60.0, 61.3])], pops, [], H, {"f": 1}, self.rp)
        finally:
            serves.ball_path, serves.serve_flight, serves.came_over = real
        self.assertEqual((moved, split), (1, 0))
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[40.7, 42.0, 43.2], [60.0, 61.3]])

    def test_tidy_removes_duplicate_rallies(self):
        from pipeline import serves
        clips = [self.clip([15.56, 17.46, 18.93]), self.clip([15.87, 17.46, 18.93]), self.clip([122.57]), self.clip([122.81]),
                 self.clip([759.14]), self.clip([760.66, 762.12]), self.clip([800.0]), self.clip([808.0, 809.2]),
                 self.clip([830.0]), self.clip([833.0, 834.2]), self.clip([835.5])]
        out, n = serves.tidy(clips, self.rp)
        self.assertEqual(n, 5)  # 830.0 is 3 s before a serve; 835.5 is a straggler of the rally before it
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out],
                         [[15.87, 17.46, 18.93], [122.57], [759.14, 760.66, 762.12], [800.0], [808.0, 809.2], [833.0, 834.2, 835.5]])

    def test_lone_hit_with_everyone_back_is_not_a_serve(self):
        from pipeline import serves
        back = {"A:left": [3, -2], "A:right": [15, 0], "B:left": [5, 46], "B:right": [15, 47]}
        serve = {"A:left": [3, -2], "A:right": [15, 0], "B:left": [5, 30], "B:right": [15, 45]}
        pops = [{"t": 10.0, "pose": [back] * 4}, {"t": 40.0, "pose": [serve] * 4}]
        out, n = serves.drop_all_back([self.clip([10.0]), self.clip([40.0])], pops)
        self.assertEqual((n, [c["pops"][0]["t"] for c in out]), (1, [40.0]))

    def test_missed_rally_goes_to_the_likeliest_serve(self):
        from pipeline import serves
        match = {"games": [{"rallies": [
            {"tStart": 10.0, "shots": [{"t": 11.5}, {"t": 13.0}]},
            {"tStart": 28.5, "shots": [{"t": 28.5}], "note": "made up"},
            {"tStart": 28.5, "shots": [{"t": 30.0}]}]}]}
        pops = [{"t": t} for t in (11.5, 13.0, 14.0, 19.0, 21.0, 30.0)]
        self.assertEqual(serves.place_missed(match, pops, {19.0: 0.6, 21.0: 0.3, 14.0: 0.9}), 1)  # 14.0 is too soon after 13.0
        self.assertEqual(match["games"][0]["rallies"][1]["shots"][0]["t"], 19.0)

    def test_missed_rally_without_a_clear_serve_goes_to_the_best_guess(self):
        from pipeline import serves
        made = lambda: {"tStart": 158.21, "shots": [{"t": 158.21}], "note": "made up"}
        match = {"games": [{"rallies": [  # IMG_4804 2:28, a wide serve
            {"tStart": 130.31, "shots": [{"t": 131.81}, {"t": 136.4}]}, made(), made(),
            {"tStart": 158.21, "shots": [{"t": 159.71}]}]}]}
        pops = [{"t": t} for t in (131.81, 136.4, 143.3, 148.06, 149.51, 158.83, 159.71)]
        self.assertEqual(serves.place_missed(match, pops, {143.3: 0.011, 148.06: 0.06, 149.51: 0.05, 158.83: 0.07, 159.71: 0.8}), 1)
        first, second = match["games"][0]["rallies"][1:3]
        self.assertEqual((first["shots"][0]["t"], first["tStart"], first.get("placed")), (148.06, 146.56, None))
        self.assertEqual(second["shots"][0]["t"], 158.21)  # nothing left after the first: stays where it was

    def test_second_sound_right_after_the_serve_is_not_the_return(self):
        from pipeline import serves
        from pipeline.rallies import RallyParams
        rp = RallyParams()
        clips = [self.clip([682.04, 682.29]), self.clip([10.0, 10.2, 10.45, 11.4]), self.clip([20.0, 20.84, 21.9])]
        out, n = serves.echo_returns(clips, rp)
        self.assertEqual((n, [[q["t"] for q in c["pops"]] for c in out]), (3, [[682.04], [10.0, 11.4], [20.0, 20.84, 21.9]]))
        self.assertEqual(out[0]["tEnd"], round(682.04 + rp.tail_sec, 2))

    def test_a_point_nobody_played_becomes_a_change_of_sides(self):
        from pipeline import serves
        def match(**more):
            rally = lambda t, who, n=1, **kw: {"tStart": t, "shots": [{"t": t, "hitter": who}], "lastGoodShot": n, "review": {"flagged": False}, **kw}
            return {"teams": {"A": ["a", "b"], "B": ["c", "d"]}, **more, "games": [{"rallies": [
                rally(10.0, "c", 0), rally(30.0, "d", note="made up"), rally(30.0, "d")]}]}
        m = match()
        self.assertEqual(serves.wrong_sides(m), [29.94])
        self.assertEqual([r.get("wrongSides") for r in m["games"][0]["rallies"]], [None, "B"])
        for m in (match(answerKey={"scores": [[9, 9]]}), match()):  # a final score from the setup, or a serve was found for it
            if "answerKey" not in m:
                m["games"][0]["rallies"][1]["placed"] = True
            self.assertEqual(serves.wrong_sides(m), [])
            self.assertEqual(len(m["games"][0]["rallies"]), 3)

    def test_model_reads_features(self):
        from pipeline import serves
        model = serves.load_model()
        self.assertIsNotNone(model)
        pops = [{"t": 1.0 + k, "db": -30.0, "pose": []} for k in range(3)]
        p = serves.chances(model, serves.features(pops, [], H))
        self.assertEqual(len(p), 3)
        self.assertTrue(all(0 <= v <= 1 for v in p.values()))
