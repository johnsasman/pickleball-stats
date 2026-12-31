"""Run from the repo root:  python -m unittest discover -s pipeline/tests -t .

Some tests call node (the JS engine) and ffmpeg; they are skipped when those are missing.
"""
import copy
import json
import os
import random
import shutil
import subprocess
import tempfile
import math
import unittest
from types import SimpleNamespace

import numpy as np

from pipeline.audio import PopParams, detect_pops
from pipeline.colors import SHIRT_LAB, assign_players
from pipeline.infer import InferParams, infer_match, shot_types
from pipeline.rallies import segment
from pipeline.scoring import apply, rally_winner, snapshot, start_state
from pipeline.vision import L_SH, L_WR, R_SH, R_WR, court_side, serving_team_from_depth, wing_of

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAS_NODE = shutil.which("node") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None
TEAMS = {"A": ["P1", "P2"], "B": ["P3", "P4"]}


def node(*args):
    out = subprocess.run(["node", os.path.join(ROOT, "pipeline", "tests", "js_bridge.mjs"), *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def click_track(times, sr=22050, dur=None, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    dur = dur or (max(times) + 2)
    x = rng.normal(0, noise, int(sr * dur)).astype(np.float32)
    k = np.arange(int(0.006 * sr))
    click = (np.sin(2 * np.pi * 3000 * k / sr) * np.exp(-k / (0.0015 * sr))).astype(np.float32) * 0.6
    for t in times:
        i = int(t * sr)
        x[i:i + len(click)] += click
    return x, sr


class AudioTests(unittest.TestCase):
    def test_finds_clicks_in_noise(self):
        times = [1.0, 2.1, 3.0, 4.4, 5.3, 9.5, 10.6]
        x, sr = click_track(times)
        got = [p["t"] for p in detect_pops(x, sr, PopParams())]
        self.assertEqual(len(got), len(times))
        for a, b in zip(got, times):
            self.assertAlmostEqual(a, b, delta=0.02)

    def test_landing_evidence_favours_the_right_winner(self):
        import math
        from pipeline.infer import InferParams, landing_lp, swap_obs
        p = InferParams()
        snap = {"servingTeam": "A", "receivingTeam": "B"}
        obs = {"landing": {"A": {"result": "in"}, "B": {"result": "none"}}}
        # 3 sounds: the serving team (A) hit last and it landed in, so the servers most likely won
        self.assertGreater(landing_lp(obs, snap, 3, "servers", p), landing_lp(obs, snap, 3, "receivers", p))
        # 2 sounds: B hit last and nothing was seen landing (likely the net), so the servers most likely won again
        self.assertGreater(landing_lp(obs, snap, 2, "servers", p), landing_lp(obs, snap, 2, "receivers", p))
        self.assertAlmostEqual(landing_lp({}, snap, 3, "servers", p), math.log(0.5))
        self.assertEqual(swap_obs(obs)["landing"]["B"]["result"], "in")  # ends changed: the camera side is now B

    def test_rhythm_segmentation_skips_pre_serve_taps(self):
        from pipeline.rallies import segment_by_rhythm
        P = lambda *ts: [{"t": t, "db": -28.0} for t in ts]
        # taps 1 s apart before the serve at 10, a rally, quiet, a ball hit back at 30, next serve at 40
        pops = P(8.0, 9.0, 10.0, 11.4, 12.8, 14.0, 15.3, 30.0, 40.0, 41.3, 42.9)
        clips, dropped = segment_by_rhythm(pops)
        self.assertEqual([(c["pops"][0]["t"], c["pops"][-1]["t"]) for c in clips], [(10.0, 15.3), (40.0, 42.9)])
        self.assertEqual(sorted(len(d["pops"]) for d in dropped), [1, 2])

    def test_sight_segmentation_uses_net_crossings_and_formation(self):
        from pipeline.rallies import segment_by_sight
        def P(t, cross=0, near=None, form=0, recv=None):
            return {"t": t, "db": -28.0, "cross": cross, "fromNear": near, "formation": form, "receiving": recv}
        pops = [P(3.0), P(4.0), P(5.5, form=1, recv="B"),            # ball bounced and collected between points
                P(8.0, form=1, recv="B"),                            # serve from the near side: its ball not tracked
                P(9.6, 1, False, 1, "B"),                            # return crosses from the far (receiving) half
                P(11.0, 1, True), P(12.4, 1, False), P(13.6),        # rally; the last ball into the net
                P(15.0), P(16.5),                                    # balls fed back after the point
                P(25.0, 1, False, 1, "A"), P(26.5, 1, True), P(27.9)]  # next point served from the far side
        clips, dropped = segment_by_sight(pops)
        self.assertEqual([(c["pops"][0]["t"], c["pops"][-1]["t"]) for c in clips], [(8.0, 13.6), (25.0, 27.9)])
        self.assertTrue(any(d["pops"][0]["t"] == 15.0 for d in dropped))
        # after the last crossing (from the far half), a sound from the far half again is a pickup, not the reply
        pops[7] = P(13.6, near=False)
        clips, _ = segment_by_sight(pops)
        self.assertEqual(clips[0]["pops"][-1]["t"], 12.4)

    def test_sight_segmentation_skips_feeds_and_quick_taps_before_the_serve(self):
        from pipeline.rallies import segment_by_sight
        def P(t, cross=0, near=None, form=0, recv=None, lag=0.1):
            return {"t": t, "db": -28.0, "cross": cross, "fromNear": near, "formation": form, "receiving": recv, "lag": lag}
        # the near (receiving) team hits the ball over to the far server, who serves 1.1 s later
        pops = [P(10.0, 1, True, 1, "A"), P(11.1, 1, False, 1, "A"), P(12.5, 1, True), P(13.8, 1, False)]
        clips, _ = segment_by_sight(pops)
        self.assertEqual([c["pops"][0]["t"] for c in clips], [11.1])
        # a near server's tap 0.5 s before the serve, both balls seen at once
        pops = [P(20.0, 1, True, 1, "B"), P(20.5, 1, True, 1, "B"), P(21.8, 1, False), P(23.0, 1, True)]
        clips, _ = segment_by_sight(pops)
        self.assertEqual([c["pops"][0]["t"] for c in clips], [20.5])

    def test_sight_segmentation_finds_a_serve_into_the_net(self):
        from pipeline.rallies import segment_by_sight
        def P(t, cross=0, near=None, form=0, recv=None, db=-28.0):
            return {"t": t, "db": db, "cross": cross, "fromNear": near, "formation": form, "receiving": recv, "lag": 0.1}
        pops = [P(10.0, 1, True, 1, "B"), P(11.3, 1, False), P(12.6, 1, True),   # a rally
                P(20.0, 0, None, 1, None), P(21.5, db=-45.0),                    # serve into the net, then quiet
                P(30.0, 1, True, 1, "B"), P(31.3, 1, False)]                      # next point
        clips, _ = segment_by_sight(pops)
        self.assertEqual([c["pops"][0]["t"] for c in clips], [10.0, 20.0, 30.0])
        self.assertEqual(len(clips[1]["pops"]), 1)

    def test_shot_paths_follow_the_moving_ball_between_hits(self):
        from pipeline.sight import shot_paths
        frames = []
        for i in range(120):  # 2 s at 60 fps: a ball moving up the picture, plus a still false detection
            t = 10.0 + i / 60
            frames.append({"t": t, "c": [[400 + 3 * i, 900 - 5 * i, 6, 0.9], [1500, 100, 6, 0.8]]})
        clips = [{"pops": [{"t": 10.0}, {"t": 11.0}]}]
        paths = shot_paths(frames, clips, 1920, 1080)
        self.assertEqual([p[0] for p in paths], [10.0, 11.0])
        ms, x, y = zip(*paths[0][1])
        self.assertTrue(all(0 < m <= 1000 for m in ms) and 25 <= len(ms) <= 31, len(ms))
        self.assertLess(y[-1], y[0])                    # moving up the picture, not the still point
        self.assertAlmostEqual(x[0] / 10000 * 1920, 400 + 3 * 2, delta=4)

    def test_end_trim_drops_trailing_sounds_the_model_rejects(self):
        from pipeline.rallies import trim_ends, load_end_model, tree_model_proba
        # one-tree model: sounds with no ball crossing (feature 2) get a low score
        model = {"base": 0.0, "trees": [[[2, 0.5, 1, 2, 0.0], [-1, 0, 0, 0, -3.0], [-1, 0, 0, 0, 3.0]]]}
        self.assertLess(tree_model_proba(model, [[0, 0, 0] + [0] * 16])[0], 0.1)
        pops = [{"t": t, "db": -28.0, "cross": c} for t, c in [(1.0, 1), (2.2, 1), (3.4, 1), (4.6, 0), (5.9, 0)]]
        clips = [{"tStart": 0.0, "tEnd": 7.4, "pops": list(pops)}]
        self.assertEqual(trim_ends(clips, pops, model), 2)
        self.assertEqual([q["t"] for q in clips[0]["pops"]], [1.0, 2.2, 3.4])
        self.assertEqual(clips[0]["tEnd"], 4.9)
        self.assertIsNotNone(load_end_model())  # the shipped model loads

    def test_serve_check_moves_starts_and_splits_merged_points(self):
        from pipeline.serve import restructure, pose_features, load_serve_model, serve_probs
        P = lambda t: {"t": t, "db": -28.0, "cross": 1}
        pops = [P(t) for t in (10.0, 12.6, 13.9, 15.2, 16.5, 30.0, 31.3, 40.0)]
        clips = [{"tStart": 8.5, "tEnd": 18.0, "pops": pops[:5]}, {"tStart": 28.5, "tEnd": 32.8, "pops": pops[5:7]}]
        prob = {10.0: 0.1, 12.6: 0.95, 13.9: 0.0, 15.2: 0.0, 16.5: 0.0, 30.0: 0.6, 31.3: 0.95, 40.0: 0.97}
        out = restructure(clips, pops, prob)
        # balls hit over to the server (10.0, 30.0) are dropped, 40.0 (in no rally) becomes a serve fault
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[12.6, 13.9, 15.2, 16.5], [31.3], [40.0]])
        self.assertEqual(out[0]["tStart"], 11.1)
        # a likely serve later in a rally splits it
        out = restructure([{"tStart": 8.5, "tEnd": 18.0, "pops": pops[:5]}], pops[:5], {**prob, 10.0: 0.9, 12.6: 0.3, 15.2: 0.95})
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[10.0, 12.6, 13.9], [15.2, 16.5]])
        self.assertEqual(len(pose_features(None)), 22)
        frame = {"A:left": [5.0, -1.0, 300.0] + [100] * 18, "B:right": [15.0, 45.0, 120.0] + [50] * 18}
        f = pose_features([frame] * 5)
        self.assertEqual(f[2:4], [1.0, 1.0])  # one player back on each team
        model = load_serve_model()
        self.assertIsNotNone(model)
        self.assertEqual(len(serve_probs(pops, model)), len(pops))

    def test_lone_serve_rejoins_the_rally_right_after_it(self):
        from pipeline.serve import rejoin
        P = lambda t: {"t": t}
        clips = [{"tStart": 8.5, "tEnd": 11.5, "pops": [P(10.0)]}, {"tStart": 9.0, "tEnd": 15.0, "pops": [P(10.5), P(11.7), P(13.0)]},
                 {"tStart": 28.5, "tEnd": 31.5, "pops": [P(30.0)]}, {"tStart": 30.0, "tEnd": 35.0, "pops": [P(31.5), P(32.8)]}]
        out, n = rejoin(clips)
        self.assertEqual(n, 1)  # 30.0 -> 31.5 is 1.5 s: a serve fault, then the next serve
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[10.0, 10.5, 11.7, 13.0], [30.0], [31.5, 32.8]])
        self.assertEqual(out[0]["tStart"], 8.5)
        from pipeline.serve import drop_lone
        kept, n = drop_lone(out, {10.0: 0.9, 30.0: 0.1, 31.5: 0.9})
        self.assertEqual((n, [c["pops"][0]["t"] for c in kept]), (1, [10.0, 31.5]))

    def test_visual_timeline_readings_and_sound_inputs(self):
        from pipeline import timeline as TL
        from pipeline.serve import serve_probs, _vis, VIS_LEN
        H = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # court feet = pixels
        player = [10.0, 5.0, 100, 50, 60, 40, 120, 0, 12, 20, 14, 22]
        pose = [{"A:left": player} for _ in range(40)]
        ball = [[int(i * 50), [10 + i * 20, 20, 80]] for i in range(60)]  # a fast ball every 0.05 s
        F = TL.series(H, pose, ball)
        self.assertEqual(F.shape, (40, 16))
        self.assertIn(F[5, 0], (2, 3))  # two or three spots in each 0.1 s (bin edges)
        self.assertAlmostEqual(F[5, 1], 400)  # 20 px in 0.05 s
        pops = [{"t": 1.0, "db": -28.0, "pose": [None, None, None, {"A:left": [10, 5, 100] + [0] * 18}, {"A:left": [10, 5, 100] + [0] * 10 + [30, 0] + [0] * 6}]}]
        X = TL.frame_features(F, pops)
        self.assertEqual(X.shape, (40, 16 + 2 + 36))
        self.assertEqual(X[10, 16], 1)  # the sound at 1.0 s
        TL.sound_inputs(pops, [0.2] * 10 + [0.9] * 30, ball)
        self.assertEqual(len(pops[0]["vis"]), VIS_LEN)
        self.assertAlmostEqual(pops[0]["vis"][0], 0.3)  # the wrist moved 30 px for a 100 px player
        self.assertAlmostEqual(pops[0]["vis"][5], 0.9)  # the timeline chance at the sound
        self.assertEqual(_vis({"t": 1.0}, {"vis": True}), [-1.0] * VIS_LEN)
        self.assertEqual(_vis(pops[0], {}), [])
        self.assertEqual(len(serve_probs(pops, {"base": 0.0, "trees": []})), 1)

    def test_in_point_check_trims_ends_and_drops_between_point_sounds(self):
        from pipeline.serve import prune, load_in_point_model
        P = lambda t: {"t": t}
        clips = [{"tStart": 8.5, "tEnd": 15.5, "pops": [P(10.0), P(11.2), P(12.4), P(14.0)]},
                 {"tStart": 18.5, "tEnd": 21.0, "pops": [P(20.0), P(19.5 + 1.0)]}]
        serve = {10.0: 0.9, 20.0: 0.1}
        point = {10.0: 0.9, 11.2: 0.9, 12.4: 0.8, 14.0: 0.2, 20.0: 0.2, 20.5: 0.1}
        out, n_s, n_r = prune(clips, serve, point)
        self.assertEqual([[q["t"] for q in c["pops"]] for c in out], [[10.0, 11.2, 12.4]])
        self.assertEqual((n_s, n_r, out[0]["tEnd"]), (2, 1, 13.9))
        self.assertIsNotNone(load_in_point_model())

    def test_in_point_check_gives_quiet_later_shots_back_to_the_rally(self):
        from pipeline.serve import extend
        P = lambda t: {"t": t}
        pops = [P(t) for t in (10.0, 11.2, 13.0, 14.5, 15.0, 19.0, 30.0, 31.2)]
        clips = [{"tStart": 8.5, "tEnd": 12.7, "pops": pops[:2]}, {"tStart": 28.5, "tEnd": 32.7, "pops": pops[6:]}]
        point = {13.0: 0.9, 14.5: 0.2, 15.0: 0.9, 19.0: 0.9}
        serve = {13.0: 0.1, 14.5: 0.1, 15.0: 0.1, 19.0: 0.1}
        out, n = extend(clips, pops, serve, point)
        # 13.0 and 15.0 join (14.5 is a sound between, skipped); 19.0 is too long after
        self.assertEqual([q["t"] for q in out[0]["pops"]], [10.0, 11.2, 13.0, 15.0])
        self.assertEqual((n, out[0]["tEnd"], len(out[1]["pops"])), (2, 16.5, 2))

    def test_second_look_reads_neighbours_and_falls_back_without_models(self):
        import pipeline.serve as SV
        pops = [{"t": t} for t in (10.0, 11.0, 16.0)]
        s, i = {10.0: 0.9, 11.0: 0.1, 16.0: 0.2}, {10.0: 0.8, 11.0: 0.7, 16.0: 0.3}
        rows = SV.context_features(pops, s, i)
        self.assertEqual(rows[0][:9], [-1.0, -1.0, 99.0] * 3)  # nothing before the first sound
        self.assertEqual(rows[0][9:12], [0.1, 0.7, 1.0])  # next sound: its chances and 1 s away
        self.assertEqual(rows[1][-4:], [0.9, -1.0, 0.1, 0.7])  # best serve 4 s before / after, own chances
        self.assertEqual(len(rows[2]), 22)
        load = SV._load
        try:
            SV._load = lambda name: None
            self.assertEqual(SV.second_look(pops, s, i), (s, i, False))
            # one tree on feature 0 of the full input (a sound feature), to check the wiring end to end
            SV._load = lambda name: {"base": 0.0, "trees": [[[0, 1e9, 1, 2, 0.0], [-1, 0, 0, 0, 2.0], [-1, 0, 0, 0, -2.0]]]}
            s2, i2, ok = SV.second_look(pops, s, i)
            self.assertTrue(ok)
            self.assertEqual(sorted(s2), [10.0, 11.0, 16.0])
            self.assertAlmostEqual(s2[10.0], 1 / (1 + math.exp(-2.0)))
        finally:
            SV._load = load

    def test_shot_teams_follow_who_swung_across_a_stray_sound(self):
        from pipeline.infer import InferParams, shot_teams
        snap = {"servingTeam": "A", "receivingTeam": "B"}
        p = InferParams()
        self.assertEqual(shot_teams(None, snap, 4, p), ["A", "B", "A", "B"])  # no readings: back and forth
        # a stray sound after the return (both B), then play goes on: the swings say so
        side = ["A", "B", "B", "A", "B", "A"]
        self.assertEqual(shot_teams({"hitSide": side}, snap, 6, p), side)
        self.assertEqual(shot_teams({"hitSide": side}, snap, 6, InferParams(use_hit_side=False)), ["A", "B", "A", "B", "A", "B"])
        # one odd reading alone doesn't break the back and forth
        self.assertEqual(shot_teams({"hitSide": ["A", "B", "B", "B", "A"]}, snap, 5, p), ["A", "B", "A", "B", "A"])

    def test_loudness_split_keeps_hits_drops_bounces(self):
        from pipeline.audio import loudness_split
        rng = np.random.default_rng(3)
        pops = [{"db": float(x)} for x in rng.normal(-47, 4, 500)] + [{"db": float(x)} for x in rng.normal(-29, 4, 180)]
        t = loudness_split(pops)
        self.assertTrue(-42 <= t <= -34, t)
        self.assertIsNone(loudness_split([{"db": float(x)} for x in rng.normal(-40, 4, 300)]))

    def test_ignores_low_rumble(self):
        sr = 22050
        t = np.arange(sr * 3) / sr
        x = (0.3 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)  # traffic-like hum, outside the band
        self.assertEqual(detect_pops(x, sr), [])

    def test_segments_rallies_by_gaps(self):
        pops = [{"t": t} for t in [1, 2, 3, 10, 11, 25]]
        clips = segment(pops)
        self.assertEqual([len(c["pops"]) for c in clips], [3, 2, 1])
        self.assertEqual(clips[0]["tStart"], 0.0)


class GeometryTests(unittest.TestCase):
    def kp(self, lsh, rsh, lwr, rwr):
        k = np.zeros((17, 3))
        for i, p in ((L_SH, lsh), (R_SH, rsh), (L_WR, lwr), (R_WR, rwr)):
            k[i] = [p[0], p[1], 0.9]
        return k

    def test_wing(self):
        # Person seen from behind: their right shoulder is on image right.
        k = self.kp((100, 50), (140, 50), (90, 80), (170, 70))
        self.assertEqual(wing_of(k, R_WR), "forehand")
        k = self.kp((100, 50), (140, 50), (90, 80), (80, 60))  # right wrist crossed to the left side
        self.assertEqual(wing_of(k, R_WR), "backhand")
        # Facing the camera: right shoulder on image left; same rule holds.
        k = self.kp((140, 50), (100, 50), (150, 80), (70, 70))
        self.assertEqual(wing_of(k, R_WR), "forehand")

    def test_court_side_flips_for_far_team(self):
        self.assertEqual(court_side("A", 800, 400), "right")
        self.assertEqual(court_side("B", 800, 400), "left")
        self.assertIsNone(court_side("A", 800, None))

    def test_players_by_court_position(self):
        from pipeline.vision import serving_team_from_court, split_teams_court
        P = lambda x, y, cut=False, h=200: {"court": {"x": x, "y": y, "cut": cut}, "height": h}
        # near team: one up at the kitchen, one cut off at the bottom (receiving); far team both back (serving);
        # a spectator beside the court and a player on the next court drop out
        people = [P(5, 14), P(15, -1, cut=True), P(14, 43, h=90), P(6, 44, h=90), P(-9, 10), P(40, 30)]
        slots = split_teams_court(people)
        self.assertEqual({k: (v["court"]["x"], v["court"]["y"]) for k, v in slots.items()},
                         {"A:left": (5, 14), "A:right": (15, -1), "B:left": (14, 43), "B:right": (6, 44)})
        self.assertEqual(serving_team_from_court(slots)[0], "B")
        # far team receiving (one up), near team serving with both players cut off
        slots = split_teams_court([P(4, 30, h=120), P(15, 43, h=90), P(5, -1, cut=True), P(14, -1, cut=True)])
        self.assertEqual(serving_team_from_court(slots)[0], "A")
        self.assertEqual(split_teams_court([P(14, 43)]).keys(), {"B:left"})  # far team faces the camera

    def test_court_map(self):
        from pipeline.court import corners_px, homography, to_court
        c = corners_px({"corners": [[0.1, 0.9], [0.9, 0.9], [0.6, 0.3], [0.4, 0.3]]}, 1000, 1000)
        H = homography(c)
        for k, (x, y) in {"NL": (0, 0), "FR": (20, 44)}.items():
            cx, cy = to_court(H, *c[k])
            self.assertAlmostEqual(cx, x, places=3)
            self.assertAlmostEqual(cy, y, places=3)

    def test_serving_team_from_depth(self):
        P = lambda y, h=100: {"foot": (0, y), "height": h}
        # Near team A: both deep (y ~ 950). Far team B: one back (300), one at the kitchen (420).
        team, conf = serving_team_from_depth({"P1": P(950), "P2": P(940), "P3": P(300, 50), "P4": P(420, 55)}, TEAMS)
        self.assertEqual(team, "A")
        self.assertGreater(conf, 0.9)

    def test_shirt_assignment(self):
        labs = [SHIRT_LAB["navy"] + 3, SHIRT_LAB["yellow"] - 4, SHIRT_LAB["red"], SHIRT_LAB["white"] - 10]
        got = assign_players(labs, {"P1": "red", "P2": "white", "P3": "navy", "P4": "yellow"})
        self.assertEqual({i: p for i, (p, _) in got.items()}, {0: "P3", 1: "P4", 2: "P1", 3: "P2"})


class SpeechTests(unittest.TestCase):
    def test_parse_call(self):
        from pipeline.speech import parse_call
        self.assertEqual(parse_call("Four two one."), [4, 2, 1])
        self.assertEqual(parse_call("okay ready? 10-8-2"), [10, 8, 2])
        self.assertEqual(parse_call("zero zero start"), [0, 0, 2])
        self.assertEqual(parse_call("seven, five, two"), [7, 5, 2])
        self.assertEqual(parse_call("five for one"), [5, 4, 1])
        self.assertEqual(parse_call("2 3 4"), None)  # server number must be 1 or 2
        self.assertIsNone(parse_call("nice shot, go to the net"))
        self.assertIsNone(parse_call("going to for to"))

    def test_calls_stay_with_their_rally(self):
        from pipeline.speech import calls_for_clips
        words = [{"t": 1.0, "word": "three", "p": 0.9}, {"t": 1.3, "word": "two", "p": 0.9}, {"t": 1.6, "word": "one", "p": 0.9},
                 {"t": 30.0, "word": "nice", "p": 0.9}]
        clips = [{"tStart": 3.0, "tEnd": 20.0, "obs": {}}, {"tStart": 24.0, "tEnd": 40.0, "obs": None}]
        self.assertEqual(calls_for_clips(words, clips), 1)
        self.assertEqual(clips[0]["obs"]["call"], [3, 2, 1])
        self.assertFalse((clips[1]["obs"] or {}).get("call"))


class ScoringTests(unittest.TestCase):
    def test_zero_zero_two_and_side_out(self):
        s = start_state(TEAMS, "A", {"A": "P1", "B": "P3"})
        self.assertEqual(snapshot(s, TEAMS)["returner"], "P3")
        s = apply(s, "receivers", TEAMS)  # first server of the game loses: side-out
        self.assertEqual((s.serving, s.number, s.server), ("B", 1, "P3"))
        s = apply(s, "servers", TEAMS)  # B scores, B swaps sides
        self.assertEqual(s.score, (0, 1))
        self.assertEqual(snapshot(s, TEAMS)["serverSide"], "left")
        s = apply(s, "receivers", TEAMS)
        self.assertEqual((s.number, s.server), (2, "P4"))

    def test_shot_types(self):
        self.assertEqual(shot_types([0, 1, 2, 3.5, 4.7], InferParams())[2], "drop")
        self.assertEqual(shot_types([0, 1, 2, 2.6, 3.2], InferParams())[2], "drive")
        types = shot_types([0, 1, 2, 3.5, 4.8, 6.1, 7.4, 7.8], InferParams())
        self.assertEqual(types[3:6], ["dink", "dink", "dink"])
        self.assertEqual(types[6], "speedup")


def observe(truth_rally, shots, rng, q_team=0.9, q_side=0.85, q_hit=0.9, call=0.0, stack=(), feet=False, hands=None):
    """Fake what the video reports for one rally: the serving team, the server's side, and wrist speeds by
    court slot ("A:right"), with errors at the given rates. hands: a random generator for whose hand the ball was at on
    each shot (who.py), unread or wrong as often as at the serves of the 8 marked games (16 and 4 of 245). No player identities, like the real pipeline."""
    flip = lambda t: "B" if t == "A" else "A"
    team = truth_rally["servingTeam"] if rng.random() < q_team else flip(truth_rally["servingTeam"])
    side = truth_rally["serverSide"] if rng.random() < q_side else ("left" if truth_rally["serverSide"] == "right" else "right")
    slot_of = {}
    for t in "AB":
        r = truth_rally["right"][t]
        slot_of[r] = f"{t}:right"
        slot_of[next(p for p in TEAMS[t] if p != r)] = f"{t}:left"
    sobs = []
    flipside = lambda slot: slot.split(":")[0] + (":left" if slot.endswith("right") else ":right")
    for k, s in enumerate(shots, start=1):
        # a stacking team switches sides right after the serve (servers) or the return (receivers)
        where = {pid: (flipside(sl) if sl[0] in stack and k >= 3 else sl) for pid, sl in slot_of.items()}
        speeds = {x: round(rng.uniform(0.0, 0.08), 3) for x in ("A:right", "A:left", "B:right", "B:left")}
        soft = s.get("type") == "dink"
        if rng.random() < q_hit:
            speeds[where[s["hitter"]]] = round(rng.uniform(0.15, 0.25) if soft and feet else rng.uniform(0.45, 0.6) if s.get("type") == "speedup" and feet else rng.uniform(0.2, 0.5), 3)
        looks = {sl: [b + rng.gauss(0, 12 if rng.random() < 0.1 else 4) for b in LOOKS[pid]] for pid, sl in where.items()}
        sobs.append({"t": s["t"], "speeds": speeds, "wings": {where[s["hitter"]]: s.get("wing")}, "seen": 4, "looks": looks})
        if hands and hands.random() > 0.065:
            at = where[s["hitter"]] if hands.random() > 0.017 else flipside(where[s["hitter"]])
            sobs[-1]["ballDist"] = {at: 0.1, flipside(at): 1.8}
        if feet:  # camera-side team A: baseline low in the picture (0.95), kitchen line 0.62; far team B: 0.30 and 0.45
            prev = shots[k - 2].get("type") if k >= 2 else None
            up = k >= 4 and (s.get("type") in ("dink", "speedup") or prev in ("dink", "speedup"))
            def y(team, fwd):
                base, kit = (0.95, 0.62) if team == "A" else (0.30, 0.45)
                return round(base + (kit - base) * fwd + rng.gauss(0, 0.01), 4)
            sobs[-1]["feet"] = {sl: y(sl[0], rng.uniform(0.85, 1.0) if up else rng.uniform(0.0, 0.6)) for sl in ("A:right", "A:left", "B:right", "B:left")}
    # Appearance: each player has a base look (torso + legs Lab); every sighting is noisy, sometimes badly.
    look = {}
    for pid, slot in slot_of.items():
        base = LOOKS[pid]
        noise = 12 if rng.random() < 0.1 else 4
        look[slot] = [b + rng.gauss(0, noise) for b in base]
    out = {"servingTeam": team, "servingTeamConf": 0.85, "serverSide": side, "shots": sobs, "seen": 4, "look": look}
    if call and rng.random() < call:  # the score call was heard; 90% of those read right
        sc = truth_rally["scoreBefore"]; st = truth_rally["servingTeam"]
        c = [sc[st], sc["B" if st == "A" else "A"], truth_rally["serverNumber"]]
        if rng.random() > 0.9:
            c[rng.randrange(3)] += rng.choice([-1, 1])
        out["call"] = c
    return out


# Partners differ in at least some clothing, but not always by much.
LOOKS = {"P1": [60, 10, 20, 40, 0, 0], "P2": [55, 0, 5, 30, 5, 5], "P3": [70, -5, 30, 35, 0, -10], "P4": [50, 15, 15, 45, 5, -5]}


@unittest.skipUnless(HAS_NODE, "node not installed")
class InferenceTests(unittest.TestCase):
    def run_seed(self, seed, junk=2, drop=1, answer_key=False, replays=0, calls=0.0, stack=0.0, no_lock=False, feet=False, jitter=0.0):
        data = node("synth", str(seed))
        m, truth = data["match"], data["truth"]
        rng = random.Random(seed)
        clips, truth_winners, pairs = [], [], []
        for g, tg in zip(m["games"], truth):
            for r, tr in zip(g["rallies"], tg["rallies"]):
                pairs.append((r, tr))
                pops = [{"t": s["t"] + (rng.gauss(0, jitter) if jitter else 0)} for s in r["shots"]]
                st = tuple(t for t in "AB" if stack and rng.random() < stack)
                clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": pops, "obs": observe(tr, r["shots"], rng, call=calls, stack=st, feet=feet)})
                if no_lock:
                    for so in clips[-1]["obs"]["shots"]:
                        so.pop("looks", None)
                truth_winners.append((r["tStart"], tr["winnerTeam"]))
        for i in rng.sample(range(5, len(clips) - 5), replays):  # a do-over just before a real rally: the same serve, twice
            r, tr = pairs[i]
            t0 = r["tStart"] - 4.0
            fake = [{"t": t0 + 0.9 * k, "hitter": s["hitter"], "wing": s.get("wing")} for k, s in enumerate(r["shots"][:3])]
            clips.append({"tStart": t0, "tEnd": t0 + 2.5, "pops": [{"t": f["t"]} for f in fake], "obs": observe(tr, fake, rng, call=calls), "replay": True})
            truth_winners.append((t0, "replay"))
        clips.sort(key=lambda c: c["tStart"])
        dropped = set(rng.sample(range(5, len(clips) - 5), drop))
        clips = [c for i, c in enumerate(clips) if i not in dropped]
        truth_kept = [w for i, w in enumerate(truth_winners) if i not in dropped]
        for _ in range(junk):  # clips that are not rallies: no serve reading, a couple of pops
            t = rng.uniform(0, clips[-1]["tEnd"])
            clips.append({"tStart": t, "tEnd": t + 1, "pops": [{"t": t + 0.2}, {"t": t + 0.9}], "obs": None, "junk": True})
        clips.sort(key=lambda c: c["tStart"])
        setup = {"id": m["id"], "date": m["date"], "teams": TEAMS, "format": {**m["format"], "gamesToWin": 2},
                 "firstGameStart": m["games"][0]["start"], "video": None,
                 "answerKey": {"scores": [[t["finalScore"]["A"], t["finalScore"]["B"]] for t in truth]} if answer_key else None}
        from pipeline.identity import label_looks
        label_looks(clips)
        match, summary = infer_match(clips, setup)
        return match, summary, truth, truth_kept, clips

    def winner_of(self, match):
        out = []
        for g in match["games"]:
            s = start_state(TEAMS, g["start"]["servingTeam"], g["start"]["right"])
            for r in g["rallies"]:
                w = rally_winner(r)
                snap = snapshot(s, TEAMS)
                if r.get("note") is None:  # skip rallies the decoder inserted for missed audio
                    out.append((r["tStart"], "replay" if w == "replay" else snap["servingTeam"] if w == "servers" else snap["receivingTeam"]))
                s = apply(s, w, TEAMS)
        return out

    def test_recovers_scores_without_answer_key(self):
        exact, total_acc, silent_wrong = 0, [], []
        for seed in range(1, 11):
            match, summary, truth, truth_kept, _ = self.run_seed(seed)
            want = [(t["finalScore"]["A"], t["finalScore"]["B"]) for t in truth]
            replay = node_validate(match)
            scores = [(s["A"], s["B"]) for s in replay["finalScores"]]
            exact += scores == want
            want_by_t = dict(truth_kept)
            got_by_t = dict(self.winner_of(match))
            total_acc.append(sum(got_by_t.get(t) == w for t, w in want_by_t.items()) / len(want_by_t))
            flagged = {r["tStart"] for g in match["games"] for r in g["rallies"] if r["review"]["flagged"]}
            silent_wrong.append(sum(got_by_t.get(t) != w and t not in flagged for t, w in want_by_t.items()) / len(want_by_t))
            errors = [i for i in replay["issues"] if i["severity"] == "error"]
            self.assertEqual(errors, [], f"seed {seed}: engine found errors")
        self.assertGreaterEqual(exact, 8, f"final scores right in only {exact}/10 matches")
        print(f"\n  rally winners right: {np.mean(total_acc):.1%}; wrong and not flagged: {np.mean(silent_wrong):.1%}; "
              f"exact final scores: {exact}/10")
        # The simulated video readings are deliberately noisy (serving team 90%, server 75%, positions 85% right).
        self.assertGreater(np.mean(total_acc), 0.90)
        self.assertLess(np.mean(silent_wrong), 0.03)

    def test_answer_key_pins_the_scores(self):
        for seed in range(1, 6):
            match, *_ , truth, _, _ = self.run_seed(seed, answer_key=True)
            scores = [(s["A"], s["B"]) for s in node_validate(match)["finalScores"]]
            self.assertEqual(scores, [(t["finalScore"]["A"], t["finalScore"]["B"]) for t in truth])

    def test_video_starting_mid_game(self):
        good = 0
        for seed in range(1, 5):
            data = node("synth", str(seed))
            m, truth = data["match"], data["truth"]
            rng = random.Random(seed)
            clips = []
            for gi, (g, tg) in enumerate(zip(m["games"], truth)):
                for ri, (r, tr) in enumerate(zip(g["rallies"], tg["rallies"])):
                    if gi == 0 and ri < 9:
                        continue  # the camera started at rally 10
                    clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": [{"t": s["t"]} for s in r["shots"]], "obs": observe(tr, r["shots"], rng)})
            from pipeline.identity import label_looks
            label_looks(clips)
            # the score call when the camera started, as the player would type it at setup
            mid = node_score_call(m, 9)
            setup = {"id": m["id"], "date": m["date"], "teams": TEAMS, "format": {**m["format"], "gamesToWin": 2}, "firstGameStart": None, "midGame": True, "midGameStart": mid}
            match, _ = infer_match(clips, setup)
            got = [(x["A"], x["B"]) for x in node_validate(match)["finalScores"]]
            good += got == [(t["finalScore"]["A"], t["finalScore"]["B"]) for t in truth]
        self.assertGreaterEqual(good, 3, f"mid-game start: final scores right in {good}/4")

    def test_teams_switch_ends(self):
        # Ends change after each game and at 6 in game 3. The near team (vision's "A") is really team B after a change.
        from pipeline.identity import label_looks
        from pipeline.infer import swap_obs
        rule = {"betweenGames": True, "midpoint": "deciding"}
        good, good_forced, switches_right, n = 0, 0, 0, 0
        for seed in range(1, 6):
            data = node("synth", str(seed))
            m, truth = data["match"], data["truth"]
            rng = random.Random(seed)
            clips, want_sw, prev = [], [], 0
            for gi, (g, tg) in enumerate(zip(m["games"], truth)):
                for r, tr in zip(g["rallies"], tg["rallies"]):
                    o = observe(tr, r["shots"], rng)
                    f = (gi + (1 if gi == 2 and max(tr["scoreBefore"].values()) >= 6 else 0)) % 2
                    if f != prev:
                        want_sw.append(round(r["tStart"], 2))
                    prev = f
                    clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": [{"t": s["t"]} for s in r["shots"]], "obs": swap_obs(o) if f else o})
            for c in clips:  # what vision reports: no flipped marker
                if c["obs"]:
                    c["obs"].pop("flipped", None)
            label_looks(clips)
            want = [(t["finalScore"]["A"], t["finalScore"]["B"]) for t in truth]
            setup = {"id": m["id"], "date": m["date"], "teams": TEAMS, "format": {**m["format"], "gamesToWin": 2},
                     "firstGameStart": m["games"][0]["start"], "video": None, "switchEnds": rule}
            match, summary = infer_match(copy.deepcopy(clips), setup)
            got = [(x["A"], x["B"]) for x in node_validate(match)["finalScores"]]
            good += got == want
            switches_right += match["endSwitches"] == want_sw
            # a review fix gives the exact times
            match2, _ = infer_match(copy.deepcopy(clips), {**setup, "switchEnds": None, "endSwitchTimes": want_sw})
            good_forced += [(x["A"], x["B"]) for x in node_validate(match2)["finalScores"]] == want
            self.assertEqual(match2["endSwitches"], want_sw)
            n += 1
        print(f"\n  ends switching: scores right {good}/{n} from the rule, {good_forced}/{n} from review times; switch points right {switches_right}/{n}")
        self.assertGreaterEqual(good, n - 1)
        self.assertGreaterEqual(good_forced, n - 1)
        self.assertGreaterEqual(switches_right, n - 1)

    def test_mid_game_server_entry_keeps_players_straight(self):
        # Without the server and right receiver, partners can come out swapped (nothing in the video names them).
        # The entry names the server but not their side, so which partner is which hangs on the video's reading of the
        # server's side in the first serves: whose hand the ball was at (infer.served_from). Expect most seeds right.
        good = []
        for seed in range(1, 5):
            data = node("synth", str(seed))
            m, truth = data["match"], data["truth"]
            rng, hands = random.Random(seed), random.Random(1000 + seed)
            clips, true_hitters = [], {}
            for gi, (g, tg) in enumerate(zip(m["games"], truth)):
                for ri, (r, tr) in enumerate(zip(g["rallies"], tg["rallies"])):
                    if gi == 0 and ri < 9:
                        continue
                    clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": [{"t": s["t"]} for s in r["shots"]], "obs": observe(tr, r["shots"], rng, hands=hands)})
                    true_hitters[r["tStart"]] = [s["hitter"] for s in r["shots"]]
            from pipeline.identity import label_looks
            label_looks(clips)
            setup = {"id": m["id"], "date": m["date"], "teams": TEAMS, "format": {**m["format"], "gamesToWin": 2}, "firstGameStart": None, "midGame": True, "midGameStart": node_score_call(m, 9)}
            match, _ = infer_match(clips, setup)
            ok = tot = 0
            for g in match["games"]:
                for r in g["rallies"]:
                    th = true_hitters.get(r.get("tStart"))
                    if not th or len(th) != len(r["shots"]):
                        continue
                    for s, h in zip(r["shots"], th):
                        tot += 1; ok += s.get("hitter") == h
            good.append(ok / max(tot, 1) > 0.8)
        self.assertGreaterEqual(sum(good), 3, f"players kept straight in {sum(good)}/4 seeds")

    def test_do_overs_are_found(self):
        # A let or a ball rolling on: the same serve is taken again, so the next rally starts from the same spot.
        found = total = wrong = 0
        for seed in range(1, 5):
            match, summary, truth, truth_kept, _ = self.run_seed(seed, replays=2, junk=0, drop=0)
            got = dict(self.winner_of(match))
            for t, w in truth_kept:
                if w == "replay":
                    total += 1; found += got.get(t) == "replay"
                elif got.get(t) == "replay":
                    wrong += 1
            flagged_replays = [r for g in match["games"] for r in g["rallies"] if (r.get("ending") or {}).get("type") == "replay"]
            self.assertTrue(all(r["review"]["flagged"] for r in flagged_replays), "every guessed do-over is flagged")
            errors = [i for i in node_validate(match)["issues"] if i["severity"] == "error"]
            self.assertEqual(errors, [])
        print(f"\n  do-overs found: {found}/{total}; real rallies called do-overs: {wrong}")
        # Simulated readings are noisy; a missed do-over is called a win and usually gets flagged by the next serve.
        self.assertGreaterEqual(2 * found, total)
        self.assertLessEqual(wrong, 2)

    def test_score_calls_help(self):
        acc = {}
        for calls in (0.0, 0.8):
            ok = n = 0
            for seed in range(1, 6):
                match, summary, truth, truth_kept, _ = self.run_seed(seed, calls=calls)
                got = dict(self.winner_of(match))
                ok += sum(got.get(t) == w for t, w in truth_kept); n += len(truth_kept)
            acc[calls] = ok / n
        print(f"\n  rally winners right without score calls {acc[0.0]:.1%}, with 80% heard {acc[0.8]:.1%}")
        self.assertGreaterEqual(acc[0.8], acc[0.0])

    def test_side_lock_follows_stacking(self):
        # Half the rallies, a team stacks (partners switch right after the serve or return). Without following the
        # switch, every later hit by that team goes to the wrong partner.
        acc = {}
        for no_lock in (True, False):
            ok = tot = 0
            for seed in range(1, 4):
                match, summary, truth, truth_kept, clips = self.run_seed(seed, junk=0, drop=0, stack=0.5, no_lock=no_lock)
                data = node("synth", str(seed))
                true_h = {r["tStart"]: [x["hitter"] for x in r["shots"]] for g in data["match"]["games"] for r in g["rallies"]}
                for g in match["games"]:
                    for r in g["rallies"]:
                        th = true_h.get(r["tStart"])
                        if th and len(th) == len(r["shots"]):
                            for k, (x, h) in enumerate(zip(r["shots"], th)):
                                if k >= 2:
                                    tot += 1; ok += x["hitter"] == h
            acc[no_lock] = ok / tot
        print(f"\n  hitters right on shots 3+ with stacking: without side lock {acc[True]:.1%}, with {acc[False]:.1%}")
        self.assertGreater(acc[False], acc[True] + 0.1)
        self.assertGreater(acc[False], 0.85)

    def test_dinks_and_speedups_from_feet(self):
        # Sound timing is jittery; where the players stand (all four up at the kitchen) and how hard the hitter swings
        # should sort dinks and speed-ups better than timing alone.
        res = {}
        for feet in (False, True):
            tp = {"dink": 0, "speedup": 0}; fp = dict(tp); fn = dict(tp)
            for seed in range(1, 4):
                match, summary, truth, truth_kept, clips = self.run_seed(seed, junk=0, drop=0, feet=feet, jitter=0.15)
                data = node("synth", str(seed))
                true_t = {r["tStart"]: [x.get("type") for x in r["shots"]] for g in data["match"]["games"] for r in g["rallies"]}
                for g in match["games"]:
                    for r in g["rallies"]:
                        tt = true_t.get(r["tStart"])
                        if not tt or len(tt) != len(r["shots"]):
                            continue
                        for x, t in zip(r["shots"][3:], tt[3:]):
                            for kind in tp:
                                if x["type"] == kind and t == kind: tp[kind] += 1
                                elif x["type"] == kind: fp[kind] += 1
                                elif t == kind: fn[kind] += 1
            res[feet] = {k: round(2 * tp[k] / max(1, 2 * tp[k] + fp[k] + fn[k]), 3) for k in tp}
        print(f"\n  F1 timing only {res[False]}, with feet and swing speed {res[True]}")
        self.assertGreater(res[True]["dink"], res[False]["dink"])
        self.assertGreater(res[True]["speedup"], res[False]["speedup"])

    def test_junk_clips_are_ignored(self):
        match, summary, *_ = self.run_seed(4, junk=4, drop=0)
        self.assertGreaterEqual(summary["ignoredClips"], 3)


def node_score_call(m, rally_index):
    """Score call before rally N of game 1, replayed with the Python scoring."""
    g = m["games"][0]
    st = start_state(TEAMS, g["start"]["servingTeam"], g["start"]["right"])
    for r in g["rallies"][:rally_index]:
        st = apply(st, "servers" if r["lastGoodShot"] % 2 == 1 else "receivers", TEAMS)
    i = 0 if st.serving == "A" else 1
    return {"servingTeam": st.serving, "call": f"{st.score[i]}-{st.score[1 - i]}-{st.number}", "server": st.server, "receiverRight": st.right[1 - i]}


def node_validate(match):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(match, f)
    try:
        return node("validate", f.name)
    finally:
        os.unlink(f.name)


@unittest.skipUnless(HAS_FFMPEG and HAS_NODE, "ffmpeg or node not installed")
class RunTests(unittest.TestCase):
    def test_end_to_end_on_a_drive_folder(self):
        from pipeline import run
        from scipy.io import wavfile
        data = node("synth", "7")
        m = data["match"]
        g0 = m["games"][0]
        rallies = g0["rallies"][:6]
        times = [s["t"] for r in rallies for s in r["shots"]]
        x, sr = click_track(times, dur=times[-1] + 3)
        with tempfile.TemporaryDirectory() as root:
            for d in ("Inbox", "App", "Data/matches"):
                os.makedirs(os.path.join(root, d))
            wav = os.path.join(root, "a.wav")
            wavfile.write(wav, sr, (x * 32767).astype(np.int16))
            video = os.path.join(root, "Inbox", "IMG_0001.MOV")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=green:s=320x240:d={times[-1] + 3}",
                            "-i", wav, "-shortest", "-c:v", "libx264", "-c:a", "aac", video], check=True)
            os.remove(wav)
            setup = {"id": "M0042", "status": "awaiting_video", "date": "2026-12-06", "teams": TEAMS,
                     "format": {"pointsToWin": 11, "winBy": 2, "gamesToWin": 2}, "firstGameStart": g0["start"],
                     "shirts": {}, "video": {"fileName": "IMG_0001.MOV"}}
            with open(os.path.join(root, "App", "setups.json"), "w") as f:
                json.dump([setup], f)
            rng = random.Random(1)
            truth = data["truth"][0]["rallies"][:6]

            class FakeAnalyzer:
                def __init__(self):
                    self.i = 0

                def analyze_rally(self, clip):
                    o = observe(truth[self.i], rallies[self.i]["shots"], rng, 1, 1, 1)
                    self.i += 1
                    return o

            pairs, notes = run.find_work(root)
            self.assertEqual(len(pairs), 1)
            args = SimpleNamespace(no_vision=False, dry_run=False)
            run.process(pairs[0][0], pairs[0][1], root, args, analyzer_factory=FakeAnalyzer)
            with open(os.path.join(root, "Data", "matches", "M0042.json")) as f:
                out = json.load(f)
            self.assertEqual(sum(len(g["rallies"]) for g in out["games"]), 6)
            self.assertTrue(os.path.exists(os.path.join(root, "Data", "video", "M0042.mp4")))
            self.assertTrue(os.path.exists(os.path.join(root, "Processed", "IMG_0001.MOV")))
            self.assertFalse(os.path.exists(video))
            self.assertEqual(run.find_work(root)[0], [])  # second run: nothing to do
            # "Process again" from the app: the setup comes back with a newer reprocess time; the video is in Processed/
            with open(os.path.join(root, "App", "setups.json")) as f:
                setups = json.load(f)
            setups[0]["reprocess"] = "2999-01-01T00:00:00+00:00"
            with open(os.path.join(root, "App", "setups.json"), "w") as f:
                json.dump(setups, f)
            os.makedirs(os.path.join(root, "App", "corrections"), exist_ok=True)
            with open(os.path.join(root, "App", "corrections", "M0042.json"), "w") as f:
                json.dump(out, f)
            pairs, notes = run.find_work(root)
            self.assertEqual([(s["id"], os.path.basename(os.path.dirname(v))) for s, v in pairs], [("M0042", "Processed")])
            run.process(pairs[0][0], pairs[0][1], root, args, analyzer_factory=FakeAnalyzer)
            self.assertFalse(os.path.exists(os.path.join(root, "App", "corrections", "M0042.json")))
            self.assertEqual(len(os.listdir(os.path.join(root, "App", "corrections-old"))), 1)
            self.assertTrue(os.path.exists(os.path.join(root, "Processed", "IMG_0001.MOV")))
            setups[0]["reprocess"] = "2000-01-01T00:00:00+00:00"  # older than the result: done
            with open(os.path.join(root, "App", "setups.json"), "w") as f:
                json.dump(setups, f)
            self.assertEqual(run.find_work(root)[0], [])


if __name__ == "__main__":
    unittest.main()


class LearnTests(unittest.TestCase):
    def test_learns_from_corrections(self):
        import copy
        from pipeline import learn
        rng = random.Random(3)
        with tempfile.TemporaryDirectory() as root:
            for d in ("App/corrections", "Data/matches", "Data/logs"):
                os.makedirs(os.path.join(root, d))
            ids = []
            for seed in (1, 2, 3):
                truth = node("synth", str(seed))["match"]
                mid = f"M00{seed}"
                truth["id"] = mid
                orig = copy.deepcopy(truth)
                cands = []
                for g in orig["games"]:
                    for r in g["rallies"]:
                        for s in r["shots"]:
                            cands.append({"t": s["t"], "rise": round(rng.uniform(17, 30), 1)})
                        for _ in range(2):  # bounces and other courts, quieter
                            cands.append({"t": round(rng.uniform(r["tStart"], r["tEnd"]), 2), "rise": round(rng.uniform(8, 15), 1)})
                        if len(r["shots"]) >= 3 and r["shots"][2].get("type") in ("drop", "drive") and rng.random() < 0.3:
                            r["shots"][2]["type"] = "drive" if r["shots"][2]["type"] == "drop" else "drop"
                corr = copy.deepcopy(truth)
                for g in corr["games"]:
                    for r in g["rallies"]:
                        r["review"] = {"flagged": False, "reviewed": True}
                for path, obj in ((f"Data/matches/{mid}.json", orig), (f"App/corrections/{mid}.json", corr),
                                  (f"Data/logs/{mid}.debug.json", {"candidates": cands, "clips": []})):
                    with open(os.path.join(root, path), "w") as f:
                        json.dump(obj, f)
                ids.append(mid)
            # A match marked "don't learn" is skipped
            with open(os.path.join(root, "App/corrections/M009.json"), "w") as f:
                json.dump({**corr, "id": "M009", "learn": False}, f)
            model = learn.update(root)
            self.assertEqual(model["basedOn"]["matches"], ids)
            st = model["settings"]
            self.assertGreater(st["rise_db"], learn.DEFAULTS["rise_db"])  # the quiet sounds were all not hits
            self.assertLess(st["rise_db"], 17)
            for m in model["report"]["matches"]:
                self.assertEqual(m["winnerRightPct"], 100)
                self.assertLess(m["thirdShotTypeRightPct"], 100)
            self.assertTrue(os.path.exists(os.path.join(root, "App", "model.json")))
            from pipeline.audio import PopParams
            from pipeline.infer import InferParams
            pp, ip = PopParams(), InferParams()
            changed = learn.apply_settings(model, pp, ip)
            self.assertEqual(pp.rise_db, st["rise_db"])
            self.assertTrue(any(c.startswith("rise_db") for c in changed))
            self.assertTrue(learn.describe(model))


    def test_merged_player_is_not_a_wrong_hitter(self):
        from pipeline import learn
        with tempfile.TemporaryDirectory() as root:
            for d in ("App/corrections", "Data/matches"):
                os.makedirs(os.path.join(root, d))
            for path, obj in (("App/players.json", [{"id": "P1"}, {"id": "P2", "mergedInto": "P3"}, {"id": "P3", "mergedInto": "P1"}]),
                              ("Data/matches/M1.json", {"teams": {"A": ["P2", "P4"]}, "shirts": {"P2": "red"}}),
                              ("App/corrections/M1.json", {"teams": {"A": ["P1", "P4"]}, "shirts": {"P1": "red"}})):
                with open(os.path.join(root, path), "w") as f:
                    json.dump(obj, f)
            [m] = learn.labelled_matches(root)
            self.assertEqual(m["original"], m["corrected"])


class ActivityTests(unittest.TestCase):
    def test_stance_timeline_splits_glued_rallies_and_drops_noise(self):
        from pipeline.rallies import segment_with_activity
        # Rally 1: hits every ~0.8 s to 11 s; noise pops 14-20 s; rally 2 serve at 22 s (players upright for the
        # serve and return), a 3.9 s quiet dink stretch inside it, ending at 40 s.
        r1 = [0.5 + 0.8 * i for i in range(14)]
        noise = [14.2, 15.0, 16.0, 17.0, 18.3, 19.5, 20.1]
        r2 = [22.2, 22.8, 23.8, 25.9, 26.9, 27.8, 28.6, 29.5, 30.3, 31.2, 35.1, 36.0, 37.0, 38.1, 39.0, 40.0]
        pops = [{"t": t, "rise": 18} for t in r1 + noise + r2]
        def ready(t):
            if 1 <= t <= 12 or 26.5 <= t <= 40.5:
                return 2
            return 0
        timeline = [[t / 4, ready(t / 4)] for t in range(0, 4 * 45)]
        clips, dropped = segment_with_activity(pops, timeline)
        got = [(c["pops"][0]["t"], c["pops"][-1]["t"]) for c in clips]
        self.assertEqual(got, [(0.5, r1[-1]), (22.2, 40.0)])
        self.assertEqual(sum(len(d["pops"]) for d in dropped), len(noise))

    def test_paddle_juggling_and_bounce_hit_pairs(self):
        from pipeline.rallies import segment_with_activity
        rally = [1.0, 2.0, 2.3, 3.1, 4.0, 5.0]           # 2.0 and 2.3: bounce then hit -> one shot
        juggle = [20.0, 20.31, 20.62, 20.93, 21.24]       # ball bounced on a paddle between points, players in stance
        pops = [{"t": t, "rise": 15 + (t == 2.3)} for t in rally + juggle]
        timeline = [[t / 4, 2 if (0.5 <= t / 4 <= 6 or 19.5 <= t / 4 <= 21.5) else 0] for t in range(0, 4 * 25)]
        clips, _ = segment_with_activity(pops, timeline)
        self.assertEqual([[q["t"] for q in c["pops"]] for c in clips], [[1.0, 2.3, 3.1, 4.0, 5.0]])

    def test_falls_back_to_sound_only_without_a_timeline(self):
        from pipeline.rallies import segment_with_activity, segment
        pops = [{"t": t} for t in (1, 2, 3, 10, 11)]
        self.assertEqual(segment_with_activity(pops, [])[0], segment(pops))

    def test_ready_stance(self):
        from pipeline.vision import ready_stance
        kp = np.zeros((17, 3)); kp[:, 2] = 0.9
        kp[11, :2], kp[12, :2] = (100, 200), (120, 200)      # hips
        kp[13, :2], kp[14, :2] = (70, 250), (150, 250)       # knees out and bent
        kp[15, :2], kp[16, :2] = (80, 300), (140, 300)       # feet wide
        self.assertTrue(ready_stance(kp))
        kp[13, :2], kp[14, :2] = (100, 250), (120, 250)      # straight legs, feet together: walking/standing
        kp[15, :2], kp[16, :2] = (100, 300), (120, 300)
        self.assertFalse(ready_stance(kp))
