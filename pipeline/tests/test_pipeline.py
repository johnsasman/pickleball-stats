"""Run from the repo root:  python -m unittest discover -s pipeline/tests -t .

Some tests call node (the JS engine) and ffmpeg; they are skipped when those are missing.
"""
import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pipeline.audio import PopParams, detect_pops
from pipeline.colors import SHIRT_LAB, assign_players
from pipeline.infer import InferParams, infer_match, shot_types
from pipeline.rallies import segment
from pipeline.scoring import apply, snapshot, start_state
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


def observe(truth_rally, shots, rng, q_team=0.9, q_side=0.85, q_hit=0.9):
    """Fake what the video reports for one rally: the serving team, the server's side, and wrist speeds by
    court slot ("A:right"), with errors at the given rates. No player identities, like the real pipeline."""
    flip = lambda t: "B" if t == "A" else "A"
    team = truth_rally["servingTeam"] if rng.random() < q_team else flip(truth_rally["servingTeam"])
    side = truth_rally["serverSide"] if rng.random() < q_side else ("left" if truth_rally["serverSide"] == "right" else "right")
    slot_of = {}
    for t in "AB":
        r = truth_rally["right"][t]
        slot_of[r] = f"{t}:right"
        slot_of[next(p for p in TEAMS[t] if p != r)] = f"{t}:left"
    sobs = []
    for s in shots:
        speeds = {k: round(rng.uniform(0.0, 0.08), 3) for k in ("A:right", "A:left", "B:right", "B:left")}
        if rng.random() < q_hit:
            speeds[slot_of[s["hitter"]]] = round(rng.uniform(0.2, 0.5), 3)
        sobs.append({"t": s["t"], "speeds": speeds, "wings": {slot_of[s["hitter"]]: s.get("wing")}, "seen": 4})
    # Appearance: each player has a base look (torso + legs Lab); every sighting is noisy, sometimes badly.
    look = {}
    for pid, slot in slot_of.items():
        base = LOOKS[pid]
        noise = 12 if rng.random() < 0.1 else 4
        look[slot] = [b + rng.gauss(0, noise) for b in base]
    return {"servingTeam": team, "servingTeamConf": 0.85, "serverSide": side, "shots": sobs, "seen": 4, "look": look}


# Partners differ in at least some clothing, but not always by much.
LOOKS = {"P1": [60, 10, 20, 40, 0, 0], "P2": [55, 0, 5, 30, 5, 5], "P3": [70, -5, 30, 35, 0, -10], "P4": [50, 15, 15, 45, 5, -5]}


@unittest.skipUnless(HAS_NODE, "node not installed")
class InferenceTests(unittest.TestCase):
    def run_seed(self, seed, junk=2, drop=1, answer_key=False):
        data = node("synth", str(seed))
        m, truth = data["match"], data["truth"]
        rng = random.Random(seed)
        clips, truth_winners = [], []
        for g, tg in zip(m["games"], truth):
            for r, tr in zip(g["rallies"], tg["rallies"]):
                pops = [{"t": s["t"]} for s in r["shots"]]
                clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": pops, "obs": observe(tr, r["shots"], rng)})
                truth_winners.append((r["tStart"], tr["winnerTeam"]))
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
                w = "servers" if r["lastGoodShot"] % 2 == 1 else "receivers"
                snap = snapshot(s, TEAMS)
                if r.get("note") is None:  # skip rallies the decoder inserted for missed audio
                    out.append((r["tStart"], snap["servingTeam"] if w == "servers" else snap["receivingTeam"]))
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

    def test_mid_game_server_entry_keeps_players_straight(self):
        # Without the server and right receiver, partners can come out swapped (nothing in the video names them).
        # The entry anchors only the first serve, so a bad reading there can still swap a team: expect most seeds right.
        good = []
        for seed in range(1, 5):
            data = node("synth", str(seed))
            m, truth = data["match"], data["truth"]
            rng = random.Random(seed)
            clips, true_hitters = [], {}
            for gi, (g, tg) in enumerate(zip(m["games"], truth)):
                for ri, (r, tr) in enumerate(zip(g["rallies"], tg["rallies"])):
                    if gi == 0 and ri < 9:
                        continue
                    clips.append({"tStart": r["tStart"], "tEnd": r["tEnd"], "pops": [{"t": s["t"]} for s in r["shots"]], "obs": observe(tr, r["shots"], rng)})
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
