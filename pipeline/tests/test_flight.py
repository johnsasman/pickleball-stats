"""Shots as 3D flights (pipeline/flight.py): camera, bounce and landing spot, and carrying on a rally that was cut short."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pipeline import flight
from pipeline.track import SOUND_LAG

W, H_ = 1920, 1080


def make_camera():  # 10.5 ft up, 8.5 ft behind the near baseline, looking down the court
    pos, look = np.array([10.5, -8.5, 10.5]), np.array([10.0, 24.0, 0.0])
    z = (look - pos) / np.linalg.norm(look - pos)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return {"f": 920.0, "R": R, "tv": -R @ pos, "cx": W / 2, "cy": H_ / 2}


CAM = make_camera()


def see(P):
    q = np.atleast_2d(P) @ CAM["R"].T + CAM["tv"]
    return np.c_[CAM["f"] * q[:, 0] / q[:, 2] + CAM["cx"], CAM["f"] * q[:, 1] / q[:, 2] + CAM["cy"]]


def court_map():
    K = np.array([[CAM["f"], 0, CAM["cx"]], [0, CAM["f"], CAM["cy"]], [0, 0, 1]])
    H = np.linalg.inv(K @ np.c_[CAM["R"][:, :2], CAM["tv"]])
    return H / H[2, 2]


def shot(start, speed, n, bounce=flight.NONE):
    return flight.fly(np.array([[*start, *speed, .65, .65]], float), np.array([bounce]), n)[0]


class Flight(unittest.TestCase):
    def test_camera_from_the_court_map(self):
        c = flight.camera(court_map(), W, H_)
        pos = -c["R"].T @ c["tv"]
        self.assertLess(np.abs(pos - [10.5, -8.5, 10.5]).max(), 0.5)

    def test_bounce_and_landing_spot(self):
        P = shot((8, 2, 3), (3, 50, 14), 90)
        b = int(np.argmax(P[:, 2] < 0.12))
        P = shot((8, 2, 3), (3, 50, 14), b + 20, b)
        noise = np.random.RandomState(0).normal(0, 1, (len(P), 2))
        f = flight.fit(np.arange(len(P)), see(P) + noise, len(P), CAM)
        self.assertIsNotNone(f["bounce"])
        self.assertLessEqual(abs(f["bounce"][0] - b), 2)
        self.assertLess(np.hypot(*(np.array(f["bounce"][1:]) - P[b, :2])), 2.5)

    def test_volley_has_no_bounce(self):
        P = shot((8, 14, 3), (2, 38, 6), 40)
        f = flight.fit(np.arange(40), see(P), 40, CAM)
        self.assertIsNone(f["bounce"])
        self.assertLess(f["cost"], 0.2)

    def rally(self, shots):
        """Volleys back and forth: (hit times as sounds, what the detector sees)."""
        hits, frames, t = [], [], 5.0
        for start, speed, n in shots:
            hits.append(round(t + SOUND_LAG, 3))
            frames += [{"t": t + i / 60, "c": [[*p, 6, .8]]} for i, p in enumerate(see(shot(start, speed, n)))]
            t += n / 60
        return hits, frames

    BACK_AND_FORTH = [((8, 14, 3), (2, 38, 8), 42), ((9, 33, 3), (1, -38, 8), 42), ((10, 14, 3), (-2, 38, 8), 42),
                      ((8, 33, 3), (2, -38, 8), 42), ((9, 14, 3), (1, 38, 8), 42)]

    def extend(self, hits, frames, known, sounds):
        pops = [{"t": t, "db": -30.0, "rise": 20.0} for t in sounds]
        clip = {"tStart": 3.5, "tEnd": known[-1] + 1.5, "pops": [{**p, "side": "AB"[i % 2]} for i, p in enumerate(p for p in pops if p["t"] in known)]}
        return flight.extend([clip], pops, frames, court_map(), CAM, SimpleNamespace(tail_sec=1.5))

    def test_goes_on_with_a_rally_that_was_cut_short(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        clips, n, added, _ = self.extend(hits, frames, hits[:2], hits)
        self.assertEqual([p["t"] for p in clips[0]["pops"]], hits)
        self.assertEqual([p["side"] for p in clips[0]["pops"]], list("ABABA"))
        self.assertEqual((n, added), (1, 3))
        self.assertAlmostEqual(clips[0]["tEnd"], hits[-1] + 1.5, 2)

    def test_finds_a_hit_nobody_heard(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        clips, _, _, _ = self.extend(hits, frames, hits[:2], [t for t in hits if t != hits[3]])
        ts = [p["t"] for p in clips[0]["pops"]]
        self.assertEqual(len(ts), 5)
        self.assertLess(abs(ts[3] - hits[3]), 0.15)  # as close as the scoring asks for

    def test_leaves_a_finished_rally_alone(self):
        hits, frames = self.rally(self.BACK_AND_FORTH[:2])  # the last ball is not hit back
        end = frames[-1]
        frames += [{"t": end["t"] + i / 60, "c": end["c"]} for i in range(1, 120)]
        clips, n, _, _ = self.extend(hits, frames, hits, hits + [hits[-1] + 0.9])
        self.assertEqual(([p["t"] for p in clips[0]["pops"]], n), (hits, 0))

    def test_drops_a_hit_after_the_ball_lay_at_the_net(self):
        hits, frames = self.rally(self.BACK_AND_FORTH[:2])
        t, spot = frames[-1]["t"], see(np.array([[9.0, 21.0, 0.1]]))[0]
        frames += [{"t": t + i / 60, "c": [[spot[0] + i * 0.3, spot[1], 6, .8]]} for i in range(1, 150)]
        late = hits[-1] + 2.4  # somebody picks it up and hits it back
        clips, n, _, cut = self.extend(hits, frames, hits + [late], hits + [late])
        self.assertEqual(([p["t"] for p in clips[0]["pops"]], n, cut), (hits, 0, 1))
        self.assertAlmostEqual(clips[0]["tEnd"], hits[-1] + 1.5, 2)

    def test_second_bounce_is_the_end(self):
        H = court_map()
        P = [shot((8, 2, 3), (1, 45, 14), 200)]
        b = int(np.argmax(P[0][:, 2] < 0.12))
        P = shot((8, 2, 3), (1, 45, 14), b + 90, b)
        b2 = b + 5 + int(np.argmax(P[b + 5:, 2] < 0.12))
        up = P[b2] + np.arange(1, 31)[:, None] * np.array([0, 8, 9]) / 60 - np.array([0, 0, 16.1]) * (np.arange(1, 31)[:, None] / 60) ** 2
        for ball, ends in ((P[:b2], False), (np.vstack([P[:b2 + 1], up]), True)):
            path = {i: (*p, True) for i, p in enumerate(see(ball))}
            self.assertEqual(flight.dead(path, 5.0, H, flight.bounces(path, 5.0, H), 5.0 + SOUND_LAG, 5.0 + len(ball) / 60 + SOUND_LAG), ends)

    def test_hidden_second_bounce_is_seen_from_the_flight(self):
        P = shot((8, 2, 3), (1, 45, 14), 300)
        b = int(np.argmax(P[:, 2] < 0.12))
        P = shot((8, 2, 3), (1, 45, 14), 300, b)
        b2 = b + 5 + int(np.argmax(P[b + 5:, 2] < 0))  # through the ground: the second bounce
        for n, ends in ((b2 + 3, False), (b2 + 12, False), (b2 + 45, True)):
            k = np.arange(1, b2 - 6)  # the ball is lost from sight before it comes down again
            f = flight.fit(k, see(P[k]), n, CAM)
            self.assertIsNotNone(f["bounce"])
            self.assertEqual(flight.twice(f), ends)

    def test_goes_on_past_one_hit_nobody_heard_or_saw(self):
        hits, frames = self.rally(self.BACK_AND_FORTH[:4])
        a, b = hits[1] - SOUND_LAG, hits[3] - SOUND_LAG
        frames = [f for f in frames if not a + 0.15 < f["t"] < b - 0.15]  # the ball is hidden around the third hit
        pops = [{"t": t, "db": -30.0, "rise": 20.0} for t in (*hits[:2], hits[3])]
        path = {round((f["t"] - 5) * 60): (*f["c"][0][:2], True) for f in frames}
        for sure, ends in ((0.96, hits[3]), (0.3, None)):  # the later sound looks like a far-side hit, or like nothing much
            rows = iter([[.02, .96, .02], [.02, .02, .96], [1 - sure, .01, sure - .01]])
            with mock.patch.object(flight, "chances", lambda m, r: np.array([next(rows)])), mock.patch.object(flight, "moments", lambda q, *_: q):
                got = flight.on(hits[:2], pops, path, 5.0, court_map(), CAM, {"sound": None, "silent": None}, hits[3] + 1, lambda a, b: False)
            self.assertEqual(got and got[-1][0], ends)

    def test_ball_in_play_carries_a_rally_on_past_flights_that_do_not_fit(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        path = {round((f["t"] - 5) * 60): (*f["c"][0][:2], True) for f in frames}
        pops = [{"t": t, "db": -30.0, "rise": 20.0} for t in hits]
        grid = np.arange(5.0, 9.0, 0.1)
        for until, ends in ((8.6, hits[4]), (6.5, None)):  # still in play well after the second hit, or not
            sure = np.where(grid < until, 1.0, -1.0)
            with mock.patch.object(flight.playing, "alive", lambda *a: (grid, sure)), mock.patch.object(flight, "fit", side_effect=np.linalg.LinAlgError):
                with mock.patch.object(flight, "chances", lambda m, r: np.array([[.3, .35, .35]])), mock.patch.object(flight, "moments", lambda q, *_: q):
                    got = flight.played_on(hits[:2], pops, path, 5.0, court_map(), CAM, {"sound": None, "silent": None}, {}, 9.0,
                                           lambda a, b: False, [], hits[1])
            self.assertEqual(got and got[-1][0], ends)

    def test_still_playing_check_reads_the_ball(self):
        _, frames = self.rally(self.BACK_AND_FORTH * 2)
        spot = frames[-1]["c"][0]
        frames += [{"t": frames[-1]["t"] + i / 60, "c": [spot]} for i in range(1, 400)]  # then it lies there
        path = {round((f["t"] - 5) * 60): (*f["c"][0][:2], True) for f in frames}
        ts, sure = flight.playing.alive(flight.playing.load_model(), path, 5.0, court_map(), 6.0, 99.0)
        last = 5 + 10 * 42 / 60
        self.assertGreater(sure[ts < last - 2].mean(), 0)
        self.assertLess(sure[ts > last + 2].mean(), -0.3)
        self.assertLess(abs(flight.playing.end(ts, sure) - last), 2)

    def test_puts_back_a_hit_between_two_of_one_side(self):
        far = [((8, 14, 3), (2, 18, 20), 72), ((9, 31, 3), (1, -18, 20), 72)]  # a soft shot over and one back
        hits, frames = self.rally([*far, self.BACK_AND_FORTH[2]])
        pops = [{"t": t, "db": -30.0, "rise": 20.0, "side": "A"} for t in (hits[0], hits[2])]
        clips, n = flight.between([{"pops": pops}], pops, frames, court_map(), CAM)
        self.assertEqual((n, [p["side"] for p in clips[0]["pops"]]), (1, ["A", "B", "A"]))
        self.assertLess(abs(clips[0]["pops"][1]["t"] - hits[1]), 0.2)
        hits, frames = self.rally([((8, 2, 3), (1, 30, 26), 96), self.BACK_AND_FORTH[1]])  # one lob: nobody hit it on the way
        pops = [{**p, "t": t} for p, t in zip(pops, hits)]
        self.assertEqual(flight.between([{"pops": pops}], pops, frames, court_map(), CAM)[1], 0)

    def test_repairs_hits_missed_or_taken_from_the_wrong_sound(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        pop = lambda t, side: {"t": t, "db": -30.0, "rise": 20.0, "side": side}
        whole = [pop(t, "AB"[i % 2]) for i, t in enumerate(hits)]
        fix = lambda g: flight.repair([{"pops": g}], g, frames, court_map(), CAM)
        clips, added, moved = fix(whole)  # nothing wrong: nothing changes
        self.assertEqual(([p["t"] for p in clips[0]["pops"]], added, moved), (hits, 0, 0))
        clips, added, _ = fix([whole[0], *whole[3:]])  # two hits in a row missing: the sides still take turns without them
        got = clips[0]["pops"]
        self.assertEqual((added, [p["side"] for p in got]), (2, list("ABABA")))
        self.assertLess(max(abs(p["t"] - t) for p, t in zip(got, hits)), 0.15)
        with mock.patch.object(flight, "BROKEN", 2.0):  # a sound while the ball was on its way (these flights are short)
            clips, _, moved = fix([*whole[:2], pop(hits[2] - 0.3, "A"), *whole[3:]])
        got = clips[0]["pops"]
        self.assertEqual((moved, [p["side"] for p in got]), (1, list("ABABA")))
        self.assertLess(abs(got[2]["t"] - hits[2]), 0.15)

    def test_chooses_all_hits_of_a_rally_that_does_not_add_up(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        pop = lambda t, side: {"t": t, "db": -30.0, "rise": 20.0, "side": side}
        whole = [pop(t, "AB"[i % 2]) for i, t in enumerate(hits)]
        model = flight.load_model()
        choose = lambda g, heard: flight.choose([{"pops": g}], heard, frames, court_map(), CAM, model)
        clips, added, out = choose(whole, whole)  # nothing wrong: nothing changes
        self.assertEqual(([p["t"] for p in clips[0]["pops"]], added, out), (hits, 0, 0))
        clips, added, _ = choose([whole[0], *whole[3:]], whole)  # two hits in a row were heard but not taken
        got = clips[0]["pops"]
        self.assertEqual((added, [p["side"] for p in got]), (2, list("ABABA")))
        self.assertEqual([p["t"] for p in got], hits)
        clips, _, _ = choose([{**p, "side": "A"} for p in whole], whole)  # the sides have to take turns
        self.assertEqual([p["side"] for p in clips[0]["pops"]], list("ABABA"))

    def test_marks_a_ball_that_was_out_before_the_last_hit(self):
        pops = [{"t": 5.0, "side": "A"}, {"t": 6.5, "side": "B"}]
        frames = [{"t": 4 + i / 60, "c": [[5, 5, 6, 0.9]]} for i in range(200)]
        path = ({k: (float(k), 300.0, True) for k in range(200)}, 4.0)
        def dead(seen, down, twice=False):
            clip = {"pops": pops}
            with mock.patch.object(flight, "ball_path", return_value=path), mock.patch.object(flight, "bounces", return_value=[(5.9, *seen)]), \
                    mock.patch.object(flight, "twice", return_value=twice), \
                    mock.patch.object(flight, "fit", return_value={"cost": 1.0, "bounce": down and (55, *down)}):
                flight.already_dead([clip], [5.0, 6.5], lambda a, b: frames, court_map(), CAM, {})
            return clip.get("obs", {}).get("dead")
        self.assertEqual(dead((8, 48), (8, 47)), {"miss": "long"})
        self.assertEqual(dead((22, 38), (21.5, 37)), {"miss": "wide_right"})
        self.assertIsNone(dead((8, 48), (8, 42)))  # the flight says it was in
        self.assertIsNone(dead((8, 45), None))  # too near the line to tell from the bounce alone
        self.assertEqual(dead((8, 30), (8, 30), True), {"miss": None})  # bounced twice

    def test_reads_only_the_video_it_needs(self):
        hits, frames = self.rally(self.BACK_AND_FORTH)
        heard = [f for f in frames if f["t"] < hits[1] + 0.8]  # nothing was read after the last sound's window
        asked = []

        def look(a, b):
            asked.append((a, b))
            return [f for f in frames if a <= f["t"] <= b]
        pops = [{"t": t, "db": -30.0, "rise": 20.0, "side": "AB"[i]} for i, t in enumerate(hits[:2])]
        clip = {"tStart": 3.5, "tEnd": hits[1] + 1.5, "pops": pops}
        rp = SimpleNamespace(tail_sec=1.5)
        self.assertEqual(flight.extend([clip], pops, heard, court_map(), CAM, rp)[1], 0)
        clips, n, _, _ = flight.extend([clip], pops, heard, court_map(), CAM, rp, None, look)
        self.assertEqual((n, len(clips[0]["pops"])), (1, 5))
        self.assertTrue(all(a >= heard[-1]["t"] for a, _ in asked))

    def test_check_of_each_moment(self):
        """The trained check loads and takes the inputs this code makes."""
        hits, frames = self.rally(self.BACK_AND_FORTH)
        pops = [{"t": t, "db": -30.0, "rise": 20.0} for t in hits]
        model = flight.load_model()
        path, t0 = flight.ball_path(frames, court_map(), hits, 0, 99)
        S, V = flight.inputs(pops, path, t0, court_map())
        for name, rows in (("sound", S), ("silent", V)):
            used = max(node[0] for tree in model[name]["trees"] for node in tree)
            self.assertLess(used, len(rows[0]))
            P = flight.chances(model[name], rows)
            self.assertTrue(np.allclose(P.sum(1), 1, atol=0.01))


if __name__ == "__main__":
    unittest.main()
