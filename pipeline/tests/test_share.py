"""A video read in pieces, with or without helpers on other graphics cards, gives exactly what one card reads by itself."""
import os
import queue
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from pipeline.tests import test_reader

torch = test_reader.torch


class Queue:
    """modal.Queue in memory."""

    def __init__(self):
        self.p, self.lock = {}, threading.Condition()

    def put_many(self, vs, timeout=None, partition=None):
        with self.lock:
            self.p.setdefault(partition, []).extend(vs)
            self.lock.notify_all()

    def put(self, v, partition=None):
        self.put_many([v], partition=partition)

    def get_many(self, n, block=True, timeout=None, partition=None):
        with self.lock:
            if block and not self.lock.wait_for(lambda: self.p.get(partition), timeout):
                raise queue.Empty
            q = self.p.get(partition, [])
            out, q[:] = q[:n], q[n:]
            return out

    def clear(self, partition=None):
        with self.lock:
            self.p.pop(partition, None)


class Analyzer:
    """Players made up from the picture itself, so that a wrong frame shows."""

    def __init__(self, video, *a, **k):
        import cv2
        self.video_path, self.H, self.cv2, self.cap = video, np.eye(3), cv2, cv2.VideoCapture(video)

    def people(self, f):
        v = f[::9, ::7].astype(float)
        kp = np.stack([v[:4].mean(2).ravel()[:17], v[2:6].mean(2).ravel()[:17], np.ones(17)], 1)
        ys = 5 + v[0, :4].mean(1) / 26, 30 + v[5, :4].mean(1) / 26
        return [{"court": {"x": 4.0 + 12 * (i % 2), "y": float(ys[i // 2][i])}, "height": 20.0 + float(v[i].mean()), "kp": kp + i, "box": [0, 0, 1, 1]} for i in range(4)]

    def slots_at(self, t):
        from pipeline.vision import split_teams_court
        self.cap.set(self.cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, f = self.cap.read()
        return split_teams_court(self.people(f)) if ok else {}


@unittest.skipUnless(torch and shutil.which("ffmpeg"), "needs torch, OpenCV and ffmpeg")
class Shared(unittest.TestCase):
    EVERY = 3
    LATER = [(1.5, 2.0), (2.5, 2.9)]

    @classmethod
    def setUpClass(cls):
        test_reader.Reader.setUpClass.__func__(cls)
        cls.alone = {v: cls.read(v) for v in (cls.video, cls.uneven)}

    FPS, N = test_reader.Reader.FPS, test_reader.Reader.N

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    @classmethod
    def read(cls, video, desk=None, **patches):
        """What the steps after the reading see."""
        from ballnet.reader import BallReader
        from pipeline import run, serve, share, sight
        cls.log, watched = [], []
        pops = [{"t": t} for t in (0.02, 0.4, 0.9, 1.33, 2.2, 3.1)]
        va, ball, shared = Analyzer(video), None, None
        with mock.patch.object(run, "log", lambda m, fh=None: cls.log.append(m)), mock.patch.multiple(share, PIECE=0.4, PATIENCE=1.0, **patches), \
                mock.patch("pipeline.sight.top_cut", lambda H: 20):
            if desk:
                ball, shared = run.read_together(desk, va, video, cls.weights, pops, lambda: True, lambda: watched.append(1), None)
            cls.shared = shared
            ball = ball or BallReader(video, cls.weights, 20, log=lambda m: None)
            frames = sight.annotate(pops, va, ball, cls.EVERY, log=lambda m: None)
            before = ball.net_frames
            serve.pose_at_sounds(video, va, pops)
            from pipeline.timeline import pose_scan
            scan, every = pose_scan(video, va), ball.every(3)
            if shared:
                shared.windows(cls.LATER)
                shared.close()
                n = ball.net_frames
            later = [ball.window(*w) for w in cls.LATER]
        if shared:
            assert n == ball.net_frames, "windows() left frames to read"
            assert watched == [1]
            assert before == len({c for c in ball.wanted(sight.sound_windows(pops), 3)})
        return {"pops": pops, "frames": frames, "scan": scan, "every": every, "times": ball.times, "later": later}

    def together(self, video, helpers=2, helper=None, desk=None, **patches):
        from modal_app.desk import Desk
        from pipeline import share
        from ballnet.reader import BallReader
        q, state, read_piece = Queue(), {}, BallReader.piece

        def piece(ball, *a, **k):  # not so fast that the helpers get no turn
            time.sleep(0.2 if helpers else 0)
            return read_piece(ball, *a, **k)
        help_out = helper or (lambda d: share.help_out(d, video, self.weights, log=lambda m: None, wait=20))
        with mock.patch("pipeline.vision.VideoAnalyzer", Analyzer), mock.patch.object(BallReader, "piece", piece):
            ts = [threading.Thread(target=help_out, args=(Desk("a", q, state),), daemon=True) for _ in range(helpers)]
            for t in ts:
                t.start()
            got = self.read(video, desk or Desk("a", q, state), **patches)
            for t in ts:
                t.join(20)
        self.assertEqual(got, self.alone[video])
        return "\n".join(self.log)

    def test_with_helpers(self):
        for video in (self.video, self.uneven):
            log = self.together(video)
            self.assertRegex(log, r"read \d+ pieces of the video in \d+ s, [1-9]\d* of them on other")
            self.assertIsNotNone(self.shared)

    def test_nobody_comes(self):
        self.assertIn(" 0 of them on other", self.together(self.video, helpers=0))

    def test_helper_that_vanishes(self):
        gone = []

        def vanish(desk):
            desk.wait_job(20)
            gone.append(desk.take(5))
        self.together(self.video, helpers=1, helper=vanish)
        self.assertTrue(gone[0])

    def test_helper_that_fails(self):
        failed = []

        def fail(desk):
            desk.wait_job(20)
            failed.append(desk.take(5)["k"])
            desk.give(failed[0], None)
        self.together(self.video, helpers=1, helper=fail)
        self.assertTrue(failed)

    def test_desk_that_breaks(self):
        from modal_app.desk import Desk

        class Broken(Desk):
            def results(self, wait):
                raise OSError("gone")
        self.assertIn("lost touch", self.together(self.video, helpers=0, desk=Broken("a", Queue(), {})))

    def test_index_unlike_the_video(self):
        """Falls back to reading alone, whatever is wrong with the times in the file's index."""
        from pipeline.share import frame_times
        for wrong in (lambda t: t[:-1], lambda t: t + [t[-1] + 0.02], lambda t: t[:50] + [t[50] + 0.004] + t[51:], lambda t: t[:50] + t[51:]):
            log = self.together(self.video, helpers=0, frame_times=lambda v: wrong(frame_times(v)))
            self.assertIn("can't share this video", log)
            self.assertIsNone(self.shared)

    def test_index_times_are_the_decoded_times(self):
        from pipeline.share import frame_times
        for v in (self.video, self.uneven):
            self.assertEqual(frame_times(v), self.alone[v]["times"])


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(__file__), "../../modal_app/desk.py")), "no Modal code")
class DeskParts(unittest.TestCase):
    def test_big_readings_travel_in_parts(self):
        from modal_app import desk
        q, s = Queue(), {}
        d = desk.Desk("a", q, s)
        r = {"spots": {i: ([[1.5, i, 6, 0.3]], (1, 2, 0.3000001)) for i in range(500)}}
        with mock.patch.object(desk, "PART", 500):
            d.give(4, r)
            d.give(5, None)
        got = []
        while len(got) < 2:
            got += d.results(1)
        self.assertEqual(got, [(4, r), (5, None)])
        self.assertEqual(d.results(0), [])
