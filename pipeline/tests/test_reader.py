"""The shared ball reader gives each step exactly what its own detector run gave it, and reads no frame twice."""
import os
import shutil
import subprocess
import tempfile
import unittest

try:
    import cv2  # noqa: F401
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch and shutil.which("ffmpeg"), "needs torch, OpenCV and ffmpeg")
class Reader(unittest.TestCase):
    FPS, N = 60, 200

    @classmethod
    def setUpClass(cls):
        from ballnet.model import BallNet
        cls.dir = tempfile.mkdtemp()
        cls.weights = os.path.join(cls.dir, "net.pt")
        torch.manual_seed(3)
        torch.save(BallNet().state_dict(), cls.weights)
        cls.video = os.path.join(cls.dir, "v.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s=96x72:r={cls.FPS}:d={cls.N / cls.FPS}",
                        "-c:v", "libx264", "-g", "50", "-pix_fmt", "yuv420p", cls.video], check=True)
        # the same with frames missing, as a phone that drops frames records it
        cls.uneven = os.path.join(cls.dir, "u.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", cls.video, "-vf", "select='not(between(n,60,64)+between(n,110,130))'",
                        "-fps_mode", "passthrough", "-c:v", "libx264", "-g", "50", cls.uneven], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def check(self, video):
        from ballnet.infer import run
        from ballnet.reader import BallReader
        first = [(-0.2, 0.4), (0.913, 1.3), (1.9, 2.35)]
        later = [(0.5, 0.8), (1.2, 1.7), (1.8, 2.3), (1.95, 2.2), (2.9, 5.0), (4.5, 5.0)]
        b = BallReader(video, self.weights, 20, log=lambda m: None)
        b.read(first, every=3)
        for w in first + later + later:
            self.assertEqual(b.window(*w), run(video, *w, self.weights, None, y0=20), w)
        self.assertEqual(b.net_frames, len(b.spots))  # nothing was read twice
        # every 3rd frame, against the whole video in one stretch
        whole = {f["t"]: f["c"] for f in run(video, 0, 99, self.weights, None, y0=20)}
        every = b.every(3)
        self.assertEqual(len(every), len(range(3, len(b.times) - 1, 3)))
        self.assertTrue(any(len(e) > 1 for e in every))
        for k, e in enumerate(every):
            c = whole[b.times[3 * (k + 1)]]
            self.assertEqual(len(e) > 1, bool(c))
            if c:
                self.assertAlmostEqual(e[1][2] / 100, c[0][3], delta=0.0106)
        return b

    def test_same_as_separate_runs(self):
        self.assertTrue(self.check(self.video).steady)

    def test_same_with_dropped_frames(self):
        self.assertFalse(self.check(self.uneven).steady)

    def test_what_others_read_stays_out(self):
        """A step gets its own stretch only: frames read for another step never show up in it."""
        from ballnet.reader import BallReader
        b = BallReader(self.video, self.weights, 20, log=lambda m: None)
        b.read([(1.0, 1.5)], every=3)
        w = b.window(1.0, 1.5)
        self.assertTrue(all(1.0 <= f["t"] <= 1.5 for f in w))
        w[0]["c"].append("changed by a step")
        self.assertNotIn("changed by a step", b.window(1.0, 1.5)[0]["c"])

    def test_error_in_the_video_thread_reaches_the_caller(self):
        from ballnet.infer import frames
        with self.assertRaises(ZeroDivisionError):
            list(frames(self.video, 0, None, lambda t, n: 1 / 0))


if __name__ == "__main__":
    unittest.main()
