"""The ball in one video, for every step that needs it: the ball net runs at most once on any frame.

    ball = BallReader(video, weights, y0)
    ball.read(windows, every=3)   # optional: one pass through the video, reading these stretches and every 3rd frame
    ball.window(a, b)             # every frame between a and b seconds, exactly as infer.run() gives them
    ball.every(3)                 # the best spot on every 3rd frame of the whole video

A step asks for the stretch it wants and gets that and nothing else, whatever other steps have read. Frames already
read come from memory, and only the missing ones go to the net, so a new step costs only the frames nobody read yet.
"""
import bisect
import time

import cv2

from ballnet.infer import Detector, frames, run


class BallReader:
    def __init__(self, video, weights, y0, log=print):
        self.video, self.weights, self.y0, self.log = video, weights, y0, log
        cap = cv2.VideoCapture(video)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
        cap.release()
        self._det = None
        self.times = None   # each frame's time, once the video has been read through
        self.ordered = True
        self.steady = True  # frames evenly spaced: the frame a seek lands on can be worked out
        self.spots = {}     # frame number -> (candidates, best), see infer.Detector
        self.net_frames = self.reused = 0
        self.seconds = 0.0

    @property
    def det(self):
        if self._det is None:
            self._det = Detector(self.weights, self.y0)
        return self._det

    def read(self, windows=(), every=0):
        """One pass through the whole video: the net on every frame inside the windows and on every every-th frame.
        Skipped when all of them were read already (see pipeline/share.py)."""
        if self.times is not None and self.wanted(windows, every) <= self.spots.keys():
            return
        inside = self._inside(windows)
        self.know(self._run(None, None, lambda c, t: bool(every and c % every == 0) or inside(t)))

    def _inside(self, windows):
        """A test for the times read() reads for these windows."""
        # One frame early at each start, since the frame a seek lands on is only sure once all the times are known.
        ws, joined = sorted((a - 1.5 / self.fps, b) for a, b in windows), []
        for a, b in ws:
            if joined and a <= joined[-1][1]:
                joined[-1][1] = max(joined[-1][1], b)
            else:
                joined.append([a, b])
        starts = [a for a, _ in joined]

        def inside(t):
            k = bisect.bisect_right(starts, t) - 1
            return k >= 0 and t <= joined[k][1]
        return inside

    def wanted(self, windows, every=0):
        """The numbers of the frames read(windows, every) reads, once the times are known."""
        inside = self._inside(windows)
        return {c for c in range(1, len(self.times) - 1) if (every and c % every == 0) or inside(self.times[c])}

    def know(self, times):
        """Take these as the times of the video's frames."""
        self.times = times
        self.ordered = all(x < y for x, y in zip(times, times[1:]))
        self.steady = self.ordered and all(abs(t - i / self.fps) < 0.4 / self.fps for i, t in enumerate(times))

    def forget(self):
        self.times, self.ordered, self.steady, self.spots = None, True, True, {}

    def piece(self, first, last, centres, look=None):
        """Decode frames first..last and put the net on these centres. look(i, picture) sees every whole frame.
        Returns (the frames' times, {centre: spots}); the video must have exactly the frames that are expected."""
        times = self._run(first, last, lambda c, t: c in centres, look)
        if times != self.times[first:last + 1]:
            raise RuntimeError(f"the video has other frames between {self.times[first]} and {self.times[last]} s than its index says")
        return times, {c: self.spots[c] for c in centres}

    def add(self, spots, seconds):
        """Readings made elsewhere."""
        new = {c: s for c, s in spots.items() if c not in self.spots}
        self.spots.update(new)
        if new:
            self.net_frames += len(new)
            self.seconds += seconds

    def window(self, a, b):
        """[{'t', 'c': [[x, y, 6, score], ...]}, ...] for every frame between a and b that has both its neighbours there."""
        if self.times is None or not self.ordered:  # not read through yet, or broken time stamps: read just this stretch
            return run(self.video, a, b, self.weights, None, y0=self.y0)
        lo, hi = self._landing(a) + 1, bisect.bisect_right(self.times, b) - 1  # centres lo .. hi - 1
        need = [c for c in range(lo, hi) if c not in self.spots]
        self.reused += max(0, hi - lo) - len(need)
        if need:
            first, last, missing = need[0] - 1, need[-1] + 1, set(need)
            self._run(first, last, lambda c, t: c in missing)
        return [{'t': self.times[c], 'c': [list(s) for s in self.spots[c][0]]} for c in range(lo, hi)]

    def every(self, n):
        """[[ms, [x, y, score x100]], ...] for every n-th frame (best spot only, [ms] when nothing scored)."""
        if self.times is None:
            self.read(every=n)
        cs = range(n, len(self.times) - 1, n)
        need = {c for c in cs if c not in self.spots}
        if need:
            self._run(None, None, lambda c, t: c in need)
        out = []
        for c in cs:
            best = self.spots[c][1]
            out.append([int(round(1000 * c / self.fps))] + ([[best[0], best[1], int(best[2] * 100)]] if best else []))
        return out

    def _landing(self, a):
        """The frame a seek to a seconds lands on, as infer.run() does it."""
        n = len(self.times)
        if self.steady:
            return min(max(0, int(a * self.fps + 0.5)), n)
        t = self._seek(a)
        return n if t is None else min(range(max(0, bisect.bisect_left(self.times, t) - 1), n), key=lambda i: abs(self.times[i] - t), default=n)

    def _seek(self, a):
        """The time of the frame a seek to a seconds really lands on (None past the end)."""
        cap = cv2.VideoCapture(self.video)
        cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
        t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 4) if cap.grab() else None
        cap.release()
        return t

    def _before(self, a):
        """Where to seek so that the frame at a seconds is still to come (seeks run late where frames are missing)."""
        for back in (0.1, 0.5, 2.0, 8.0):
            t = self._seek(a - back) if a > back else None
            if t is not None and t <= a + 1e-4:
                return a - back
        return None  # from the start

    def _run(self, first, last, want, look=None):
        """Decode frames first..last (None, None = the whole video) and put the net on the centres want() picks.
        Returns the times of the frames decoded."""
        t_start, pend, seen, n0 = time.time(), [], [], self.net_frames
        a, b = (None, None) if first is None else (self.times[first], self.times[last])
        if last is not None and last == len(self.times) - 1:
            b = float("inf")  # to the very end, so that a frame too many is noticed
        at = None if first is None else first / self.fps if self.steady else self._before(a)
        keep = []

        def flush():
            for (c, _), s in zip(pend, self.det.spots([st for _, st in pend]) if pend else []):
                self.spots[c] = s
            self.net_frames += len(pend)
            pend.clear()

        i = first or 0
        for t, f in frames(self.video, 0 if look else self.y0, at, None if first is None else lambda t, n: t > b + 1e-4):
            if first is not None and not seen:
                if t < a - 1e-4:
                    continue
                if t > a + 1e-4:
                    raise RuntimeError(f"asked for the frame at {a} s and got {t} s")
            seen.append(t)
            if look:
                look(i, f)
                f = f[self.y0:]
            keep = (keep + [self.det.upload(f)])[-3:]
            c = i - 1  # the stack centred on frame c is ready once frame c + 1 is in
            if len(keep) == 3 and c not in self.spots and want(c, seen[-2]):
                pend.append((c, keep))
                if len(pend) == self.det.batch:
                    flush()
            if first is None and i and i % 9000 == 0:
                self.log(f"  ball: {round(i / self.fps / 60, 1)} min of the video read in {round(time.time() - t_start)} s")
            i += 1
        flush()
        self.seconds += time.time() - t_start
        if first is None:
            self.log(f"  ball: whole video read in {round(time.time() - t_start)} s, the ball net on {self.net_frames - n0} of {len(seen)} frames")
        return seen
