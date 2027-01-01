"""Read one video on several graphics cards: the slow reading (the ball net and the players) is cut into pieces.

The job that processes a match posts the pieces on a "desk". Helpers on other cards take pieces from it, and so does
the job itself, so the reading is never slower than on one card: a helper that comes late does less, and a piece that a
helper never brings back is read here. Everything after the reading runs in the job as before, on the same readings.

A piece is a run of frames. Whoever reads it finds the frames by their times and sends those times back, and they must
be exactly the ones expected. Anything unexpected stops the sharing, and the job reads the video by itself as before.

The desk is modal_app/desk.py (see open_desk). In Colab there is none, and nothing here runs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

PIECE = 30.0     # seconds of video in a piece
SMALL = 240      # frames of the ball net in a piece of the second round
PATIENCE = 60.0  # seconds without any piece coming back before the job reads a missing one itself (more if pieces take long)
LINGER = 180.0   # seconds a helper waits for more pieces


def open_desk(log=print):
    """The desk to share pieces on, or None when this job has no helpers."""
    if not os.environ.get("PBS_DESK"):
        return None
    try:
        from modal_app.desk import Desk
        return Desk(os.environ["PBS_DESK"])
    except Exception as e:
        log(f"  no help from other graphics cards ({type(e).__name__}: {e})")
        return None


def frame_times(video: str) -> list[float]:
    """Each frame's time from the file's index, as OpenCV gives it when it decodes the frame. Takes seconds."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags:stream=start_pts,time_base",
                          "-of", "json", video], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    a, b = map(int, s["time_base"].split("/"))
    pts = sorted(int(p["pts"]) for p in d["packets"] if "D" not in p.get("flags", ""))
    return [round((p - s["start_pts"]) * (a / b) * 1000 / 1000, 4) for p in pts]


def card() -> str:
    import torch
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "no graphics card"


class Reader:
    """Reads pieces: used by the job and by each helper."""

    def __init__(self, ball, va):
        self.ball, self.va = ball, va

    def read(self, piece: dict) -> dict:
        from .serve import reading
        from .sight import formation
        t0, poses, want = time.time(), {}, set(piece["poses"])

        def look(i, frame):
            if i in want:
                poses[i] = reading(self.va, frame)
        first = max(0, piece["first"] - 1)
        times, spots = self.ball.piece(first, min(piece["last"] + 1, len(self.ball.times) - 1), set(piece["ball"]), look if want else None)
        if len(poses) != len(want) or len(spots) != len(piece["ball"]):
            raise RuntimeError(f"piece {piece['k']}: {len(spots)} of {len(piece['ball'])} ball frames, {len(poses)} of {len(want)} player frames")
        return {"k": piece["k"], "first": first, "times": times, "spots": spots, "poses": poses,
                "formations": {t: formation(self.va.slots_at(t)) for t in piece["formations"]}, "sec": time.time() - t0, "card": card()}


class Share:
    def __init__(self, desk, ball, va, log=print):
        self.desk, self.ball, self.va, self.log = desk, ball, va, log
        self.reader, self.k = Reader(ball, va), 0

    def _desk(self, name, *a, default=None):
        """Call the desk. If it can't be reached, go on without it."""
        if self.desk is None:
            return default
        try:
            return getattr(self.desk, name)(*a)
        except Exception as e:
            self.log(f"  lost touch with the other graphics cards ({type(e).__name__}: {e}); reading the rest here")
            self.desk = None
            return default

    def everything(self, windows, every: int, pose_frames, formation_times, meanwhile=None) -> bool:
        """The whole video: the ball on the frames BallReader.read(windows, every) would read, the players on
        pose_frames, and the serve formation at formation_times. The readings go into ball and va, where the steps look
        first. False (and nothing kept) when the video can't be shared."""
        ball, va = self.ball, self.va
        try:
            times = frame_times(ball.video)
            if len(times) < 3 or any(x >= y for x, y in zip(times, times[1:])):
                raise RuntimeError("its frames have no clear order")
            ball.know(times)
            n, size = len(times), max(2, round(PIECE * ball.fps))
            cuts = list(range(0, n, size)) + [n]
            if len(cuts) > 2 and cuts[-1] - cuts[-2] < size / 2:
                del cuts[-2]
            wanted, poses = sorted(ball.wanted(windows, every)), sorted(i for i in pose_frames if i < n)
            of = lambda t: min(n - 1, max(0, int(t * ball.fps + 0.5)))  # roughly the frame, only to spread the work
            pieces = [{"first": a, "last": b - 1, "ball": [c for c in wanted if a <= c < b], "poses": [i for i in poses if a <= i < b],
                       "formations": [t for t in formation_times if a <= of(t) < b]} for a, b in zip(cuts, cuts[1:])]
            va.poses, va.formations, va.frames = {}, {}, n
            self._desk("job", {"H": va.H, "y0": ball.y0, "frames": n})
            self._run(pieces[-1:] + pieces[:-1], meanwhile)  # the end first: there the index and the video differ if they do
            return True
        except Exception as e:
            self.log(f"  can't share this video between graphics cards ({type(e).__name__}: {e}); reading it here alone")
            self.close()
            ball.forget()
            va.poses, va.formations, va.frames = {}, {}, None
            return False

    def windows(self, ws) -> None:
        """Every frame of these stretches, for a step that is about to ask for them one after another."""
        if self.desk is None or self.ball.times is None:
            return
        try:
            need, pieces = sorted(self.ball.wanted(ws, 0) - self.ball.spots.keys()), []
            for c in need:
                if pieces and c - pieces[-1][-1] <= 60 and len(pieces[-1]) < SMALL:
                    pieces[-1].append(c)
                else:
                    pieces.append([c])
            self._run([{"first": p[0], "last": p[-1], "ball": p, "poses": [], "formations": []} for p in pieces])
        except Exception as e:  # what is missing is read when it is asked for
            self.log(f"  reading ahead failed ({type(e).__name__}: {e})")

    def _run(self, pieces, meanwhile=None):
        left, mine, helped, cards, t0 = {}, [], 0, {}, time.time()
        for p in pieces:
            self.k += 1
            left[self.k] = {**p, "k": self.k}
        total, longest, last = len(left), 0.0, time.time()
        self._desk("put", list(left.values()))

        def accept(r):
            nonlocal longest
            if left.pop(r["k"], None) is None:
                return 0
            a = r["first"]
            if r["times"] != self.ball.times[a:a + len(r["times"])]:
                raise RuntimeError("a piece came back with other frames than asked for")
            self.ball.add(r["spots"], r["sec"])
            self.va.poses.update(r["poses"])
            self.va.formations.update(r["formations"])
            longest = max(longest, r["sec"])
            cards[r["card"]] = cards.get(r["card"], 0) + 1
            return 1

        while left:
            if meanwhile and meanwhile[0]():
                meanwhile[1]()
                meanwhile = None
            wait = 0
            piece = self._desk("take")
            if piece is not None and piece["k"] not in left:
                continue
            if piece is None and mine:
                piece = left.get(mine.pop())
            elif piece is None and self.desk is None:
                piece = next(iter(left.values()))
            elif piece is None:
                wait = 3
            if piece is not None:
                accept(self.reader.read(piece))
                last = time.time()
            for k, r in self._desk("results", wait, default=[]):
                if r is None:  # that helper couldn't read it
                    mine.append(k)
                else:
                    helped += accept(r)
                last = time.time()
            if left and piece is None and not mine and time.time() - last > max(PATIENCE, 3 * longest):
                mine.append(next(iter(left)))
                last = time.time()
        self.log(f"  read {total} pieces of the video in {round(time.time() - t0)} s, {helped} of them on other graphics cards ({cards})")

    def close(self):
        self._desk("close")
        self.desk = None


def help_out(desk, video: str, weights: str, log=print, wait: float = 900.0) -> int:
    """A helper's whole job: wait for the match's job to post what is needed, then read pieces until there are no more."""
    job = desk.wait_job(wait)
    if not job:
        log("Nothing to help with.")
        return 0
    from ballnet.reader import BallReader
    from .vision import VideoAnalyzer
    ball, va = BallReader(video, weights, job["y0"], log=log), VideoAnalyzer(video)
    va.H = job["H"]
    ball.know(frame_times(video))
    if len(ball.times) != job["frames"]:
        raise RuntimeError(f"this copy of the video has {len(ball.times)} frames, not {job['frames']}")
    reader, n, idle = Reader(ball, va), 0, time.time()
    while time.time() - idle < LINGER:
        piece = desk.take(5)
        if piece is None:
            if desk.closed():
                break
            continue
        try:
            desk.give(piece["k"], reader.read(piece))
            n += 1
        except Exception:  # the job reads it itself; this card may be broken, so it takes no more
            desk.give(piece["k"], None)
            raise
        ball.spots.clear()
        idle = time.time()
    log(f"Helped with {n} pieces.")
    return n
