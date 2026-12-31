"""Where a match's job and its helpers on other graphics cards meet: pieces of video to read, and the readings.
Used by pipeline/share.py. Each match has its own token, so matches processed side by side never mix."""
import os
import pickle
import queue
import sys
import time
import zlib

for _p in filter(None, os.environ.get("PBS_DESK_PATHS", "").split(os.pathsep)):  # where the job's own process found
    if _p not in sys.path:                                                      # Modal's library: this may be a child of it
        sys.path.append(_p)

PART = 900_000  # Modal takes at most 1 MiB in one go


class Desk:
    def __init__(self, token, q=None, state=None):
        if q is None:
            import modal
            q = modal.Queue.from_name("pickleball-desk", create_if_missing=True)
            state = modal.Dict.from_name("pickleball-desk-jobs", create_if_missing=True)
        self.q, self.state, self.token, self.parts = q, state, token, {}
        self.todo, self.back = f"{token}-todo", f"{token}-back"

    def _get(self, n, wait, partition):
        if not wait:
            return self.q.get_many(n, block=False, partition=partition) or []
        try:
            return self.q.get_many(n, timeout=wait, partition=partition) or []
        except queue.Empty:
            return []

    # the match's job
    def job(self, job):
        self.state[self.token] = job

    def put(self, pieces):
        self.q.put_many(pieces, timeout=30, partition=self.todo)

    def results(self, wait):
        """[(piece number, its readings, or None if the helper failed), ...] that came in; waits up to wait seconds for one."""
        out = []
        for k, i, n, data in self._get(3, wait, self.back):
            if data is None:
                out.append((k, None))
                continue
            have = self.parts.setdefault(k, {})
            have[i] = data
            if len(have) == n:
                out.append((k, pickle.loads(zlib.decompress(b"".join(have[j] for j in range(n))))))
                del self.parts[k]
        return out

    def close(self):
        """No more pieces: the helpers stop."""
        self.state[self.token] = "closed"
        self.q.clear(partition=self.todo)

    # both
    def take(self, wait=0):
        """The next piece nobody has taken yet, or None."""
        got = self._get(1, wait, self.todo)
        return got[0] if got else None

    # the helpers
    def wait_job(self, wait):
        end = time.time() + wait
        while time.time() < end:
            job = self.state.get(self.token)
            if job is not None:
                return None if job == "closed" else job
            time.sleep(2)
        return None

    def closed(self):
        return self.state.get(self.token) == "closed"

    def give(self, k, readings):
        if readings is None:
            self.q.put((k, 0, 1, None), partition=self.back)
            return
        data = zlib.compress(pickle.dumps(readings))
        parts = [data[a:a + PART] for a in range(0, len(data), PART)]
        for i, p in enumerate(parts):
            self.q.put((k, i, len(parts), p), partition=self.back)

    # when the job is over
    def clear(self):
        self.q.clear(partition=self.todo)
        self.q.clear(partition=self.back)
        self.state.pop(self.token, None)
