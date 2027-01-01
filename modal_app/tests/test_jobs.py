"""Which jobs get started for what is waiting on Drive: python -m unittest modal_app.tests.test_jobs"""
import unittest
from unittest import mock

try:
    from modal_app import app
except ImportError:
    app = None


class State(dict):
    def put(self, k, v, skip_if_exists=False):
        if skip_if_exists and k in self:
            return False
        self[k] = v
        return True


@unittest.skipUnless(app, "needs modal")
class Jobs(unittest.TestCase):
    def setUp(self):
        self.state, self.jobs = State(), []
        for p in (mock.patch.object(app, "state", self.state),
                  mock.patch.object(app, "process", mock.Mock(spawn=lambda token, extra, mid, lead: self.jobs.append((mid, lead)) or token))):
            p.start()
            self.addCleanup(p.stop)

    def start(self, matches, rescores=()):
        self.jobs.clear()
        app._start([({"id": m}, "v.mov") for m in matches], [(r, {}) for r in rescores])
        return list(self.jobs)

    def test_one_job_per_match_and_one_does_the_shared_work(self):
        self.assertEqual(self.start(["M1", "M2", "M3"], ["M9"]), [("M1", True), ("M2", False), ("M3", False)])
        self.assertEqual(self.start(["M1", "M2", "M3"], ["M9"]), [])  # the next check, while they run
        self.assertEqual(self.start(["M1", "M4"]), [("M4", False)])   # a new match doesn't wait for the others

    def test_shared_work_alone(self):
        self.assertEqual(self.start([], ["M9"]), [("", True)])
        self.assertEqual(self.start([], ["M9"]), [])

    def test_match_being_processed_is_not_rescored(self):
        self.start(["M1"])
        self.state.pop("running")
        self.assertEqual(self.start(["M1"], ["M1"]), [])

    def test_dead_job(self):
        self.start(["M1"])
        for k in self.state:
            self.state[k]["t"] -= app.STALE + 1
        self.assertEqual(self.start(["M1"]), [("M1", True)])

    def test_release_only_your_own(self):
        self.start(["M1"])
        app._release("match:M1", "someone else")
        self.assertIn("match:M1", self.state)
        app._release("match:M1", self.state["match:M1"]["id"])
        self.assertNotIn("match:M1", self.state)

    def test_nothing_starts_twice_when_modal_refuses(self):
        def no(*a):
            raise OSError
        with mock.patch.object(app, "process", mock.Mock(spawn=no)):
            self.assertRaises(OSError, self.start, ["M1"])
        self.assertEqual(self.start(["M1"]), [("M1", True)])


if __name__ == "__main__":
    unittest.main()
