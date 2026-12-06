from concurrent.futures import Future
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "remote-control"))
from sdk import Controls

from policy_lumine import LuminePolicy, loopback_url

CAPABILITIES = {"keyDown", "keyUp", "releaseAll", "moveTo", "mouseMove", "mouseDown", "mouseUp"}
UP = [((0, 0, 0), ["up"])] + [((0, 0, 0), [])] * 5


class Worker:
    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        output = Future()
        self.jobs.append((args, output, function.__name__))
        return output


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker()
        self.encoder = Worker()
        self.now = 10.0
        self.policy = LuminePolicy(self, self.worker, lambda: self.now, self.encoder)

    def decide(self, *_):
        raise AssertionError("The worker fixture must resolve requests explicitly.")

    def infer(self, *_):
        raise AssertionError("The worker fixture must resolve requests explicitly.")

    def prepare(self, *_):
        raise AssertionError("The encoder fixture must resolve encodes explicitly.")

    def tick(self, frame, received_at, context="first", instruction=""):
        controls = Controls(CAPABILITIES, instruction,
                            observation=(context, frame, received_at))
        self.policy.decide(frame, controls)
        return controls

    def test_action_ticks_reuse_the_frame_without_repeating_model_requests(self):
        self.tick(1, 10)
        self.worker.jobs[0][1].set_result(("", UP, 1, 2))
        self.now = 10.11
        first = self.tick(1, 10)
        self.assertEqual(first.actions, [{"type": "keyDown", "key": "ArrowUp"}])
        self.assertEqual(len(self.worker.jobs), 1)
        self.now = 10.15
        second = self.tick(2, 10.14)
        self.assertEqual(second.actions, [{"type": "keyUp", "key": "ArrowUp"}])
        self.assertEqual(len(self.worker.jobs), 2)
        self.assertEqual(self.worker.jobs[1][0], (2, "", False))

    def test_late_reply_from_retired_context_cannot_emit_inputs_or_text(self):
        self.tick(1, 10)
        self.now = 10.05
        self.tick(2, 10.04, "second", "Cross a different lane.")
        self.assertEqual(len(self.worker.jobs), 1)
        self.worker.jobs[0][1].set_result(("old thought", UP, 1, 2))
        self.now = 10.10
        current = self.tick(2, 10.04, "second", "Cross a different lane.")
        self.assertEqual(current.actions, [])
        self.assertEqual(current.texts, [])
        self.assertEqual(self.worker.jobs[1][0], (2, "Cross a different lane.", True))

    def test_next_frame_is_encoded_while_sash_runs_and_skips_the_encode(self):
        self.tick(1, 10)
        self.worker.jobs[0][1].set_result(("", UP, 15, 100))
        self.now = 10.11
        first = self.tick(2, 10.10)
        self.assertEqual(first.decisions, [dict(observed_at=10, model_ms=100.0, stages=dict(encode_ms=15.0, wait_ms=0.0))])
        self.assertEqual(self.worker.jobs[1][2], "decide", "no encoded frame yet: the worker encodes")
        self.now = 10.20
        self.tick(3, 10.19)
        self.assertEqual(self.encoder.jobs, [], "too early: the batch runs until 10.31")
        self.now = 10.27
        self.tick(4, 10.26)
        self.assertEqual([(job[0], job[2]) for job in self.encoder.jobs], [((4,), "prepare")])
        self.now = 10.28
        self.tick(4, 10.26)
        self.assertEqual(len(self.encoder.jobs), 1, "one encode at a time, never the same frame twice")
        self.encoder.jobs[0][1].set_result(("data:4", 12))
        self.worker.jobs[1][1].set_result(("", UP, 15, 100))
        self.now = 10.32
        second = self.tick(5, 10.29)
        self.assertEqual(second.decisions[0]["stages"], dict(encode_ms=15.0, wait_ms=0.0))
        self.assertEqual((self.worker.jobs[2][0], self.worker.jobs[2][2]), (("data:4", "", False), "infer"))
        self.worker.jobs[2][1].set_result(("", UP, 90))
        self.now = 10.45
        self.tick(5, 10.29)
        self.now = 10.53
        third = self.tick(6, 10.52)
        self.assertEqual(third.decisions[0]["model_ms"], 90.0)
        self.assertEqual(third.decisions[0]["stages"]["encode_ms"], 0)
        self.assertAlmostEqual(third.decisions[0]["stages"]["wait_ms"], 80, places=3)

    def test_stale_encoded_frame_falls_back_to_the_newest_frame(self):
        self.policy.context = "first"
        self.policy.encoded = dict(context="first", frame_id=3, received_at=10.0, data_url="data:3")
        self.policy.encode_ms = 10
        self.now = 10.2
        self.tick(6, 10.19)
        self.assertEqual((self.worker.jobs[0][0], self.worker.jobs[0][2]), ((6, "", True), "decide"))
        self.assertIsNone(self.policy.encoded)

    def test_pointer_follows_negotiated_capabilities(self):
        absolute = Controls(["moveTo"])
        self.policy.apply(absolute, (192, 108, 0), [])
        self.assertEqual(absolute.actions, [{"type": "moveTo", "x": .6, "y": .6}])
        relative = Controls(["mouseMove"])
        self.policy.apply(relative, (192, 108, 0), [])
        self.assertEqual(relative.actions, [{"type": "mouseMove", "dx": 100.0, "dy": 100.0}])

    def test_sash_http_stays_on_the_gpu_hosts_loopback(self):
        self.assertEqual(loopback_url("http://127.0.0.1:18001/"), "http://127.0.0.1:18001")
        for url in ("http://example.com:18001", "http://127.0.0.1:18001/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                loopback_url(url)


if __name__ == "__main__":
    unittest.main()
