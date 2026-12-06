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

    def submit(self, model, *args):
        output = Future()
        self.jobs.append((args, output))
        return output


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker()
        self.now = 10.0
        self.policy = LuminePolicy(self, self.worker, lambda: self.now)

    def decide(self, *_):
        raise AssertionError("The worker fixture must resolve requests explicitly.")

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
