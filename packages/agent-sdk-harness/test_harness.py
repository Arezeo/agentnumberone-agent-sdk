"""The answer lines, the harness client over real HTTP (loopback), and the policy. No model."""
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer import format_line, parse, parse_line  # noqa: E402
from client import Harness  # noqa: E402
from policy_harness import HarnessPolicy  # noqa: E402


class AnswerTest(unittest.TestCase):
    def test_lines(self):
        answer = parse("thought: car ahead\nkeys: w, shift\nbuttons: LMB\nmove: +40 -12\nscroll: -120\nsay: hi\n")
        kinds = [line.kind for line in answer.lines]
        self.assertEqual(kinds, ["thought", "keys", "buttons", "move", "scroll", "say"])
        self.assertEqual(answer.thought, "car ahead")
        self.assertEqual(answer.lines[1].names, frozenset({"KeyW", "ShiftLeft"}))
        self.assertEqual(answer.lines[2].names, frozenset({"left"}))
        self.assertTrue(answer.lines[3].relative)
        self.assertEqual((answer.lines[3].x, answer.lines[3].y), (40, -12))

    def test_none_releases_and_dom_codes_pass(self):
        self.assertEqual(parse_line("keys: none").names, frozenset())
        self.assertEqual(parse_line("Keys: ArrowUp Space").names, frozenset({"ArrowUp", "Space"}))
        self.assertFalse(parse_line("move: 320 180").relative)

    def test_unreadable_lines_do_nothing(self):
        for raw in ("I will go left", "move: left", "scroll: 1 2", "thought:", "jump: now"):
            self.assertEqual(parse_line(raw).kind, "ignored", raw)
        self.assertEqual(parse_line("keys: W banana").names, frozenset({"KeyW"}))


class AnswerFormatTest(unittest.TestCase):
    def test_a_parsed_line_is_written_back_the_same_way(self):
        for raw in ("thought: car ahead", "keys: KeyW ShiftLeft", "keys: none", "buttons: left",
                    "move: +40 -12", "move: 320 180", "scroll: -120", "say: hi"):
            self.assertEqual(format_line(parse_line(raw)), raw)


class FakeControls:
    capabilities = frozenset({"keyDown", "keyUp", "mouseDown", "mouseUp", "moveTo", "mouseMove", "scroll",
                              "releaseAll"})

    def __init__(self, observation, instruction=""):
        self.observation = observation
        self.instruction = instruction
        self.actions = []
        self.said = []
        self.decisions = []

    def __getattr__(self, name):
        if name in self.capabilities:
            return lambda *args: self.actions.append((name,) + args)
        raise AttributeError(name)

    def say(self, text, final=True):
        self.said.append(text)

    def decision(self, observed_at, model_ms, **stages):
        self.decisions.append(observed_at)


class Scripted:
    """Stands in for the harness and for the worker thread: the test decides when an answer arrives."""

    def __init__(self):
        self.asked = []
        self.resets = 0
        self.calls = []
        self.text = ""

    def submit(self, run, *args):
        future = Future()
        self.calls.append((future, run, args))
        return future

    def reset(self):
        self.resets += 1

    def ask(self, image, instruction, on_line):
        self.asked.append((image, instruction))
        if isinstance(self.text, Exception):
            raise self.text
        for line in self.text.splitlines():
            on_line(line)
        return dict(model_ms=40.0)

    def answer(self, text, index=-1):
        future, run, args = self.calls[index]
        self.text = text
        try:
            future.set_result(run(*args))
        except Exception as error:
            future.set_exception(error)


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.harness = Scripted()
        self.policy = HarnessPolicy(self.harness, lambda frame: (frame, 640, 360),
                                    worker=self.harness, clock=lambda: self.now)
        self.frame = 0
        self.game = ("session", 1, "/game", 1)

    def tick(self, instruction="", advance=0.05, game=None):
        self.now += advance
        self.frame += 1
        controls = FakeControls((game or self.game, self.frame, self.now - 0.01), instruction)
        self.policy.decide("picture-%d" % self.frame, controls)
        return controls

    def test_keys_are_held_changed_and_refreshed(self):
        self.tick()
        self.harness.answer("keys: KeyW ShiftLeft")
        controls = self.tick()
        self.assertEqual(controls.actions, [("keyDown", "KeyW"), ("keyDown", "ShiftLeft")])
        self.assertEqual(len(controls.decisions), 1)
        self.harness.answer("keys: KeyW")
        self.assertEqual(self.tick().actions, [("keyUp", "ShiftLeft")])
        # No new answer for a second: the held key is sent again before the page's 2 s lease ends.
        self.assertEqual(self.tick(advance=1.0).actions, [("keyDown", "KeyW")])

    def test_first_action_runs_before_the_answer_is_finished(self):
        self.tick()
        future, run, args = self.harness.calls[-1]
        args[-1]("keys: KeyD")
        controls = self.tick()
        self.assertEqual(controls.actions, [("keyDown", "KeyD")])
        self.assertFalse(future.done())
        self.assertEqual(len(self.harness.calls), 1)

    def test_pixels_of_the_picture_become_positions(self):
        self.tick()
        self.harness.answer("move: 320 90\nbuttons: left\nmove: +64 +0")
        actions = self.tick().actions
        self.assertEqual(actions[0], ("moveTo", 0.5, 0.25))
        self.assertEqual(actions[1], ("mouseDown", 0.5, 0.25, "left"))
        self.assertEqual(actions[2], ("mouseMove", 100.0, 0.0))

    def test_one_picture_at_a_time_and_only_new_ones(self):
        self.tick()
        self.tick()
        self.assertEqual(len(self.harness.calls), 1)
        self.harness.answer("keys: none")
        self.tick()
        self.harness.answer("keys: none")
        self.assertEqual([image for image, _ in self.harness.asked], ["picture-1", "picture-3"])

    def test_new_instruction_is_passed_on_and_keeps_the_keys(self):
        self.tick()
        self.harness.answer("keys: KeyW")
        self.tick()
        self.harness.answer("keys: KeyW")
        controls = self.tick("turn left", game=("session", 1, "/game", 2))
        self.assertEqual(controls.actions, [])
        self.assertEqual(self.policy.keys, {"KeyW"})
        self.harness.answer("keys: KeyA")
        self.assertEqual(self.harness.asked[-1], ("picture-3", "turn left"))
        # Only the very first picture of the game told the harness to start fresh.
        self.assertEqual(self.harness.resets, 1)

    def test_another_game_releases_and_tells_the_harness_to_forget(self):
        self.tick()
        self.harness.answer("keys: KeyW")
        self.tick()                                          # plays W, asks about picture-2
        controls = self.tick(game=("session", 2, "/other", 1))
        self.assertEqual(controls.actions, [("releaseAll",)])
        self.harness.answer("keys: KeyA")                    # the old game's answer arrives late
        self.assertEqual(self.tick().actions, [])            # ignored; the new game's first picture goes out
        self.assertEqual(self.harness.resets, 1)
        self.harness.answer("keys: KeyD")
        self.assertEqual(self.harness.resets, 2)
        self.assertEqual(self.tick().actions, [("keyDown", "KeyD")])

    def test_late_answer_is_said_but_not_played(self):
        self.tick()
        self.now += 4.0
        self.harness.answer("thought: too late\nkeys: KeyW")
        controls = self.tick()
        self.assertEqual(controls.actions, [])
        self.assertEqual(controls.said, ["too late"])

    def test_failed_request_is_dropped_and_play_goes_on(self):
        self.tick()
        self.harness.answer(OSError("harness down"))
        self.tick()
        self.assertEqual(len(self.harness.calls), 2)

    def test_silent_harness_lets_go_of_the_keys(self):
        self.tick()
        self.harness.answer("keys: KeyW")
        self.tick()
        self.assertEqual(self.tick(advance=6.0).actions, [("releaseAll",)])


class StandIn(BaseHTTPRequestHandler):
    """A harness-shaped server: enough of the interface to check what the client sends and reads."""
    seen = []
    complete = True

    def log_message(self, *args):
        pass

    def do_GET(self):
        data = json.dumps(dict(status="ok", model="stand-in", picture=dict(width=448, quality=80))).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        StandIn.seen.append((self.path, json.loads(body) if body else None))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.path == "/reset":
            return
        for piece in ("thought: a w", "all\nkeys: Key", "A\n"):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
        if StandIn.complete:
            self.wfile.write(b'data: {"choices": [], "an1": {"model_ms": 12.5}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")


class ClientTest(unittest.TestCase):
    def setUp(self):
        StandIn.seen, StandIn.complete = [], True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.harness = Harness("http://127.0.0.1:%d" % self.server.server_address[1])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_sends_one_picture_and_the_instruction_and_reads_whole_lines(self):
        lines = []
        result = self.harness.ask("data:picture", "win the race", lines.append)
        self.assertEqual(lines, ["thought: a wall", "keys: KeyA"])
        self.assertEqual(result["model_ms"], 12.5)
        path, body = StandIn.seen[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["instruction"], "win the race")
        self.assertEqual(body["messages"], [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:picture"}}]}])

    def test_an_answer_cut_short_is_an_error(self):
        StandIn.complete = False
        with self.assertRaises(ConnectionError):
            self.harness.ask("data:picture", "", lambda line: None)

    def test_describe_and_reset(self):
        self.assertEqual(self.harness.describe()["picture"], {"width": 448, "quality": 80})
        self.harness.reset()
        self.assertEqual(StandIn.seen[-1][0], "/reset")


if __name__ == "__main__":
    unittest.main()
