"""Harness policy: decide(frame, controls) for scripts/remote-control/agent.py.

It sends the newest picture to the AN1 local harness (ANO_HARNESS_URL, default
http://127.0.0.1:8790) and plays the action lines that come back, each one as
soon as it is complete. The harness holds the model and the game's history;
this policy holds the keys.

One request is in flight at a time, because each one continues the last.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import time

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer import parse_line  # noqa: E402
from client import Harness  # noqa: E402

# The game page lets go of a held key or button 2 s after its last keyDown/mouseDown.
HOLD_REFRESH = 1.0


def log(event, **data):
    print(json.dumps(dict(event=event, **data)), flush=True)


def only_instruction_changed(previous, current):
    """The runner's observation context is (session, epoch, task, instruction id)."""
    return (isinstance(previous, tuple) and isinstance(current, tuple)
            and len(previous) == len(current) == 4 and previous[:3] == current[:3])


def jpeg_encoder(width, quality):
    """av.VideoFrame -> (data URL, picture width, picture height). The model's pixels are these."""
    from av.video.reformatter import VideoReformatter
    converter = VideoReformatter()

    def encode(frame):
        height = max(2, round(frame.height * width / frame.width / 2) * 2)
        small = converter.reformat(frame, width=width, height=height, format="rgb24", threads=1)
        output = BytesIO()
        small.to_image().save(output, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii"), width, height
    return encode


class HarnessPolicy:
    def __init__(self, harness, encode, *, max_frame_age=0.5, max_answer_age=3.0, hold_limit=5.0,
                 worker=None, clock=time.monotonic):
        self.harness = harness
        self.encode = encode
        self.max_frame_age = max_frame_age    # a picture older than this is not sent
        self.max_answer_age = max_answer_age  # an answer to a picture older than this is not played
        self.hold_limit = hold_limit          # held inputs are released after this long without an answer
        self.worker = worker or ThreadPoolExecutor(max_workers=1, thread_name_prefix="harness")
        self.clock = clock
        self.seen = None
        self.generation = 0
        self.reset_next = False
        self.job = None
        self.last_frame = 0
        self.last_answer = None
        self.keys = set()
        self.buttons = set()
        self.sent = {}
        self.x = self.y = 0.5
        self.size = (1, 1)

    # -- one policy call -------------------------------------------------------------------

    def decide(self, frame, controls):
        observed, frame_id, received_at = controls.observation
        now = self.clock()
        if self.seen != observed:
            # A new instruction alone keeps the game and the held keys; it goes out with the next picture.
            if not only_instruction_changed(self.seen, observed):
                self.restart(controls)
            self.seen = observed
        self.collect(controls, now)
        if self.last_answer is not None and now - self.last_answer > self.hold_limit:
            self.release(controls)
        self.refresh(controls, now)
        if self.job is None and frame_id > self.last_frame and now - received_at < self.max_frame_age:
            self.start(frame, frame_id, received_at, controls.instruction, now)

    def start(self, frame, frame_id, received_at, instruction, now):
        encode_started = self.clock()
        image, width, height = self.encode(frame)
        encode_ms = (self.clock() - encode_started) * 1000
        self.last_frame = frame_id
        lines = queue.SimpleQueue()
        reset, self.reset_next = self.reset_next, False
        self.job = dict(generation=self.generation, received_at=received_at, started=now, lines=lines,
                        size=(width, height), encode_ms=encode_ms, reported=False,
                        result=self.worker.submit(self.ask, image, instruction, reset, lines.put))

    def ask(self, image, instruction, reset, on_line):
        """Worker thread: the only place that talks to the harness."""
        if reset:
            self.harness.reset()
        return self.harness.ask(image, instruction, on_line)

    def collect(self, controls, now):
        job = self.job
        if job is None:
            return
        retired = job["generation"] != self.generation
        stale = now - job["received_at"] > self.max_answer_age
        done = job["result"].done()  # read first: lines put before this are all in the queue
        while True:
            try:
                raw = job["lines"].get_nowait()
            except queue.Empty:
                break
            if not retired:
                self.play(parse_line(raw), job, controls, now, stale)
        if not done:
            return
        self.job = None
        if retired:
            return
        try:
            result = job["result"].result()
        except Exception as error:  # the harness or its model is down, slow or sent something unreadable
            log("harness_request_failed", error=type(error).__name__)
            return
        if not job["reported"]:
            self.report(job, controls, result.get("model_ms", result.get("round_trip_ms", 0.0)))
        log("harness_decision", encode_ms=round(job["encode_ms"], 1), first_action_ms=job.get("first_action_ms"),
            stale=stale, model_ms=round(result.get("model_ms") or 0.0, 1),
            round_trip_ms=round(result.get("round_trip_ms") or 0.0, 1))

    def report(self, job, controls, model_ms):
        job["reported"] = True
        controls.decision(job["received_at"], model_ms, encode_ms=job["encode_ms"])

    def play(self, line, job, controls, now, stale):
        if line.kind in ("thought", "say"):
            controls.say(line.text, final=True)
            return
        if not line.acts or stale:
            return
        if not job["reported"]:
            job["first_action_ms"] = round((now - job["started"]) * 1000, 1)
            self.report(job, controls, (now - job["started"]) * 1000)
        self.last_answer = now
        self.size = job["size"]
        have = controls.capabilities
        if line.kind == "keys" and {"keyDown", "keyUp"} <= have:
            self.keys = self.hold("key", self.keys, set(line.names), controls.keyDown, controls.keyUp, now)
        elif line.kind == "buttons" and {"mouseDown", "mouseUp"} <= have:
            self.buttons = self.hold("button", self.buttons, set(line.names),
                                     lambda button: controls.mouseDown(self.x, self.y, button),
                                     lambda button: controls.mouseUp(self.x, self.y, button), now)
        elif line.kind == "move":
            self.move(line, controls)
        elif line.kind == "scroll" and "scroll" in have:
            controls.scroll(self.x, self.y, max(-2000, min(2000, line.y)))

    def move(self, line, controls):
        width, height = self.size
        if line.relative:
            dx = max(-1, min(1, line.x / width))
            dy = max(-1, min(1, line.y / height))
            self.x = max(0, min(1, self.x + dx))
            self.y = max(0, min(1, self.y + dy))
            if "mouseMove" in controls.capabilities:
                controls.mouseMove(1000 * dx, 1000 * dy)
                return
        else:
            self.x = max(0, min(1, line.x / width))
            self.y = max(0, min(1, line.y / height))
        if "moveTo" in controls.capabilities:
            controls.moveTo(self.x, self.y)

    # -- held inputs -----------------------------------------------------------------------

    def hold(self, kind, held, wanted, down, up, now):
        for name in sorted(held - wanted):
            up(name)
            self.sent.pop((kind, name), None)
        for name in sorted(wanted - held):
            down(name)
            self.sent[kind, name] = now
        return wanted

    def refresh(self, controls, now):
        """Send what stays down again before the page's lease ends."""
        for (kind, name), sent in sorted(self.sent.items()):
            if now - sent < HOLD_REFRESH:
                continue
            if kind == "key":
                controls.keyDown(name)
            else:
                controls.mouseDown(self.x, self.y, name)
            self.sent[kind, name] = now

    def release(self, controls):
        self.last_answer = None
        if not (self.keys or self.buttons):
            return
        if "releaseAll" in controls.capabilities:
            controls.releaseAll()
        else:
            for name in sorted(self.keys):
                controls.keyUp(name)
            for name in sorted(self.buttons):
                controls.mouseUp(self.x, self.y, name)
        self.keys, self.buttons, self.sent = set(), set(), {}

    def restart(self, controls):
        """Another game or session: let go, ignore the running answer, reset the harness with the next request."""
        self.release(controls)
        self.generation += 1
        self.reset_next = True
        self.last_frame = 0
        self.x = self.y = 0.5


def number(name, default, kind=float):
    return kind(os.environ.get(name, default))


@lru_cache(maxsize=1)
def configured_policy():
    harness = Harness(os.environ.get("ANO_HARNESS_URL", "http://127.0.0.1:8790"))
    about = harness.describe()
    # The harness knows the picture its model wants; the environment can still override it.
    picture = about.get("picture") or {}
    width = number("ANO_IMAGE_WIDTH", picture.get("width", 640), int)
    quality = number("ANO_JPEG_QUALITY", picture.get("quality", 85), int)
    log("harness_policy", url=harness.url, model=about.get("model"), width=width, quality=quality)
    return HarnessPolicy(harness, jpeg_encoder(width, quality),
                         max_frame_age=number("ANO_MAX_FRAME_AGE_S", 0.5),
                         max_answer_age=number("ANO_MAX_ANSWER_AGE_S", 3.0), hold_limit=number("ANO_HOLD_LIMIT_S", 5.0))


def decide(frame, controls):
    configured_policy().decide(frame, controls)
