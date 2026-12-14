"""Lumine2 SASH policy for the AN1 WebRTC reference runner."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

from av.video.reformatter import VideoReformatter
import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "remote-control"))
from sdk import model_round_trip_ms  # noqa: E402


SLICE_SECONDS = 1 / 30
TURN_SECONDS = 6 * SLICE_SECONDS
MAX_FRAME_AGE = 0.55
FRAME_SECONDS = 1 / 30
# The game page lets go of a held key or button 2 s after its last keyDown/mouseDown.
HOLD_REFRESH = 1.0
# Before the first measured encode, assume this much time to encode one frame.
DEFAULT_ENCODE_MS = 20
KEYS = {
    **{letter.lower(): "Key" + letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{digit: "Digit" + digit for digit in "0123456789"},
    **{name: "Arrow" + name.title() for name in ("up", "down", "left", "right")},
    **{name.lower(): name for name in ("Space", "Enter", "Tab", "Backspace", "Delete",
                                       "Home", "End", "PageUp", "PageDown")},
    "shift": "ShiftLeft", "shiftright": "ShiftRight",
    "ctrl": "ControlLeft", "ctrlright": "ControlRight",
    "alt": "AltLeft", "altright": "AltRight",
}
BUTTONS = {"LMB": "left", "MMB": "middle", "RMB": "right"}


def loopback_url(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.port is None
            or url.username or url.password or url.path not in ("", "/")
            or url.query or url.fragment):
        raise ValueError("Use a loopback SASH URL such as http://127.0.0.1:18001.")
    return value.rstrip("/")


def load_protocol(checkout):
    path = checkout / "client/lumine2_client/model/action_protocol.py"
    spec = importlib.util.spec_from_file_location("lumine_action_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (module.OBS_FPS, module.ACTION_FPS, module.NUM_CHUNK) != (5, 30, 6):
        raise ValueError("Expected Lumine's 5 Hz / 30 Hz action protocol.")
    return module.parse_output


def log(event, **data):
    print(json.dumps(dict(event=event, **data)), flush=True)


class LocalSash:
    """One HTTP connection and one video converter, used by a single worker."""

    def __init__(self, url, prompt, default_instruction, parse_output):
        self.url = loopback_url(url)
        if "<instruction>" not in prompt:
            raise ValueError("The game prompt must contain <instruction>.")
        self.prompt = prompt.replace("<thinking_mode>", "Adaptive Thinking").replace("<history_rounds>", "15")
        self.default_instruction = default_instruction
        self.parse_output = parse_output
        self.http = requests.Session()
        self.http.trust_env = False
        # One converter per thread: the SASH worker and the encoder never share one.
        self.converter = VideoReformatter()
        self.encode_converter = VideoReformatter()

    def check(self):
        response = self.http.get(self.url + "/health", timeout=3)
        response.raise_for_status()
        status = response.json()
        if status.get("engine") != "sash" or status.get("status") != "ok":
            raise RuntimeError("The configured endpoint is not a healthy SASH server.")
        # A tunnel to a remote SASH also looks like 127.0.0.1; its round trip does not.
        round_trip = model_round_trip_ms(lambda: self.http.get(self.url + "/health", timeout=3).raise_for_status())
        log("lumine_server", engine=status["engine"], arch=status.get("arch_name"),
            kv_backend=status.get("kv_backend"), round_trip_ms=round(round_trip, 1))

    def encode(self, frame, converter):
        started = time.monotonic()
        frame = converter.reformat(frame, width=1280, height=720, format="rgb24", threads=1)
        output = BytesIO()
        frame.to_image().save(output, format="JPEG", quality=90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
        return data_url, (time.monotonic() - started) * 1000

    def prepare(self, frame):
        """Encoder thread: encode the next frame while SASH is busy."""
        return self.encode(frame, self.encode_converter)

    def decide(self, frame, instruction, reset):
        """SASH worker: encode, then infer. Used when no encoded frame is ready."""
        data_url, jpeg_ms = self.encode(frame, self.converter)
        thought, slices, inference_ms = self.infer(data_url, instruction, reset)
        return thought, slices, jpeg_ms, inference_ms

    def infer(self, data_url, instruction, reset):
        if reset:
            self.http.post(self.url + "/reset", timeout=3).raise_for_status()
        prepared = time.monotonic()
        response = self.http.post(self.url + "/v1/chat/completions", timeout=(1, 8), json={
            "messages": [{"role": "system", "content": self.prompt.replace(
                "<instruction>", instruction or self.default_instruction)},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]}],
            "max_tokens": 512,
            "stream": False,
        })
        response.raise_for_status()
        thought, slices = self.parse_output(response.json()["choices"][0]["message"]["content"])
        return thought, slices, (time.monotonic() - prepared) * 1000


def only_instruction_changed(previous, current):
    """The runner's observation context is (session, epoch, task, instruction id)."""
    return (isinstance(previous, tuple) and isinstance(current, tuple)
            and len(previous) == len(current) == 4 and previous[:3] == current[:3])


@dataclass
class Batch:
    slices: list
    start: float
    index: int = 0


def average(previous, value):
    return value if previous is None else .8 * previous + .2 * value


class LuminePolicy:
    """Keeps SASH busy: one request in flight, the next frame encoded before it is needed.

    The next request starts when the ready result becomes the batch of actions.
    Shortly before that boundary (the expected end of the running request, or
    the end of the current batch) an encoder thread encodes the newest frame, so
    the request can start with no encode on its path. When the encoded frame is
    missing or older than a fresh encode would make up for, the worker encodes
    the newest frame itself.
    """

    def __init__(self, model, worker=None, clock=time.monotonic, encoder=None):
        self.model = model
        self.worker = worker or ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumine-sash")
        self.encoder = encoder or ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumine-encode")
        self.clock = clock
        self.encoding = None
        self.encoded = None
        self.inference_ms = None
        self.encode_ms = None
        self.context = None
        self.reset = True
        self.last_frame = 0
        self.job = None
        self.ready = None
        self.batch = None
        self.last_start = None
        self.keys = set()
        self.buttons = set()
        self.sent = {}  # when each held key or button was last sent
        self.hold_until = None
        self.x = self.y = 0.5

    def decide(self, frame, controls):
        context, frame_id, received_at = controls.observation
        now = self.clock()
        if self.context != context:
            if self.job is not None or self.ready is not None or self.batch is not None:
                log("lumine_context_retired", pending=self.job is not None)
            if only_instruction_changed(self.context, context):
                # Keep driving while SASH takes the new instruction, but not for long without an answer.
                self.hold_until = now + HOLD_REFRESH
            else:
                self.release(controls)
            self.context = context
            self.reset = True
            self.last_frame = 0
            self.last_start = None
            self.batch = self.ready = None
            self.encoding = self.encoded = None
            self.x = self.y = 0.5

        self.collect(now)
        self.collect_encoding()
        if self.batch is not None and now >= self.batch.start + TURN_SECONDS:
            self.batch = None
            if self.ready is None:
                self.release(controls)
        if self.batch is None and self.ready is not None:
            observed, thought, slices, timing = self.ready
            self.ready = None
            if now - observed > MAX_FRAME_AGE:
                self.reset = True
                self.release(controls)
                log("lumine_output_discarded", reason="expired_before_dispatch")
            else:
                self.hold_until = None
                self.batch = Batch(slices, now)
                controls.decision(observed, timing["inference_ms"], encode_ms=timing["encode_ms"],
                                  wait_ms=(now - timing["ready_at"]) * 1000)
                if thought:
                    controls.say(thought, final=True)
                log("lumine_batch", observation_age_ms=round((now - observed) * 1000, 1),
                    cycle_ms=None if self.last_start is None else round((now - self.last_start) * 1000, 1))
                self.last_start = now
        if self.hold_until is not None and now >= self.hold_until:
            self.release(controls)
        if self.batch is not None:
            self.dispatch(controls, now)

        # Start the next inference at the action boundary. Only new decoded
        # frames may reach SASH, even when the SDK repeats a frame to tick input.
        fresh = frame_id > self.last_frame and now - received_at < MAX_FRAME_AGE
        if self.job is None and self.ready is None and fresh:
            encoded = self.encoded
            self.encoded = None
            if (encoded is not None and encoded["frame_id"] > self.last_frame
                    and now - encoded["received_at"] < MAX_FRAME_AGE
                    and received_at - encoded["received_at"] <= self.stale_after()):
                self.last_frame = encoded["frame_id"]
                self.job = dict(context=context, received_at=encoded["received_at"], started=now,
                                pre_encoded=True, result=self.worker.submit(
                                    self.model.infer, encoded["data_url"], controls.instruction, self.reset))
            else:
                self.last_frame = frame_id
                self.job = dict(context=context, received_at=received_at, started=now, pre_encoded=False,
                                result=self.worker.submit(self.model.decide, frame, controls.instruction,
                                                          self.reset))
            self.reset = False
            fresh = False
        if fresh and self.encoding is None and self.near_boundary(now) and (
                self.encoded is None or (frame_id > self.encoded["frame_id"]
                                         and received_at - self.encoded["received_at"] > self.stale_after())):
            self.encoding = dict(context=context, frame_id=frame_id, received_at=received_at,
                                 result=self.encoder.submit(self.model.prepare, frame))

    def stale_after(self):
        """An encoded frame this much older than the newest still wins: it skips the encode."""
        return (self.encode_ms or DEFAULT_ENCODE_MS) / 1000 + FRAME_SECONDS

    def near_boundary(self, now):
        """True within one encode of the moment the next request is expected to start."""
        boundary = None
        if self.job is not None:
            if self.inference_ms is None:
                return False
            boundary = self.job["started"] + self.inference_ms / 1000
        elif self.ready is None:
            return False
        if self.batch is not None:
            boundary = max(boundary or 0, self.batch.start + TURN_SECONDS)
        return boundary is not None and now >= boundary - self.stale_after()

    def collect_encoding(self):
        if self.encoding is None or not self.encoding["result"].done():
            return
        encoding = self.encoding
        self.encoding = None
        try:
            data_url, encode_ms = encoding["result"].result()
        except (ValueError, OSError, TypeError) as error:
            log("lumine_encode_failed", error=type(error).__name__)
            return
        self.encode_ms = average(self.encode_ms, encode_ms)
        if encoding["context"] == self.context:
            self.encoded = dict(encoding, data_url=data_url)

    def collect(self, now):
        if self.job is None or not self.job["result"].done():
            return
        job = self.job
        self.job = None
        if job["context"] != self.context or now - job["received_at"] > MAX_FRAME_AGE:
            self.reset = True
            log("lumine_output_discarded", reason="retired_or_expired")
            return
        try:
            if job["pre_encoded"]:
                thought, slices, inference_ms = job["result"].result()
                encode_ms = 0
            else:
                thought, slices, encode_ms, inference_ms = job["result"].result()
                self.encode_ms = average(self.encode_ms, encode_ms)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            self.reset = True
            log("lumine_request_failed", error=type(error).__name__)
            return
        self.inference_ms = average(self.inference_ms, inference_ms)
        self.ready = (job["received_at"], thought, slices,
                      dict(inference_ms=inference_ms, encode_ms=encode_ms, ready_at=now))
        log("lumine_decision", encode_ms=round(encode_ms, 1), inference_ms=round(inference_ms, 1),
            pre_encoded=job["pre_encoded"])

    def dispatch(self, controls, now):
        batch = self.batch
        due = min(5, int((now - batch.start) / SLICE_SECONDS))
        if due < batch.index:
            return
        if due > batch.index:
            log("lumine_slices_skipped", count=due - batch.index)
        motion, keys = batch.slices[due]
        batch.index = due + 1
        self.apply(controls, motion, keys)

    def hold(self, kind, held, wanted, down, up):
        """Press, release, and repeat what stays down before the page's lease ends."""
        now = self.clock()
        for name in sorted(held - wanted):
            up(name)
            self.sent.pop((kind, name), None)
        for name in sorted(wanted):
            if name not in held or now - self.sent.get((kind, name), 0) >= HOLD_REFRESH:
                down(name)
                self.sent[kind, name] = now
        return wanted

    def apply(self, controls, motion, keys):
        dx, dy, wheel = motion
        if dx or dy:
            x_delta = max(-1, min(1, dx / 1920))
            y_delta = max(-1, min(1, dy / 1080))
            self.x = max(0, min(1, self.x + x_delta))
            self.y = max(0, min(1, self.y + y_delta))
            if "mouseMove" in controls.capabilities:
                controls.mouseMove(1000 * x_delta, 1000 * y_delta)
            elif "moveTo" in controls.capabilities:
                controls.moveTo(self.x, self.y)
        if wheel and "scroll" in controls.capabilities:
            controls.scroll(self.x, self.y, -wheel * 100 / 120)
        next_keys = {KEYS[key] for key in keys if key in KEYS}
        next_keys = set(sorted(next_keys)[:12])
        next_buttons = {BUTTONS[key] for key in keys if key in BUTTONS}
        if {"keyUp", "keyDown"} <= controls.capabilities:
            self.keys = self.hold("key", self.keys, next_keys, controls.keyDown, controls.keyUp)
        if {"mouseUp", "mouseDown"} <= controls.capabilities:
            self.buttons = self.hold("button", self.buttons, next_buttons,
                                     lambda button: controls.mouseDown(self.x, self.y, button),
                                     lambda button: controls.mouseUp(self.x, self.y, button))

    def release(self, controls):
        self.hold_until = None
        if (self.keys or self.buttons) and "releaseAll" in controls.capabilities:
            controls.releaseAll()
            self.keys.clear()
            self.buttons.clear()
            self.sent.clear()
        else:
            self.apply(controls, (0, 0, 0), [])


@lru_cache(maxsize=1)
def configured_policy():
    model = LocalSash(os.environ.get("LUMINE_SASH", "http://127.0.0.1:18001"),
                      Path(os.environ["LUMINE_PROMPT_FILE"]).read_text(encoding="utf-8"),
                      os.environ["LUMINE_INSTRUCTION"], load_protocol(Path(os.environ["LUMINE_SOURCE"])))
    model.check()
    return LuminePolicy(model)


def decide(frame, controls):
    configured_policy().decide(frame, controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    configured_policy()
