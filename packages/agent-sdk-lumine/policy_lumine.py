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


SLICE_SECONDS = 1 / 30
TURN_SECONDS = 6 * SLICE_SECONDS
MAX_FRAME_AGE = 0.55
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
        self.converter = VideoReformatter()

    def check(self):
        response = self.http.get(self.url + "/health", timeout=3)
        response.raise_for_status()
        status = response.json()
        if status.get("engine") != "sash" or status.get("status") != "ok":
            raise RuntimeError("The configured endpoint is not a healthy SASH server.")
        log("lumine_server", engine=status["engine"], arch=status.get("arch_name"),
            kv_backend=status.get("kv_backend"))

    def decide(self, frame, instruction, reset):
        if reset:
            self.http.post(self.url + "/reset", timeout=3).raise_for_status()
        started = time.monotonic()
        frame = self.converter.reformat(frame, width=1280, height=720, format="rgb24", threads=1)
        output = BytesIO()
        frame.to_image().save(output, format="JPEG", quality=90)
        data_url = "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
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
        return thought, slices, (prepared - started) * 1000, (time.monotonic() - prepared) * 1000


@dataclass
class Batch:
    slices: list
    start: float
    index: int = 0


class LuminePolicy:
    def __init__(self, model, worker=None, clock=time.monotonic):
        self.model = model
        self.worker = worker or ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumine-sash")
        self.clock = clock
        self.context = None
        self.reset = True
        self.last_frame = 0
        self.job = None
        self.ready = None
        self.batch = None
        self.last_start = None
        self.keys = set()
        self.buttons = set()
        self.x = self.y = 0.5

    def decide(self, frame, controls):
        context, frame_id, received_at = controls.observation
        now = self.clock()
        if self.context != context:
            if self.job is not None or self.ready is not None or self.batch is not None:
                log("lumine_context_retired", pending=self.job is not None)
            self.release(controls)
            self.context = context
            self.reset = True
            self.last_frame = 0
            self.last_start = None
            self.batch = self.ready = None
            self.x = self.y = 0.5

        self.collect(now)
        if self.batch is not None and now >= self.batch.start + TURN_SECONDS:
            self.batch = None
            if self.ready is None:
                self.release(controls)
        if self.batch is None and self.ready is not None:
            observed, thought, slices = self.ready
            self.ready = None
            if now - observed > MAX_FRAME_AGE:
                self.reset = True
                self.release(controls)
                log("lumine_output_discarded", reason="expired_before_dispatch")
            else:
                self.batch = Batch(slices, now)
                if thought:
                    controls.say(thought, final=True)
                log("lumine_batch", observation_age_ms=round((now - observed) * 1000, 1),
                    cycle_ms=None if self.last_start is None else round((now - self.last_start) * 1000, 1))
                self.last_start = now
        if self.batch is not None:
            self.dispatch(controls, now)

        # Start the next inference at the action boundary. Only new decoded
        # frames may reach SASH, even when the SDK repeats a frame to tick input.
        if (self.job is None and self.ready is None and frame_id > self.last_frame
                and now - received_at < MAX_FRAME_AGE):
            self.last_frame = frame_id
            self.job = (context, received_at, self.worker.submit(self.model.decide, frame,
                                                               controls.instruction, self.reset))
            self.reset = False

    def collect(self, now):
        if self.job is None or not self.job[2].done():
            return
        context, received_at, result = self.job
        self.job = None
        if context != self.context or now - received_at > MAX_FRAME_AGE:
            self.reset = True
            log("lumine_output_discarded", reason="retired_or_expired")
            return
        try:
            thought, slices, jpeg_ms, inference_ms = result.result()
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            self.reset = True
            log("lumine_request_failed", error=type(error).__name__)
            return
        self.ready = (received_at, thought, slices)
        log("lumine_decision", jpeg_ms=round(jpeg_ms, 1), inference_ms=round(inference_ms, 1))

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
            for key in sorted(self.keys - next_keys):
                controls.keyUp(key)
            for key in sorted(next_keys - self.keys):
                controls.keyDown(key)
            self.keys = next_keys
        if {"mouseUp", "mouseDown"} <= controls.capabilities:
            for button in sorted(self.buttons - next_buttons):
                controls.mouseUp(self.x, self.y, button)
            for button in sorted(next_buttons - self.buttons):
                controls.mouseDown(self.x, self.y, button)
            self.buttons = next_buttons

    def release(self, controls):
        if (self.keys or self.buttons) and "releaseAll" in controls.capabilities:
            controls.releaseAll()
            self.keys.clear()
            self.buttons.clear()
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
