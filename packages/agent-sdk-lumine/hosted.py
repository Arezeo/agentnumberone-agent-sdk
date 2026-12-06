#!/usr/bin/env python3
"""Play an AN1 game beside an official SASH server on a dedicated X11 display."""
import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import importlib.util
from io import BytesIO
import json
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from urllib.parse import parse_qs, urlsplit

from aiohttp import web
from mss import MSS
from PIL import Image
from playwright.async_api import async_playwright
import requests
from Xlib import X, XK, display
from Xlib.ext import xtest


VIEWPORT = {"width": 1280, "height": 720}
KIOSK_ARGS = ["--kiosk", "--ozone-platform=x11", "--window-position=0,0", "--window-size=1280,720"]
SLICE_SECONDS = 1 / 30
TURN_SECONDS = 6 * SLICE_SECONDS
MAX_OBSERVATION_AGE = 1
KEYS = {
    **{key: key for key in "abcdefghijklmnopqrstuvwxyz0123456789"},
    "up": "Up", "down": "Down", "left": "Left", "right": "Right",
    "space": "space", "enter": "Return", "shift": "Shift_L",
}
BUTTONS = {"LMB": 1, "MMB": 2, "RMB": 3}
VIEWER = """<!doctype html><meta charset="utf-8"><title>AN1 live game</title>
<style>body{margin:0;background:#171717;color:white;font:16px system-ui}
img{display:block;width:100%;height:100vh;object-fit:contain}</style>
<img alt="Live game">
<script>
const view = document.querySelector("img");
async function refresh() {
  try {
    const response = await fetch("/frame.jpg", {cache:"no-store"});
    if (response.ok) {
      const previous = view.src;
      view.src = URL.createObjectURL(await response.blob());
      if (previous.startsWith("blob:")) URL.revokeObjectURL(previous);
    }
  } catch { /* Retry when the private viewer reconnects. */ }
  finally { setTimeout(refresh, 150); }
}
refresh();
</script>"""


def loopback_sash(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.port is None
            or url.username or url.password or url.path not in ("", "/")
            or url.query or url.fragment):
        raise argparse.ArgumentTypeError("Use a loopback SASH URL such as http://127.0.0.1:18001.")
    return value.rstrip("/")


def production_game(value):
    url = urlsplit(value)
    if (url.scheme != "https" or url.netloc != "agentnumberone.io" or url.path != "/games"
            or not parse_qs(url.query).get("game")):
        raise argparse.ArgumentTypeError("Use the production AN1 game workspace URL.")
    return value


def load_protocol(checkout):
    path = checkout / "client/lumine2_client/model/action_protocol.py"
    spec = importlib.util.spec_from_file_location("lumine_action_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (module.OBS_FPS, module.ACTION_FPS, module.NUM_CHUNK) != (5, 30, 6):
        raise ValueError("This runner needs Lumine's 5 Hz / 30 Hz action protocol.")
    return module.parse_output


@dataclass(frozen=True)
class Observation:
    captured_at: float
    jpeg: bytes
    capture_ms: float
    jpeg_ms: float


class LocalSash:
    """Own the display capture and one HTTP session on a single worker thread."""

    def __init__(self, origin, prompt, parser, region):
        self.origin = origin
        self.prompt = prompt
        self.parse_output = parser
        self.region = region
        self.http = requests.Session()
        self.http.trust_env = False
        self.capture = None

    def check(self):
        response = self.http.get(self.origin + "/health", timeout=3)
        response.raise_for_status()
        status = response.json()
        if status.get("engine") != "sash" or status.get("status") != "ok":
            raise RuntimeError("The configured endpoint is not a healthy SASH server.")
        print(json.dumps({"event": "server", "engine": status["engine"],
                          "arch": status.get("arch_name"), "kv_backend": status.get("kv_backend")}),
              flush=True)
        self.http.post(self.origin + "/reset", timeout=3).raise_for_status()

    def observe(self):
        if self.capture is None:
            self.capture = MSS()
        started = time.monotonic()
        pixels = self.capture.grab(self.region)
        captured = time.monotonic()
        image = Image.frombytes("RGB", pixels.size, pixels.bgra, "raw", "BGRX")
        output = BytesIO()
        image.resize((1280, 720), Image.Resampling.BILINEAR).save(output, format="JPEG", quality=90)
        return Observation(captured, output.getvalue(), (captured - started) * 1000,
                           (time.monotonic() - captured) * 1000)

    def infer(self, observation):
        image_url = "data:image/jpeg;base64," + base64.b64encode(observation.jpeg).decode("ascii")
        started = time.monotonic()
        response = self.http.post(self.origin + "/v1/chat/completions", timeout=(1, 8), json={
            "messages": [{"role": "system", "content": self.prompt},
                         {"role": "user", "content": [{"type": "image_url",
                                                       "image_url": {"url": image_url}}]}],
            "max_tokens": 512,
            "stream": False,
        })
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        thought, slices = self.parse_output(text)
        return bool(thought), slices, (time.monotonic() - started) * 1000

    def close(self):
        if self.capture is not None:
            self.capture.close()
        self.http.close()


class LocalInput:
    """Send native events only while the dedicated game browser retains focus."""

    def __init__(self, region):
        self.connection = display.Display()
        self.root = self.connection.screen().root
        try:
            self.window = self.find_browser_window()
            self.window.set_input_focus(X.RevertToNone, X.CurrentTime)
            self.connection.sync()
        except Exception:
            self.connection.close()
            raise
        self.region = region
        self.x = region["left"] + region["width"] / 2
        self.y = region["top"] + region["height"] / 2
        self.keys = set()
        self.buttons = set()
        self.wheel = 0
        xtest.fake_input(self.connection, X.MotionNotify, x=round(self.x), y=round(self.y))
        self.connection.flush()

    def find_browser_window(self):
        windows = []
        for child in self.root.query_tree().children:
            classes = child.get_wm_class() or ()
            if any("chrome" in name.lower() or "chromium" in name.lower() for name in classes):
                if child.get_attributes().map_state == X.IsViewable:
                    windows.append(child)
        if len(windows) != 1:
            raise RuntimeError("Expected a single Chromium window on the dedicated X11 display.")
        return windows[0]

    def apply(self, motion, keys):
        if self.connection.get_input_focus().focus != self.window:
            raise RuntimeError("The game browser lost X11 focus.")
        region = self.region
        dx, dy, wheel = motion
        if dx or dy:
            self.x = max(region["left"], min(region["left"] + region["width"] - 1,
                                            self.x + dx * region["width"] / 1920))
            self.y = max(region["top"], min(region["top"] + region["height"] - 1,
                                           self.y + dy * region["height"] / 1080))
            xtest.fake_input(self.connection, X.MotionNotify, x=round(self.x), y=round(self.y))
        self.wheel += wheel
        if abs(self.wheel) >= 120:
            button = 4 if self.wheel > 0 else 5
            xtest.fake_input(self.connection, X.ButtonPress, button)
            xtest.fake_input(self.connection, X.ButtonRelease, button)
            self.wheel += -120 if self.wheel > 0 else 120
        next_keys = {self.connection.keysym_to_keycode(XK.string_to_keysym(KEYS[key]))
                     for key in keys if key in KEYS} - {0}
        next_buttons = {BUTTONS[key] for key in keys if key in BUTTONS}
        self.update_held(self.keys, next_keys, X.KeyPress, X.KeyRelease)
        self.update_held(self.buttons, next_buttons, X.ButtonPress, X.ButtonRelease)
        self.keys, self.buttons = next_keys, next_buttons
        self.connection.flush()

    def update_held(self, old, new, press, release):
        for code in sorted(old - new):
            xtest.fake_input(self.connection, release, code)
        for code in sorted(new - old):
            xtest.fake_input(self.connection, press, code)

    def release(self):
        self.update_held(self.keys, set(), X.KeyPress, X.KeyRelease)
        self.update_held(self.buttons, set(), X.ButtonPress, X.ButtonRelease)
        self.keys.clear()
        self.buttons.clear()
        self.wheel = 0
        self.connection.flush()

    def close(self):
        try:
            self.release()
        finally:
            self.connection.close()


async def start_game(page, game_url):
    await page.add_init_script("""if (window.top === window && location.origin === "https://agentnumberone.io") {
        localStorage.setItem("ano.product-tour.game.v1", "done");
    }""")
    response = await page.goto(game_url, wait_until="domcontentloaded")
    if response is None or not response.ok or not page.url.startswith("https://agentnumberone.io/games?"):
        raise RuntimeError("Could not open the AN1 game workspace.")
    await page.get_by_role("button", name="Mode", exact=True).click(timeout=15000)
    await page.get_by_role("option", name="Agent plays", exact=True).click()
    await page.get_by_label("Agent name", exact=True).fill("Lumine2 SASH")
    await page.get_by_role("button", name="Control this page directly").click()
    await page.get_by_role("button", name="Tools used", exact=True).click()
    await page.get_by_role("option", name="Other", exact=True).click()
    await page.get_by_role("textbox", name="Other tool", exact=True).fill("Linux X11 input")
    submit = page.get_by_role("button", name="Continue", exact=True)
    await page.locator("form").filter(has=submit).get_by_role("checkbox").check()
    await submit.click()
    await submit.wait_for(state="hidden")
    resume = page.get_by_role("button", name="Resume", exact=True)
    if await resume.is_visible():
        await resume.click()
    hide = page.get_by_role("button", name="Hide Inputs", exact=True)
    if await hide.is_visible():
        await hide.click()
    canvas = page.locator("iframe").first.content_frame.locator("canvas").first
    await canvas.wait_for(state="visible")
    await page.bring_to_front()
    await canvas.evaluate("(canvas) => { canvas.tabIndex = 0; canvas.focus(); }")
    return await canvas_region(page, canvas)


async def canvas_region(page, canvas):
    cdp = await page.context.new_cdp_session(page)
    try:
        window = (await cdp.send("Browser.getWindowForTarget"))["bounds"]
    finally:
        await cdp.detach()
    x, y, scale = await page.evaluate("() => [screenX, screenY, devicePixelRatio]")
    if (x, y, scale) != (0, 0, 1) or window["windowState"] != "fullscreen":
        raise RuntimeError("Run kiosk Chromium in a 1280×720 Xvfb session.")
    width, height = window["width"], window["height"]
    box = await canvas.bounding_box()
    if box is None:
        raise RuntimeError("The game canvas is no longer visible.")
    region = {"left": round(box["x"]), "top": round(box["y"]),
              "width": round(box["width"]), "height": round(box["height"])}
    if (min(region.values()) < 0 or min(region["width"], region["height"]) < 1
            or region["left"] + region["width"] > width
            or region["top"] + region["height"] > height):
        raise RuntimeError("The entire game canvas must be visible on the dedicated display.")
    return region


async def preview_server(port, latest):
    async def index(_):
        return web.Response(text=VIEWER, content_type="text/html")

    async def frame(_):
        if "image" not in latest:
            raise web.HTTPServiceUnavailable()
        return web.Response(body=latest["image"], content_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})

    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/frame.jpg", frame)])
    server = web.AppRunner(app, access_log=None)
    await server.setup()
    try:
        await web.TCPSite(server, "127.0.0.1", port).start()
    except Exception:
        await server.cleanup()
        raise
    return server


async def drive(sash, inputs, latest, turns):
    loop = asyncio.get_running_loop()
    worker = ThreadPoolExecutor(max_workers=1)

    async def step():
        observation = await loop.run_in_executor(worker, sash.observe)
        latest["image"] = observation.jpeg
        thought, slices, inference_ms = await loop.run_in_executor(worker, sash.infer, observation)
        return observation, thought, slices, inference_ms

    pending = None
    previous = None
    scheduled = None
    turn = 0
    try:
        await loop.run_in_executor(worker, sash.check)
        pending = asyncio.create_task(step())
        while not turns or turn < turns:
            observation, thought, slices, inference_ms = await pending
            started = time.monotonic()
            if scheduled is None or started - scheduled >= SLICE_SECONDS:
                scheduled = started
            batch_end = scheduled + TURN_SECONDS
            age = started - observation.captured_at
            turn += 1
            pending = asyncio.create_task(step()) if not turns or turn < turns else None
            input_ms = 0.0
            skipped = 0
            if age > MAX_OBSERVATION_AGE:
                inputs.release()
            else:
                for index, (motion, keys) in enumerate(slices):
                    deadline = scheduled + SLICE_SECONDS * index
                    await asyncio.sleep(max(0, deadline - time.monotonic()))
                    dispatched = time.monotonic()
                    if dispatched >= deadline + SLICE_SECONDS:
                        skipped += 1
                        inputs.release()
                        continue
                    inputs.apply(motion, keys)
                    input_ms += (time.monotonic() - dispatched) * 1000
            await asyncio.sleep(max(0, batch_end - time.monotonic()))
            scheduled = batch_end
            if pending is not None and not pending.done():
                inputs.release()
            print(json.dumps({"event": "turn", "turn": turn,
                              "capture_ms": observation.capture_ms, "jpeg_ms": observation.jpeg_ms,
                              "inference_ms": inference_ms, "observation_age_ms": age * 1000,
                              "cycle_ms": None if previous is None else (started - previous) * 1000,
                              "input_ms": input_ms, "thinking": thought, "dropped_slices": skipped,
                              "stale": age > MAX_OBSERVATION_AGE}), flush=True)
            previous = started
    except asyncio.CancelledError:
        print(json.dumps({"event": "cancelled", "pending_inference": bool(pending and not pending.done())}),
              flush=True)
        raise
    finally:
        inputs.release()
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await loop.run_in_executor(worker, sash.close)
        worker.shutdown(wait=False)


@asynccontextmanager
async def kiosk_page():
    # The startup window honors kiosk flags. A new browser context's window can
    # open in normal mode with Chrome UI above the page on bare Xvfb.
    async with async_playwright() as playwright:
        with TemporaryDirectory(prefix="ano-lumine-chromium-") as profile:
            context = await playwright.chromium.launch_persistent_context(
                profile, headless=False, args=KIOSK_ARGS, no_viewport=True)
            try:
                yield context.pages[0]
            finally:
                await context.close()


async def run(args):
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    parser = load_protocol(args.lumine_source)
    prompt = args.prompt_file.read_text(encoding="utf-8").replace("<instruction>", args.instruction)
    prompt = prompt.replace("<thinking_mode>", "Adaptive Thinking").replace("<history_rounds>", "15")
    async with kiosk_page() as page:
        region = await start_game(page, args.game_url)
        latest = {}
        server = await preview_server(args.preview_port, latest) if args.preview_port else None
        try:
            inputs = LocalInput(region)
            try:
                await drive(LocalSash(args.sash, prompt, parser, region), inputs, latest, args.turns)
            finally:
                inputs.close()
        finally:
            if server is not None:
                await server.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-url", type=production_game, required=True)
    parser.add_argument("--lumine-source", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--sash", type=loopback_sash, default="http://127.0.0.1:18001")
    parser.add_argument("--preview-port", type=int, default=0)
    parser.add_argument("--accept-participation-rules", action="store_true",
                        help="Accept the AN1 agent participation rules for this session.")
    parser.add_argument("--turns", type=int, default=0, help="Stop after N turns (default: unlimited).")
    args = parser.parse_args()
    if not args.accept_participation_rules:
        parser.error("Read the AN1 agent participation rules and pass --accept-participation-rules.")
    if args.turns < 0 or not 0 <= args.preview_port <= 65535:
        parser.error("Use a nonnegative turn limit and a valid preview port.")
    try:
        asyncio.run(run(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass


if __name__ == "__main__":
    main()
