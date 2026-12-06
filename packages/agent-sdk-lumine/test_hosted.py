import argparse
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from io import BytesIO
import os
import sys
import time
import unittest

from PIL import Image
from playwright.async_api import async_playwright
from Xlib import X, display

from hosted import (KIOSK_ARGS, VIEWPORT, LocalInput, LocalSash, Observation,
                    canvas_region, drive, loopback_sash, production_game)


class TestRoutes(unittest.TestCase):
    def test_sash_requires_a_loopback_http_server(self):
        self.assertEqual(loopback_sash("http://127.0.0.1:18001/"), "http://127.0.0.1:18001")
        for url in ("https://127.0.0.1:18001", "http://example.com:18001",
                    "http://example.com@127.0.0.1:18001", "http://127.0.0.1:18001/v1"):
            with self.subTest(url=url), self.assertRaises(argparse.ArgumentTypeError):
                loopback_sash(url)

    def test_game_requires_the_production_workspace(self):
        url = "https://agentnumberone.io/games?game=/games/crossroad"
        self.assertEqual(production_game(url), url)
        for other in ("https://agentnumberone.io/games", "https://agentnumberone.io.evil/games?game=x"):
            with self.subTest(url=other), self.assertRaises(argparse.ArgumentTypeError):
                production_game(other)


class TestScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_actions_overlap_the_next_request_and_finish_on_the_turn_limit(self):
        timeline = []

        class FakeSash:
            def check(self):
                timeline.append("check")

            def observe(self):
                timeline.append("capture")
                return Observation(time.monotonic(), b"frame", 1, 2)

            def infer(self, _):
                timeline.append("infer")
                time.sleep(0.02)
                return False, [((0, 0, 0), ["up"])] * 6, 20

            def close(self):
                timeline.append("close")

        class Inputs:
            def apply(self, _motion, _keys):
                timeline.append("input")

            def release(self):
                timeline.append("release")

        latest = {}
        output = StringIO()
        with redirect_stdout(output):
            await asyncio.wait_for(drive(FakeSash(), Inputs(), latest, 2), timeout=4)

        self.assertEqual(latest["image"], b"frame")
        self.assertEqual(timeline.count("capture"), 2)
        self.assertEqual(timeline.count("input"), 12)
        second_inference = timeline.index("infer", timeline.index("infer") + 1)
        first_batch_last_input = [i for i, event in enumerate(timeline) if event == "input"][5]
        self.assertLess(second_inference, first_batch_last_input)
        self.assertEqual(timeline[-2:], ["release", "close"])
        logs = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["turn"] for row in logs], [1, 2])
        self.assertIsNone(logs[0]["cycle_ms"])
        self.assertGreater(logs[1]["cycle_ms"], 150)


@unittest.skipUnless(sys.platform.startswith("linux") and os.environ.get("DISPLAY"),
                     "Run this native input check inside Xvfb on Linux.")
class TestNativeInput(unittest.TestCase):
    def test_native_events_stay_inside_game_region_and_release(self):
        connection = display.Display()
        root = connection.screen().root
        window = root.create_window(0, 0, 200, 170, 0, connection.screen().root_depth,
                                    X.InputOutput, X.CopyFromParent,
                                    event_mask=X.KeyPressMask | X.KeyReleaseMask)
        window.set_wm_class("chromium", "Chromium")
        window.map()
        connection.sync()
        inputs = None
        try:
            inputs = LocalInput({"left": 10, "top": 10, "width": 100, "height": 100})
            inputs.apply((10000, 10000, 0), ["up"])
            inputs.release()
            inputs.connection.sync()
            connection.sync()
            events = [connection.next_event().type for _ in range(connection.pending_events())]
            pointer = root.query_pointer()
            self.assertEqual((pointer.root_x, pointer.root_y), (109, 109))
            self.assertEqual(events, [X.KeyPress, X.KeyRelease])
        finally:
            if inputs:
                inputs.close()
            window.destroy()
            connection.close()


@unittest.skipUnless(sys.platform.startswith("linux") and os.environ.get("DISPLAY"),
                     "Run this browser check inside Xvfb on Linux.")
class TestNativeBrowser(unittest.IsolatedAsyncioTestCase):
    async def test_captures_chromium_canvas_and_delivers_native_input(self):
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=False, args=KIOSK_ARGS)
            try:
                page = await browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
                await page.set_content("""<style>body{margin:0}</style><canvas width="320" height="180"></canvas>
                    <script>
                    const canvas = document.querySelector('canvas');
                    canvas.tabIndex = 0; canvas.focus();
                    const ctx = canvas.getContext('2d');
                    ctx.fillStyle = '#ff0000'; ctx.fillRect(0, 0, 320, 180);
                    window.received = [];
                    canvas.addEventListener('keydown', event => window.received.push(event.code));
                    </script>""")
                await page.bring_to_front()
                region = await canvas_region(page, page.locator("canvas"))
                sash = LocalSash("http://127.0.0.1:18001", "", None, region)
                try:
                    shot = sash.observe()
                    with Image.open(BytesIO(shot.jpeg)) as image:
                        self.assertEqual(image.size, (1280, 720))
                        r, g, b = image.getpixel((640, 360))
                        self.assertGreater(r, 240)
                        self.assertLess(max(g, b), 20)
                finally:
                    sash.close()

                inputs = LocalInput(region)
                try:
                    inputs.apply((10, 10, 0), ["up"])
                    await page.wait_for_function("window.received.includes('ArrowUp')")
                finally:
                    inputs.close()
            finally:
                await browser.close()


if __name__ == "__main__":
    unittest.main()
