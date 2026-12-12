"""Run with the researcher venv: python tests/webrtc-client.test.py.

The media test uses two actual aiortc peers on loopback. It proves decoded
moving frames and control exchange, not browser interoperability or WAN latency.
"""
import asyncio
import contextlib
import json
from pathlib import Path
import sys
import time
import threading
import unittest
import uuid
import io
from random import Random
from types import SimpleNamespace
from collections import deque

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "remote-control"))
from sdk import Controls, Context, VERSION, agent_text, instruction_from, model_round_trip_ms
from agent import AgentSession, make_app, origin
from live_view import LiveView, png
from low_delay import FRAME_PACKETS, PATH_FLOOR_BITRATE, PathBitrate, PromptJitterBuffer, SameMachineBitrate, SAME_MACHINE_BITRATE, lift_same_machine_limit, open_video_bitrate, release_frames_promptly, same_machine
from timing import RunnerTiming
import av
from aiohttp.test_utils import TestClient, TestServer
from aiohttp import WSServerHandshakeError
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, VideoStreamTrack
from aiortc.jitterbuffer import JitterBuffer
from aiortc.rtp import RtpPacket
import numpy
import fixture
import transport_smoke


class SDKTests(unittest.TestCase):
    def test_model_preview_does_not_emit_controls(self):
        seen = []
        controls = Controls([], on_model_input=seen.append)
        frame = av.VideoFrame(16, 8, "rgb24")
        controls.show_model_input(frame)
        self.assertEqual(seen, [frame])
        self.assertEqual(controls.actions, [])

    def test_fixture_detects_dark_key_and_text_regions_after_codec_color_shift(self):
        for shift in (0, -10, 10):
            background = numpy.array([23, 23, 19], dtype=numpy.int16) + shift
            key = numpy.array([39, 39, 32], dtype=numpy.int16) + shift
            text = numpy.array([34, 34, 28], dtype=numpy.int16) + shift
            pixels = numpy.zeros((720, 1280, 3), dtype=numpy.uint8)
            pixels[:] = background
            self.assertIsNone(fixture.classify(pixels)[0])
            pixels[280:440, 544:736] = key
            self.assertEqual(fixture.classify(pixels)[0], "key")
            pixels[:] = background
            pixels[334:414, 330:950] = text
            self.assertEqual(fixture.classify(pixels)[0], "type")

    def test_transport_smoke_uses_visible_mint_targets_and_ignores_blank_frames(self):
        class Frame:
            def __init__(self, pixels): self.pixels = pixels
            def to_ndarray(self, format): return self.pixels
        pixels = numpy.zeros((720, 1280, 3), dtype=numpy.uint8)
        pixels[:] = [242, 245, 248]
        controls = Controls(["moveTo"])
        transport_smoke.decide(Frame(pixels), controls)
        self.assertEqual(controls.actions, [])
        pixels[300:340, 500:540] = [200, 232, 209]
        transport_smoke.decide(Frame(pixels), controls)
        self.assertEqual(len(controls.actions), 1)
        self.assertAlmostEqual(controls.actions[0]["x"], 518/1280, places=2)
        self.assertAlmostEqual(controls.actions[0]["y"], 318/720, places=2)

    def test_explicit_mouse_boundaries_and_capabilities(self):
        controls = Controls(["moveTo", "mouseDown", "mouseUp", "keyDown", "keyUp", "scroll", "write"])
        controls.moveTo(.1, .2)
        controls.mouseDown(.2, .2)
        controls.mouseUp(.8, .8)
        controls.keyDown("Enter")
        controls.keyUp("Enter")
        controls.scroll(.1, .1, 2)
        self.assertEqual(controls.actions[3:5], [
            {"type": "keyDown", "key": "Enter"},
            {"type": "keyUp", "key": "Enter"},
        ])
        self.assertEqual(controls.actions[1]["x"], .2)
        for bad in (float("nan"), float("inf"), -1, 1.1, True):
            with self.assertRaises(ValueError): controls.mouseDown(bad, 0)
        with self.assertRaises(ValueError): Controls([]).keyDown("KeyW")
        with self.assertRaises(ValueError): controls.write("a" * 129)
        with self.assertRaises(ValueError): controls.scroll(0, 0, 2001)

    def test_relative_mouse_move_is_bounded_and_only_sent_when_advertised(self):
        controls = Controls(["moveTo", "mouseMove"])
        controls.mouseMove(250, -12.5)
        controls.mouseMove(-1000, 1000)
        self.assertEqual(controls.actions, [
            {"type": "mouseMove", "dx": 250, "dy": -12.5},
            {"type": "mouseMove", "dx": -1000, "dy": 1000},
        ])
        for bad in (float("nan"), float("inf"), 1000.5, -1001, True, "5"):
            with self.assertRaises(ValueError): controls.mouseMove(bad, 0)
        # Pages from before mouseMove never list it, so an old page is never sent one.
        with self.assertRaises(ValueError): Controls(["moveTo", "mouseDown", "mouseUp"]).mouseMove(10, 0)

    def test_deprecated_v1_shortcuts_warn_and_keep_their_wire_contract(self):
        controls = Controls(["click", "press", "dragTo"])
        with self.assertWarnsRegex(DeprecationWarning, "click is deprecated"):
            controls.click(.3, .4)
        with self.assertWarnsRegex(DeprecationWarning, "press is deprecated"):
            controls.press("Enter")
        with self.assertWarnsRegex(DeprecationWarning, "dragTo is deprecated"):
            controls.dragTo(.2, .3, .8, .9, duration=.25)
        self.assertEqual(controls.actions, [
            {"type": "click", "x": .3, "y": .4, "button": "left"},
            {"type": "press", "key": "Enter"},
            {"type": "dragTo", "x": .2, "y": .3, "toX": .8, "toY": .9, "durationMs": 250, "button": "left"},
        ])

    def test_task_clock_does_not_assume_clock_sync(self):
        context = Context(dict(taskToken="task", generation=2, nowMs=100, expiresAtMs=900, active=True), received=2000)
        self.assertAlmostEqual(context.host_now(2000.2), 300)
        envelope = context.envelope("session", 1, dict(type="releaseAll"), now=2000.2)
        self.assertAlmostEqual(envelope["expiresAtMs"], 800)
        self.assertFalse(context.active(2000.9))
        with self.assertRaises(ValueError): context.envelope("s", 2, {}, now=2001)

    def test_queue_is_bounded(self):
        controls = Controls(["releaseAll"])
        for _ in range(32): controls.releaseAll()
        with self.assertRaises(ValueError): controls.releaseAll()

    def test_text_snapshots_and_instructions_match_page_limits(self):
        self.assertEqual(agent_text("a\r\nb\tc\x07"), "a\nb c ")
        self.assertEqual(len(agent_text("x" * 1200)), 1000)
        self.assertEqual(len(agent_text("\U0001F600" * 600)), 500)  # two browser units each
        controls = Controls([], "Keep your distance")
        self.assertEqual(controls.instruction, "Keep your distance")
        controls.say("I", final=False)
        controls.say("I will")
        self.assertEqual(controls.texts, [("I", False), ("I will", True)])
        with self.assertRaises(ValueError): controls.say("x", final="yes")
        message = dict(v=VERSION, sessionId="s", type="instruction", id=1, text="Dodge\nmore")
        self.assertEqual(instruction_from(message, "s"), dict(id=1, text="Dodge\nmore"))
        for bad in (dict(message, sessionId="t"), dict(message, id=0), dict(message, id=True), dict(message, text="x" * 501),
                    dict(message, text="\x00"), dict(message, extra=1)):
            with self.assertRaises(ValueError): instruction_from(bad, "s")

    def test_policy_decision_reports_are_validated(self):
        controls = Controls([])
        controls.decision(10.0, 120, encode_ms=12, wait_ms=0)
        self.assertEqual(controls.decisions, [dict(observed_at=10.0, model_ms=120.0, stages=dict(encode_ms=12.0, wait_ms=0.0))])
        for args, stages in (((10.0, -1), {}), ((10.0, float("nan")), {}), ((10.0, True), {}), ((10.0, 1), dict(encode_ms="2"))):
            with self.subTest(args=args, stages=stages), self.assertRaises(ValueError):
                controls.decision(*args, **stages)
        for _ in range(3):
            controls.decision(10.0, 1)
        with self.assertRaises(ValueError):
            controls.decision(10.0, 1)

    def test_runner_timing_separates_model_stages_and_unexplained_time(self):
        timing = RunnerTiming(target_hz=5)
        for index in range(11):
            timing.frame(index * .2)
        timing.decision(.15, .05, 50, implicit=True)
        for index in range(6):
            timing.decision(1 + index * .3, .9 + index * .3, 200, dict(encode_ms=20, wait_ms=10))
        timing.decision(3, 2.9, 50, implicit=True)
        summary = timing.summary(3)
        self.assertEqual((summary["decision_source"], summary["decisions"], summary["decisions_hz"]), ("policy", 6, 3.3))
        self.assertEqual((summary["cycle_ms_p50"], summary["model_ms_p50"], summary["unexplained_ms_p50"]), (300.0, 200.0, 70.0))
        self.assertEqual((summary["stages_ms_p50"], summary["observation_age_ms_p50"]), (dict(encode_ms=20.0, wait_ms=10.0), 100.0))
        self.assertEqual([code for code, _ in timing.warnings(summary, 10)], ["video_starved", "time_outside_model", "below_target"])
        self.assertEqual(timing.warnings(summary, 1)[0][0], "time_outside_model", "no video warning while the stream starts")
        silent = RunnerTiming().summary(3)
        self.assertEqual((silent["decision_source"], silent["decisions_hz"]), ("not reported", None))

    def test_far_model_endpoint_is_reported(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertLess(model_round_trip_ms(lambda: None), 10)
            self.assertEqual(printed.getvalue(), "")
            self.assertGreaterEqual(model_round_trip_ms(lambda: time.sleep(.012), samples=3), 10)
        self.assertEqual(json.loads(printed.getvalue())["state"], "model_endpoint_far")

    def test_secure_origins(self):
        self.assertEqual(origin("http://localhost:3016/"), "http://localhost:3016")
        self.assertEqual(origin("https://agentnumber.one"), "https://agentnumber.one")
        for bad in ("http://public.example", "https://user@site.example", "https://site.example/path", "null"):
            with self.assertRaises(ValueError): origin(bad)


def video_packet(sequence, timestamp, data, marker=0):
    packet = RtpPacket(payload_type=96, sequence_number=sequence, timestamp=timestamp, marker=marker)
    packet._data = data
    return packet


class LowDelayTests(unittest.TestCase):
    def test_frame_is_released_on_its_last_packet(self):
        prompt, stock = PromptJitterBuffer(capacity=128, is_video=True), JitterBuffer(capacity=128, is_video=True)
        for buffer in (prompt, stock):
            self.assertEqual(buffer.add(video_packet(10, 1000, b"a")), (False, None))
        # aiortc alone keeps the finished frame until the next frame starts.
        self.assertEqual(stock.add(video_packet(11, 1000, b"b", marker=1)), (False, None))
        frame = prompt.add(video_packet(11, 1000, b"b", marker=1))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"ab", 1000))
        # The next frame starts cleanly, and a one-packet frame is released at once.
        frame = prompt.add(video_packet(12, 4000, b"c", marker=1))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"c", 4000))
        # A late copy of a packet that already left is ignored.
        self.assertEqual(prompt.add(video_packet(11, 1000, b"b", marker=1)), (False, None))

    def test_frame_waits_for_a_missing_packet_in_any_arrival_order(self):
        buffer = PromptJitterBuffer(capacity=128, is_video=True)
        self.assertEqual(buffer.add(video_packet(65534, 1000, b"a")), (False, None))
        self.assertEqual(buffer.add(video_packet(0, 1000, b"c", marker=1)), (False, None))
        frame = buffer.add(video_packet(65535, 1000, b"b"))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"abc", 1000))

    def test_frame_without_a_marker_is_released_the_original_way(self):
        buffer = PromptJitterBuffer(capacity=128, is_video=True)
        self.assertEqual(buffer.add(video_packet(1, 1000, b"a")), (False, None))
        self.assertEqual(buffer.add(video_packet(2, 1000, b"b")), (False, None))
        frame = buffer.add(video_packet(3, 4000, b"c"))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"ab", 1000))
        frame = buffer.add(video_packet(4, 4000, b"d", marker=1))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"cd", 4000))

    def test_padding_after_a_frame_is_dropped_not_decoded_as_an_empty_frame(self):
        buffer = PromptJitterBuffer(capacity=128, is_video=True)
        self.assertEqual(buffer.add(video_packet(1, 1000, b"a", marker=1))[1].data, b"a")
        # Two padding packets with the old frame's timestamp, then a one-packet frame.
        self.assertEqual(buffer.add(video_packet(2, 1000, b"")), (False, None))
        self.assertEqual(buffer.add(video_packet(3, 1000, b"")), (False, None))
        frame = buffer.add(video_packet(4, 4000, b"b", marker=1))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"b", 4000))
        # Padding that ends on a marker of its own is dropped the same way.
        self.assertEqual(buffer.add(video_packet(5, 4000, b"", marker=1)), (False, None))
        frame = buffer.add(video_packet(6, 7000, b"c", marker=1))[1]
        self.assertEqual((frame.data, frame.timestamp), (b"c", 7000))

    def test_frame_larger_than_the_stock_buffer_is_put_together(self):
        # A full picture of a detailed game took about 226 packets; aiortc's buffer holds 128.
        # There only the tail of the frame comes out, and aiortc asks for another full picture.
        for size, whole in ((128, False), (FRAME_PACKETS, True)):
            buffer = PromptJitterBuffer(capacity=size, is_video=True)
            results = [buffer.add(video_packet(index, 1000, b"x", marker=int(index == 225))) for index in range(226)]
            self.assertEqual(len(results[-1][1].data) == 226, whole)
            self.assertEqual(any(pli for pli, _ in results), not whole)

    def test_lost_packet_holds_the_video_for_a_third_of_a_second_at_most(self):
        buffer = PromptJitterBuffer(capacity=FRAME_PACKETS, is_video=True)
        sequence, arrived, asked = 65500, [], []
        for number in range(40):
            for index in range(10):
                # Both counters wrap in this run. One packet of frame 10 never arrives.
                if (number, index) != (10, 5):
                    pli, frame = buffer.add(video_packet(sequence & 0xFFFF, (2**32 - 30_000 + number * 3000) & 0xFFFFFFFF, b"x", marker=int(index == 9)))
                    if pli:
                        asked.append(number)
                    if frame:
                        arrived.append((number, (frame.timestamp - 2**32 + 30_000 & 0xFFFFFFFF) // 3000))
                sequence += 1
        self.assertEqual([frame for _, frame in arrived], [n for n in range(40) if n != 10])
        self.assertEqual(asked, [20])
        self.assertEqual(arrived[-1], (39, 39))

    def test_same_machine_feedback_allows_a_high_rate_from_the_first_packet(self):
        # The browser spaces a frame's packets by this figure, so it stays well clear of the page's 8 Mbps video ceiling.
        self.assertGreaterEqual(SAME_MACHINE_BITRATE, 10 * 8_000_000)
        feedback = SameMachineBitrate()
        packet = dict(abs_send_time=1, payload_size=1200)
        # aiortc alone stays silent for 3 seconds; a browser trusts this figure only at the start.
        self.assertEqual(feedback.add(arrival_time_ms=5000, ssrc=7, **packet), (SAME_MACHINE_BITRATE, [7]))
        self.assertIsNone(feedback.add(arrival_time_ms=5400, ssrc=8, **packet))
        self.assertIsNone(feedback.add(arrival_time_ms=5999, ssrc=7, **packet))
        self.assertEqual(feedback.add(arrival_time_ms=6000, ssrc=7, **packet), (SAME_MACHINE_BITRATE, [7, 8]))
        # A clock that steps back must not silence it.
        self.assertEqual(feedback.add(arrival_time_ms=100, ssrc=7, **packet), (SAME_MACHINE_BITRATE, [7, 8]))


class PathBitrateTests(unittest.TestCase):
    """PathBitrate against a simulated link: 60 frames a second from a sender that obeys each figure."""

    def stream(self, seconds, link, jitter=0, ceiling=24_000_000, start_ms=0, feedback=None):
        """link(ms) is the rate at that time. Returns the estimator and, for each second, (allowed, longest queue ms)."""
        feedback = feedback or PathBitrate()
        random = Random(1)
        rate, free, last, seen, pending, log = 300_000, 0.0, 0.0, 0, [], []
        for tick in range(int(seconds * 60)):
            now = tick * 1000 / 60
            while pending and pending[0][0] <= now:
                rate = min(ceiling, pending.pop(0)[1])
            if len(log) <= now // 1000:
                log.append([rate, 0.0])
            for index in range(max(1, round(rate / 60 / 9600))):
                sent = now + index * .1
                free = max(free, sent) + 9600 * 1000 / link(now)
                last = max(last, free + 10 + random.random() * jitter)
                figure = feedback.add(abs_send_time=int((start_ms + sent) * 262.144) & 0xFFFFFF,
                                      arrival_time_ms=10**12 + round(last), payload_size=1200, ssrc=7)
                if figure:
                    self.assertEqual(figure[1], [7])
                    pending.append((last + 10, figure[0]))
                log[-1] = [rate, max(log[-1][1], free - sent)]
        return feedback, log

    def test_first_packet_opens_the_full_rate(self):
        feedback = PathBitrate()
        packet = dict(payload_size=1200, ssrc=7)
        self.assertEqual(feedback.add(abs_send_time=0, arrival_time_ms=5000, **packet), (SAME_MACHINE_BITRATE, [7]))
        self.assertIsNone(feedback.add(abs_send_time=262, arrival_time_ms=5001, **packet))

    def test_fast_link_is_never_held_back(self):
        # Late packets are not a full link. The sender's 24-bit clock wraps in the middle of this run.
        for jitter in (0, 40):
            feedback, log = self.stream(12, lambda ms: 100_000_000, jitter, start_ms=58_000)
            self.assertEqual(feedback.allowed, SAME_MACHINE_BITRATE)
            self.assertTrue(all(rate == 24_000_000 for rate, _ in log[1:]))

    def test_full_link_is_followed_without_a_standing_queue(self):
        _, log = self.stream(60, lambda ms: 5_000_000)
        settled = log[15:]
        self.assertLess(max(queue for _, queue in settled), 300)
        self.assertGreater(sum(rate for rate, _ in settled) / len(settled), 3_500_000)

    def test_full_rate_returns_after_the_link_recovers(self):
        feedback, log = self.stream(60, lambda ms: 4_000_000 if 20_000 < ms < 35_000 else 50_000_000)
        self.assertLess(log[30][0], 5_000_000)
        self.assertEqual(log[58][0], 24_000_000)
        self.assertEqual(feedback.allowed, SAME_MACHINE_BITRATE)

    def test_clock_jump_is_not_a_queue(self):
        feedback = PathBitrate()
        for step in range(400):
            # Ten seconds in, this machine's clock jumps ahead by a minute.
            feedback.add(abs_send_time=int(step * 50 * 262.144) & 0xFFFFFF,
                         arrival_time_ms=10**12 + step * 50 + (60_000 if step > 200 else 0), payload_size=1200, ssrc=7)
        self.assertEqual(feedback.allowed, SAME_MACHINE_BITRATE)

    def test_figure_never_falls_below_the_floor(self):
        feedback, _ = self.stream(20, lambda ms: 60_000)
        self.assertGreaterEqual(feedback.allowed, PATH_FLOOR_BITRATE)


class MovingVideo(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.counter = 0

    async def recv(self):
        frame = await super().recv()
        self.counter += 1
        # Change luminance every frame; preserve valid YUV chroma planes.
        frame.planes[0].update(bytes([32 + self.counter % 100]) * frame.planes[0].buffer_size)
        frame.planes[1].update(bytes([128]) * frame.planes[1].buffer_size)
        frame.planes[2].update(bytes([128]) * frame.planes[2].buffer_size)
        return frame


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_configured_age_drops_slow_result_without_disconnecting(self):
        sent = []

        def policy(frame, controls):
            time.sleep(.08)
            controls.mouseDown(.1, .2)

        class Channel:
            readyState = "open"
            bufferedAmount = 0
            def send(self, raw): sent.append(json.loads(raw))

        agent = AgentSession(policy, max_frame_age_ms=30)
        agent.session_id, agent.validated = "test", True
        agent.channels = {"motion": Channel(), "actions": Channel()}
        agent.context = Context(dict(taskToken="task", generation=1, active=True, nowMs=100, expiresAtMs=1000, capabilities=["mouseDown"]))
        agent.latest = (1, object(), time.monotonic(), agent.context.identity)
        try:
            await asyncio.sleep(.15)
            self.assertEqual(sent, [])
            self.assertEqual(agent.stale_decisions, 1)
            self.assertFalse(agent.closed)
        finally:
            await agent.close()

    async def test_only_explicit_inference_timeout_closes_peer(self):
        def policy(frame, controls):
            time.sleep(.08)
            controls.mouseDown(.1, .2)

        agent = AgentSession(policy, inference_timeout_ms=25)
        agent.session_id, agent.validated = "test", True
        agent.context = Context(dict(taskToken="task", generation=1, active=True, nowMs=100, expiresAtMs=1000, capabilities=["mouseDown"]))
        agent.latest = (1, object(), time.monotonic(), agent.context.identity)
        try:
            await asyncio.sleep(.12)
            self.assertTrue(agent.closed)
            self.assertEqual(agent.sequence, 0)
        finally:
            await agent.close()

    async def test_cadence_keeps_only_latest_frame_and_one_inflight_call(self):
        frames = []

        def policy(frame, controls):
            frames.append(frame)
            time.sleep(.03)

        agent = AgentSession(policy, decision_interval_ms=100)
        agent.session_id, agent.validated = "test", True
        agent.context = Context(dict(taskToken="task", generation=1, active=True, nowMs=100, expiresAtMs=1000, capabilities=[]))
        agent.latest = (1, "first", time.monotonic(), agent.context.identity)
        try:
            await asyncio.sleep(.05)
            agent.latest = (2, "superseded", time.monotonic(), agent.context.identity)
            await asyncio.sleep(.01)
            agent.latest = (3, "latest", time.monotonic(), agent.context.identity)
            await asyncio.sleep(.11)
            self.assertEqual(frames, ["first", "latest"])
            self.assertFalse(agent.closed)
        finally:
            await agent.close()

    async def test_repeat_ticks_keep_frame_identity_and_stop_when_video_is_stale(self):
        observations = []
        repeated = threading.Event()

        def policy(frame, controls):
            observations.append(controls.observation)
            if len(observations) >= 2:
                repeated.set()

        agent = AgentSession(policy, decision_interval_ms=10, max_frame_age_ms=400,
                             repeat_latest_frame=True)
        agent.session_id, agent.validated = "test", True
        agent.context = Context(dict(taskToken="task", generation=1, active=True,
                                     nowMs=100, expiresAtMs=1000, capabilities=[]))
        received = time.monotonic()
        agent.latest = (1, object(), received, agent.context.identity)
        try:
            self.assertTrue(await asyncio.to_thread(repeated.wait, .4))
            self.assertEqual([observation[1:] for observation in observations[:2]],
                             [(1, received), (1, received)])
            agent.latest = (2, object(), time.monotonic() - 1, agent.context.identity)
            await asyncio.sleep(.05)
            self.assertTrue(all(observation[1] == 1 for observation in observations))
        finally:
            await agent.close()

    async def test_reported_decisions_replace_policy_call_counts(self):
        reported = threading.Event()

        def policy(frame, controls):
            if controls.observation[1] == 1 and not reported.is_set():
                controls.decision(controls.observation[2], 40, encode_ms=5)
                reported.set()

        agent = AgentSession(policy, decision_interval_ms=10, repeat_latest_frame=True)
        agent.session_id, agent.validated = "test", True
        agent.context = Context(dict(taskToken="task", generation=1, active=True,
                                     nowMs=100, expiresAtMs=1000, capabilities=[]))
        agent.latest = (1, object(), time.monotonic(), agent.context.identity)
        try:
            self.assertTrue(await asyncio.to_thread(reported.wait, .4))
            await asyncio.sleep(.05)
            summary = agent.timing_summary()
            self.assertEqual((summary["decision_source"], summary["decisions"], summary["model_ms_p50"]), ("policy", 1, 40.0))
            self.assertEqual(summary["stages_ms_p50"], dict(encode_ms=5.0))
        finally:
            await agent.close()

    async def test_slow_result_crossing_task_change_is_dropped(self):
        entered = threading.Event()
        sent = []

        def policy(frame, controls):
            entered.set()
            time.sleep(.08)
            controls.mouseDown(.1, .2)

        class Channel:
            readyState = "open"
            bufferedAmount = 0
            def send(self, raw): sent.append(json.loads(raw))

        agent = AgentSession(policy)
        agent.session_id, agent.validated = "test", True
        agent.channels = {"motion": Channel(), "actions": Channel()}
        agent.context = Context(dict(taskToken="old", generation=1, active=True, nowMs=100, expiresAtMs=1000, capabilities=["mouseDown"]))
        agent.latest = (1, object(), time.monotonic(), agent.context.identity)
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, .5))
            agent.context = Context(dict(taskToken="new", generation=1, active=True, nowMs=200, expiresAtMs=1000, capabilities=["mouseDown"]))
            await asyncio.sleep(.12)
            self.assertEqual(sent, [])
            self.assertEqual(agent.stale_decisions, 1)
        finally:
            await agent.close()

    async def test_input_sequence_is_global_across_channels(self):
        sent = []

        def policy(frame, controls):
            controls.moveTo(.1, .2)
            controls.mouseDown(.3, .4)
            controls.mouseUp(.3, .4)
            controls.moveTo(.5, .6)
            controls.mouseMove(40, -3)

        class Channel:
            readyState = "open"
            bufferedAmount = 0
            def __init__(self, label): self.label = label
            def send(self, raw): sent.append((self.label, json.loads(raw)))

        agent = AgentSession(policy)
        agent.session_id, agent.validated = "test", True
        agent.channels = {label: Channel(label) for label in ("motion", "actions")}
        agent.context = Context(dict(taskToken="task", generation=1, active=True, nowMs=100, expiresAtMs=1000, capabilities=["mouseDown", "mouseUp", "moveTo", "mouseMove"]))
        agent.latest = (1, object(), time.monotonic(), agent.context.identity)
        try:
            await asyncio.sleep(.08)
            # The relative mouseMove rides the reliable actions channel: a lost delta cannot be corrected later.
            self.assertEqual([(label, value["sequence"]) for label, value in sent], [("motion", 1), ("actions", 2), ("actions", 3), ("motion", 4), ("actions", 5)])
            self.assertEqual(sent[-1][1]["action"], {"type": "mouseMove", "dx": 40, "dy": -3})
        finally:
            await agent.close()

    async def test_websocket_requires_origin_token_and_single_peer(self):
        client = TestClient(TestServer(make_app("http://localhost:3016", "x" * 24, lambda f, c: None)))
        await client.start_server()
        try:
            for headers, path in (({}, "/control?token=" + "x" * 24), ({"Origin": "http://evil.example"}, "/control?token=" + "x" * 24), ({"Origin": "http://localhost:3016"}, "/control?token=bad")):
                with self.assertRaises(WSServerHandshakeError): await client.ws_connect(path, headers=headers)
            socket = await client.ws_connect("/control?token=" + "x" * 24, headers={"Origin": "http://localhost:3016"})
            with self.assertRaises(WSServerHandshakeError):
                await client.ws_connect("/control?token=" + "x" * 24, headers={"Origin": "http://localhost:3016"})
            # Old JPEG/action WS messages are rejected, not silently accepted.
            await socket.send_json(dict(type="frame", v=VERSION, sessionId="s"))
            await socket.receive(timeout=2)
            self.assertTrue(socket.closed or (await socket.receive(timeout=2)).type.name == "CLOSED")
        finally:
            await client.close()

    async def test_low_delay_settings_leave_an_unconnected_peer_alone(self):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            self.assertEqual(release_frames_promptly(peer), 0)
            peer.addTransceiver("audio", direction="recvonly")
            peer.addTransceiver("video", direction="recvonly")
            self.assertEqual(release_frames_promptly(peer), 1)
            self.assertEqual(release_frames_promptly(peer), 1)
            audio, video = (transceiver.receiver for transceiver in peer.getTransceivers())
            self.assertNotIsInstance(getattr(audio, "_RTCRtpReceiver__jitter_buffer"), PromptJitterBuffer)
            self.assertEqual(getattr(video, "_RTCRtpReceiver__jitter_buffer").capacity, FRAME_PACKETS)
            self.assertIsInstance(getattr(video, "_RTCRtpReceiver__jitter_buffer"), PromptJitterBuffer)
            # No path yet: it is not known to be this machine, so aiortc's estimate stays.
            self.assertFalse(same_machine(peer))
            self.assertFalse(lift_same_machine_limit(peer))
            self.assertNotIsInstance(getattr(video, "_RTCRtpReceiver__remote_bitrate_estimator"), SameMachineBitrate)
            # A path that is not this machine gets the limit that watches for a queue; audio is left alone.
            self.assertEqual(open_video_bitrate(peer), (False, True))
            self.assertIsInstance(getattr(video, "_RTCRtpReceiver__remote_bitrate_estimator"), PathBitrate)
            self.assertNotIsInstance(getattr(audio, "_RTCRtpReceiver__remote_bitrate_estimator"), PathBitrate)
        finally:
            await peer.close()

    async def test_real_encoded_video_decodes_before_ready_and_policy_input(self):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        def slow_policy(frame, controls):
            controls.show_model_input(frame.reformat(width=32, height=18, format="rgb24"))
            time.sleep(.6)
            controls.mouseDown(.3, .7)
            controls.mouseUp(.3, .7)
        agent = AgentSession(slow_policy)
        agent.runner_key = Ed25519PrivateKey.generate()
        motion = peer.createDataChannel("motion", ordered=False, maxRetransmits=0)
        actions = peer.createDataChannel("actions", ordered=True)
        peer.addTransceiver(MovingVideo(), direction="sendonly")
        ready = asyncio.Event()
        got_input = asyncio.Event()
        observed = []
        got_proof = asyncio.Event()
        challenge = str(uuid.uuid4())
        sid = "loopback-test"

        def send(kind, **fields):
            actions.send(json.dumps(dict(v=VERSION, sessionId=sid, type=kind, **fields)))

        @actions.on("message")
        def receive(raw):
            value = json.loads(raw)
            observed.append(value)
            if value["type"] == "ready":
                self.assertGreaterEqual(value["decodedFrames"], 2)
                self.assertGreater(value["videoTime"], 0)
                send("runner-challenge", challenge=challenge)
                send("validated")
                ready.set()
            if value["type"] == "input" and value["action"]["type"] == "mouseUp":
                got_input.set()
            if value["type"] == "runner-proof": got_proof.set()

        async def contexts():
            while True:
                if actions.readyState == "open":
                    now = time.monotonic() * 1000
                    send("context", nonce="nonce", taskToken="task-a", generation=1, active=True,
                         nowMs=now, expiresAtMs=now + 1000, capabilities=["mouseDown", "mouseUp", "releaseAll"])
                await asyncio.sleep(.1)

        ticker = None
        try:
            await agent.signal(dict(v=VERSION, sessionId=sid, type="hello"))
            await peer.setLocalDescription(await peer.createOffer())
            answer = await agent.signal(dict(v=VERSION, sessionId=sid, type="offer", sdp=peer.localDescription.sdp))
            await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))
            ticker = asyncio.create_task(contexts())
            await asyncio.wait_for(ready.wait(), 10)
            await asyncio.wait_for(got_input.wait(), 5)
            self.assertFalse(got_proof.is_set(), "the runner must wait for validated video")
            send("runner-challenge", challenge=challenge)
            await asyncio.wait_for(got_proof.wait(), 3)
            proof = next(v for v in observed if v["type"] == "runner-proof")
            self.assertEqual((proof["sessionId"], proof["challenge"]), (sid, challenge))
            agent.runner_key.public_key().verify(bytes.fromhex(proof["signature"]),
                ("ano-runner-proof-v1\n" + challenge).encode())
            commands = [v for v in observed if v["type"] == "input"][:2]
            self.assertEqual([v["action"] for v in commands], [
                dict(type="mouseDown", x=.3, y=.7, button="left"),
                dict(type="mouseUp", x=.3, y=.7, button="left"),
            ])
            self.assertTrue(all(v["taskToken"] == "task-a" for v in commands))
            self.assertTrue(agent.validated)
            # Each frame is decoded on its last packet; both peers are on this machine, so
            # bitrate feedback no longer holds the video down.
            self.assertTrue(agent.prompt_frames)
            receiver = agent.pc.getTransceivers()[0].receiver
            self.assertIsInstance(getattr(receiver, "_RTCRtpReceiver__jitter_buffer"), PromptJitterBuffer)
            self.assertTrue(same_machine(agent.pc))
            self.assertIsInstance(getattr(receiver, "_RTCRtpReceiver__remote_bitrate_estimator"), SameMachineBitrate)
            # A model slower than 500 ms remains connected while the decoder
            # continuously drains moving frames; no old SDK deadline applies.
            self.assertGreaterEqual(agent.frames, 10)
            self.assertIsNotNone(agent.policy_input)
            self.assertEqual((agent.model_input[1].width, agent.model_input[1].height), (32, 18))
            self.assertGreaterEqual(agent.last_policy_ms, 500)
            observer = LiveView()
            observer.attach(agent)
            self.assertEqual(observer.state()["input_kind"], "model")
            self.assertGreater(observer.state()["received_fps"], 0)
            self.assertFalse(motion.ordered)
            print(json.dumps(dict(test="aiortc_loopback", decodedFrames=agent.frames,
                                  firstDecodedFrameMs=round((agent.first_frame_at - agent.started_at) * 1000, 1),
                                  actions=[v["action"]["type"] for v in commands])))
        finally:
            if ticker:
                ticker.cancel()
                await asyncio.gather(ticker, return_exceptions=True)
            await agent.close()
            await peer.close()

    async def test_text_channel_opens_only_when_advertised_and_carries_instruction_and_text(self):
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        seen = []

        def policy(frame, controls):
            seen.append(controls.instruction)
            if controls.instruction:
                controls.say("Moving " + controls.instruction.lower(), final=False)
                controls.say("Moving " + controls.instruction.lower())

        agent = AgentSession(policy)
        peer.createDataChannel("motion", ordered=False, maxRetransmits=0)
        actions = peer.createDataChannel("actions", ordered=True)
        peer.addTransceiver(MovingVideo(), direction="sendonly")
        sid = "text-loopback"
        opened, got_text = asyncio.Event(), asyncio.Event()
        texts, channels = [], []
        features = []

        def send(kind, **fields):
            actions.send(json.dumps(dict(v=VERSION, sessionId=sid, type=kind, **fields)))

        @actions.on("message")
        def receive(raw):
            if json.loads(raw)["type"] == "ready":
                send("validated")

        @peer.on("datachannel")
        def on_channel(channel):
            channels.append(channel)
            self.assertEqual((channel.label, channel.ordered, channel.maxRetransmits), ("text", True, None))

            @channel.on("message")
            def on_text(raw):
                value = json.loads(raw)
                texts.append(value)
                if value["final"]:
                    got_text.set()
            opened.set()

        async def contexts():
            while True:
                if actions.readyState == "open":
                    now = time.monotonic() * 1000
                    send("context", nonce="nonce", taskToken="task", generation=1, active=True, nowMs=now,
                         expiresAtMs=now + 1000, capabilities=["mouseDown"], **({"features": features} if features else {}))
                await asyncio.sleep(.05)

        ticker = None
        try:
            await agent.signal(dict(v=VERSION, sessionId=sid, type="hello"))
            await peer.setLocalDescription(await peer.createOffer())
            answer = await agent.signal(dict(v=VERSION, sessionId=sid, type="offer", sdp=peer.localDescription.sdp))
            await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))
            ticker = asyncio.create_task(contexts())
            await asyncio.sleep(.6)
            self.assertEqual(channels, [])  # old pages never see the channel
            features.append("text")
            await asyncio.wait_for(opened.wait(), 5)
            text = channels[0]
            while text.readyState != "open":
                await asyncio.sleep(.01)
            text.send(json.dumps(dict(v=VERSION, sessionId=sid, type="instruction", id=1, text="Left")))
            text.send(json.dumps(dict(v=VERSION, sessionId=sid, type="instruction", id=1, text="replayed id")))
            await asyncio.wait_for(got_text.wait(), 5)
            self.assertEqual(agent.instruction, dict(id=1, text="Left"))
            self.assertIn("Left", seen)
            self.assertEqual(texts[-1], dict(v=VERSION, sessionId=sid, type="text", utterance=1, text="Moving left", final=True))
            self.assertEqual(len(channels), 1)
            self.assertFalse(agent.closed)
        finally:
            if ticker:
                ticker.cancel()
                await asyncio.gather(ticker, return_exceptions=True)
            await agent.close()
            await peer.close()


class LiveViewTests(unittest.IsolatedAsyncioTestCase):
    async def test_observer_serves_distinct_frames_metrics_and_rejects_remote_access(self):
        from aiohttp import web
        now = time.monotonic()
        received = av.VideoFrame.from_ndarray(numpy.full((16, 32, 3), [220, 20, 20], dtype=numpy.uint8), format="rgb24")
        processed = av.VideoFrame.from_ndarray(numpy.full((8, 16, 3), [20, 20, 220], dtype=numpy.uint8), format="rgb24")
        observer = LiveView()
        session = SimpleNamespace(latest=(9, received, now, None), policy_input=(7, received, now-.2, None), model_input=None,
            closed=False, pc=SimpleNamespace(connectionState="connected"), validated=True,
            context=SimpleNamespace(active=lambda: True), frame_times=deque([now-.1, now]),
            decision_times=deque([now-1, now]), last_policy_ms=123, sequence=4, stale_decisions=2,
            input_selected_at=now-.2, session_id="test-session", timing=RunnerTiming(), active_since=now-6)
        session.timing_summary = session.timing.summary
        for index in range(6):
            session.timing.frame(now - 1 + index * .2)
            session.timing.decision(now - 1 + index * .2, now - 1.1 + index * .2, 100, dict(encode_ms=10))
        observer.attach(session)
        app = web.Application()
        observer.install(app)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/live")
            self.assertEqual(response.status, 200)
            self.assertIn("Policy input", await response.text())
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            state = await (await client.get("/live/state")).json()
            self.assertEqual((state["received_frame"], state["last_model_frame"], state["input_kind"]), (9, 7, "policy"))
            self.assertEqual((state["last_policy_ms"], state["commands_queued"]), (123, 4))
            self.assertEqual((state["timing"]["decisions_hz"], state["timing"]["unexplained_ms_p50"]), (5.0, 90.0))
            self.assertEqual(len(state["latency_warnings"]), 2, "video starved and time outside the model")
            session.model_input = (7, processed, now-.2, None)
            response = await client.get("/live/input.png")
            self.assertEqual(response.headers["X-Frame-Id"], "7")
            image = next(av.open(io.BytesIO(await response.read())).decode(video=0))
            self.assertEqual((image.width, image.height), (16, 8))
            pixels = image.to_ndarray(format="rgb24")
            self.assertTrue(numpy.all(pixels == [20, 20, 220]), "show the actual processed pixels losslessly")
            session.latest = (10, received, now, None)
            state = await (await client.get("/live/state")).json()
            self.assertEqual((state["received_frame"], state["last_model_frame"], state["input_kind"]), (10, 7, "model"))
            for path in ("/live", "/live/state", "/live/input.png", "/live/received.png"):
                self.assertEqual((await client.get(path, headers={"Host": "public.example"})).status, 403)
                self.assertEqual((await client.get(path, headers={"Origin": "https://evil.example"})).status, 403)
            with self.assertRaises(web.HTTPForbidden):
                observer.local_only(SimpleNamespace(host="localhost:8765", remote="10.0.0.2", headers={}))
            observer.attach(SimpleNamespace(**{**session.__dict__, "latest": None, "policy_input": None, "model_input": None}))
            self.assertEqual((await client.get("/live/input.png")).status, 404)
        finally:
            await client.close()

    async def test_reference_viewer_is_opt_in(self):
        for enabled, status in ((False, 404), (True, 200)):
            client = TestClient(TestServer(make_app("http://localhost:3016", "x"*24, lambda f,c: None, live_view=enabled)))
            await client.start_server()
            try:
                self.assertEqual((await client.get("/live")).status, status)
            finally:
                await client.close()


if __name__ == "__main__":
    unittest.main()
