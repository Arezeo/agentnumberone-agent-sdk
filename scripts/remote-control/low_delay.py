"""Receive-side settings that keep the agent's picture fresh.

aiortc is built for calls over the internet. An agent watches a game, often with the browser
on the same machine, and two of aiortc's defaults make its picture late (measured on
Voxelcraft, 2026-12-10: about 3 frames a second and 0.3 s of delay for the first minutes).

1. Frame release. aiortc's JitterBuffer treats a frame as complete only when a packet of the
   NEXT frame arrives, so every frame waits one frame gap before it is decoded: 33 ms at 30
   frames a second, and far longer while the sender is dropping frames. A video sender marks
   the last packet of each frame (the RTP marker bit), so PromptJitterBuffer releases a frame
   as soon as that packet is in and nothing before it is missing. A frame whose marker packet
   is lost or late is still released the original way.

2. Bitrate feedback. aiortc tells the sender how fast it may send (REMB). It says nothing for
   the first 3 seconds and then never allows much more than it is receiving right now, so a
   browser that starts low (Chromium: 0.3 Mbps) climbs over minutes and drops frames
   meanwhile. When the browser's video never leaves this machine there is no network to
   protect, so SameMachineBitrate allows a high rate from the first packet. A browser trusts
   that figure only in its first seconds, which is why it has to come at once. Only this
   side can tell: the page's address for the agent may be a tunnel or a proxy, while the
   connected media path shows both ends.

   From another machine there is a network to protect, but aiortc's figure protects it far too
   well: between a laptop and a GPU host 9 ms away it stayed at 0.2-2 Mbps for minutes
   (2026-12-07). PathBitrate starts as high as on the same machine and comes down only while
   packets really are queueing on the way. The page's own video ceiling is then the limit.

3. Frame size. aiortc's buffer holds 128 packets, about 150 kB. A larger frame can never be put
   together: aiortc drops it and asks for a full picture, which is larger still, and the video
   stops for good. Full pictures of a detailed game at 1280x720 took about 226 packets
   (2026-12-11), so PromptJitterBuffer holds 1024. With that much room a packet that never
   arrives could hold the video for a second, so it gives up on one after 0.3 s.

These reach into aiortc 1.15 internals (pinned in requirements.txt). If a different version
keeps them elsewhere, each function leaves aiortc as it is and says so in its return value.
"""
from collections import deque
import ipaddress

from aiortc.jitterbuffer import JitterBuffer, JitterFrame

# Far above every video ceiling the page uses (8 Mbps), so this feedback never limits a same-machine stream.
# The browser also spaces a frame's packets by this figure: it sends about 63 kB at once and the rest of a
# larger frame after a wait that was about 13 ms at 20 Mbps and about 5 ms at 100 Mbps.
SAME_MACHINE_BITRATE = 100_000_000

# PathBitrate. The wait in a queue on the way is measured over short windows. A window counts only its quickest
# packet, so one late packet or an uneven Wi-Fi moment is not mistaken for a full link.
PATH_FLOOR_BITRATE = 300_000
_WINDOW_MS = 100
_QUEUE_MS = 50
_LONG_QUEUE_MS = 200
_BASE_WINDOWS = 300

FRAME_PACKETS = 1024
_LOST_AFTER = 27_000  # 0.3 s on the 90 kHz video clock

_JITTER = "_RTCRtpReceiver__jitter_buffer"
_ESTIMATOR = "_RTCRtpReceiver__remote_bitrate_estimator"


class PromptJitterBuffer(JitterBuffer):
    """aiortc's video frame buffer, releasing each frame on its last packet, with room for large frames."""

    def add(self, packet):
        pli, frame = super().add(packet)
        if frame is None and not pli and self._give_up(packet.timestamp):
            return True, self._remove_frame(packet.sequence_number)
        return pli, frame

    def _give_up(self, newest):
        """Drop the frame whose missing packet holds back 0.3 s of video. True when one was dropped."""
        missing = None
        for count in range(self.capacity):
            packet = self._packets[(self._origin + count) % self._capacity]
            if packet is None:
                missing = count if missing is None else missing
            else:
                waited = (newest - packet.timestamp) & 0xFFFFFFFF
                if not _LOST_AFTER < waited < 1 << 31:
                    return False
                if missing is not None:
                    break
        else:
            return False
        self.smart_remove(missing + 1)
        return True

    def _remove_frame(self, sequence_number):
        while True:
            frame = self._prompt_frame() or super()._remove_frame(sequence_number)
            # Padding sent after a frame's last packet carries that frame's timestamp and no
            # data. aiortc would have folded it into the frame; here the frame has already
            # gone, so the padding is dropped rather than decoded as an empty frame.
            if frame is None or frame.data:
                return frame

    def _prompt_frame(self):
        packets = []
        timestamp = None
        for count in range(self.capacity):
            packet = self._packets[(self._origin + count) % self._capacity]
            if packet is None:
                return None  # a packet of this frame is still missing
            if timestamp is None:
                timestamp = packet.timestamp
            elif packet.timestamp != timestamp:
                return None  # the next frame is already here: aiortc's own rule releases this one
            packets.append(packet)
            if packet.marker:
                self.remove(count + 1)
                return JitterFrame(data=b"".join(item._data for item in packets), timestamp=timestamp)
        return None


class SameMachineBitrate:
    """Stands in for aiortc's bitrate estimator: allows `bitrate` from the first packet, then
    repeats it every `interval_ms`."""

    def __init__(self, bitrate=SAME_MACHINE_BITRATE, interval_ms=1000):
        self.bitrate = bitrate
        self.interval_ms = interval_ms
        self.last_ms = None
        self.ssrcs = {}

    def add(self, abs_send_time, arrival_time_ms, payload_size, ssrc):
        self.ssrcs[ssrc] = arrival_time_ms
        if self.last_ms is not None and 0 <= arrival_time_ms - self.last_ms < self.interval_ms:
            return None
        self.last_ms = arrival_time_ms
        return self.bitrate, list(self.ssrcs)


class PathBitrate:
    """Stands in for aiortc's bitrate estimator when the browser is on another machine.

    Allows `bitrate` from the first packet. When every packet of two windows in a row (one, for
    a long queue) waited longer than _QUEUE_MS beyond the quickest of the last 30 seconds, the
    link is full: allow 85% of what is arriving, down to 30% for a long queue, so that it drains
    in about a second. Once it has drained, allow 8% more a second; 20% past the rate that
    filled the link, the link has probably changed: allow 50% more a second, up to `bitrate`.
    It climbs there rather than jumps, so a wrong guess costs a short queue and not a stall."""

    def __init__(self, bitrate=SAME_MACHINE_BITRATE, interval_ms=1000):
        self.bitrate = bitrate
        self.interval_ms = interval_ms
        self.ssrcs = {}
        self.allowed = bitrate
        self.filled_at = None  # the arriving rate when the link was last full
        self._restart()

    def _restart(self):
        """Forget all timing: the first packet, or a clock that jumped."""
        self.sent = self.sent_ms = self.delay = None
        self.window_at = self.window_delay = None
        self.delays = deque(maxlen=_BASE_WINDOWS)
        self.arrived = deque()
        self.arrived_bytes = 0
        self.full_windows = 0
        self.queue = 0.0
        self.lowered_at = self.raised_at = self.last_ms = None

    def add(self, abs_send_time, arrival_time_ms, payload_size, ssrc):
        now = arrival_time_ms
        self.ssrcs[ssrc] = now
        if self.sent is not None:
            # 24 bits of 2^-18 s: the sender's clock wraps every 64 seconds.
            step = ((abs_send_time - self.sent + (1 << 23)) & 0xFFFFFF) - (1 << 23)
            delay = now - (self.sent_ms + step * 1000 / (1 << 18))
            if abs(delay - self.delay) > 5000:
                self._restart()
        if self.sent is None:
            self.sent, self.sent_ms = abs_send_time, 0.0
            self.delay, self.window_at = now, now
        else:
            self.sent_ms += step * 1000 / (1 << 18)
            self.sent, self.delay = abs_send_time, delay
        self.window_delay = self.delay if self.window_delay is None else min(self.window_delay, self.delay)
        self.arrived.append((now, payload_size))
        self.arrived_bytes += payload_size
        while now - self.arrived[0][0] > 1000:
            self.arrived_bytes -= self.arrived.popleft()[1]
        changed = False
        if now - self.window_at >= _WINDOW_MS:
            changed = self._window(now)
            self.window_at, self.window_delay = now, None
        if not changed and self.last_ms is not None and 0 <= now - self.last_ms < self.interval_ms:
            return None
        self.last_ms = now
        return self.allowed, list(self.ssrcs)

    def _window(self, now):
        """Judge one finished window. True when the sender must hear the new figure at once."""
        self.delays.append(self.window_delay)
        before, self.queue = self.queue, self.window_delay - min(self.delays)
        self.full_windows = self.full_windows + 1 if self.queue > _QUEUE_MS else 0
        if self.full_windows >= 2 or self.queue > _LONG_QUEUE_MS:
            self.raised_at = now
            if self.lowered_at is not None and (now - self.lowered_at < 500 or self.queue < before):
                return False  # the last step is still taking effect, or it is working
            arriving = self.arrived_bytes * 8 * 1000 / max(_WINDOW_MS, now - self.arrived[0][0])
            self.filled_at = arriving
            share = max(.3, .9 - self.queue / 1000)
            self.allowed = round(max(PATH_FLOOR_BITRATE, min(self.allowed, arriving * share)))
            self.lowered_at = now
            return True
        if self.raised_at is None:
            self.raised_at = now
        if self.filled_at is not None and not self.full_windows:
            growth = 1.5 if self.allowed > self.filled_at * 1.2 else 1.08
            self.allowed = round(self.allowed * growth ** (min(1000, now - self.raised_at) / 1000))
            self.raised_at = now
            if self.allowed >= self.bitrate:
                self.allowed, self.filled_at = self.bitrate, None
        return False


def _video_receivers(pc):
    return [transceiver.receiver for transceiver in pc.getTransceivers() if transceiver.kind == "video"]


def release_frames_promptly(pc):
    """Give every video receiver of `pc` a PromptJitterBuffer. Returns how many now have one."""
    count = 0
    for receiver in _video_receivers(pc):
        current = getattr(receiver, _JITTER, None)
        if isinstance(current, PromptJitterBuffer):
            count += 1
        elif isinstance(current, JitterBuffer):
            setattr(receiver, _JITTER, PromptJitterBuffer(capacity=max(FRAME_PACKETS, current.capacity), is_video=True))
            count += 1
    return count


def _own_addresses():
    try:
        from aioice.ice import get_host_addresses
        return set(get_host_addresses(use_ipv4=True, use_ipv6=True))
    except Exception:
        return set()


def same_machine(pc):
    """True when the connected browser's media reaches this process without leaving the machine:
    the browser sends from one of this machine's own addresses. Anything that cannot be read
    counts as another machine."""
    try:
        pairs = []
        for receiver in _video_receivers(pc):
            pairs.extend(receiver.transport.transport._connection._nominated.values())
        if not pairs:
            return False
        own = _own_addresses()
        for pair in pairs:
            local, remote = pair.local_candidate.host, pair.remote_candidate.host
            if remote != local and remote not in own and not ipaddress.ip_address(remote).is_loopback:
                return False
        return True
    except (AttributeError, ValueError):
        return False


def _replace_estimator(pc, kind):
    replaced = False
    for receiver in _video_receivers(pc):
        current = getattr(receiver, _ESTIMATOR, None)
        if isinstance(current, kind):
            replaced = True
        elif callable(getattr(current, "add", None)):
            setattr(receiver, _ESTIMATOR, kind())
            replaced = True
    return replaced


def lift_same_machine_limit(pc):
    """Once connected: if the browser is on this machine, stop bitrate feedback from holding
    its video down. Returns True when the limit was lifted."""
    return same_machine(pc) and _replace_estimator(pc, SameMachineBitrate)


def open_video_bitrate(pc):
    """Once connected: let the page's own video ceiling be the limit. Returns (same machine,
    opened): the second is False when aiortc's estimate had to stay."""
    if lift_same_machine_limit(pc):
        return True, True
    return False, _replace_estimator(pc, PathBitrate)
