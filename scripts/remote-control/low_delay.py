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
   that figure only in its first seconds, which is why it has to come at once. Any other
   path keeps aiortc's estimate. Only this side can tell: the page's address for the agent
   may be a tunnel or a proxy, while the connected media path shows both ends.

Both reach into aiortc 1.15 internals (pinned in requirements.txt). If a different version
keeps them elsewhere, each function leaves aiortc as it is and says so in its return value.
"""
import ipaddress

from aiortc.jitterbuffer import JitterBuffer, JitterFrame

# Far above every video ceiling the page uses (8 Mbps), so this feedback never limits a same-machine stream.
# The browser also spaces a frame's packets by this figure: it sends about 63 kB at once and the rest of a
# larger frame after a wait that was about 13 ms at 20 Mbps and about 5 ms at 100 Mbps.
SAME_MACHINE_BITRATE = 100_000_000

_JITTER = "_RTCRtpReceiver__jitter_buffer"
_ESTIMATOR = "_RTCRtpReceiver__remote_bitrate_estimator"


class PromptJitterBuffer(JitterBuffer):
    """aiortc's video frame buffer, releasing each frame on its last packet."""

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
            setattr(receiver, _JITTER, PromptJitterBuffer(capacity=current.capacity, is_video=True))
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


def lift_same_machine_limit(pc):
    """Once connected: if the browser is on this machine, stop bitrate feedback from holding
    its video down. Returns True when the limit was lifted."""
    if not same_machine(pc):
        return False
    lifted = False
    for receiver in _video_receivers(pc):
        current = getattr(receiver, _ESTIMATOR, None)
        if isinstance(current, SameMachineBitrate):
            lifted = True
        elif callable(getattr(current, "add", None)):
            setattr(receiver, _ESTIMATOR, SameMachineBitrate())
            lifted = True
    return lifted
