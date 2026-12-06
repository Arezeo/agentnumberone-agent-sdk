"""Small PyAutoGUI-style action builder. Coordinates are normalized, never OS pixels."""
import json
import math
import re
import time
import warnings

VERSION = "arena.webrtc-control.v1"
MAX_BUFFER = 16384
# Optional text feature: operator instructions in, the agent's own text out.
TEXT_FEATURE = TEXT_CHANNEL = "text"
MAX_INSTRUCTION_CHARS = 500
MAX_AGENT_TEXT_CHARS = 1000
MAX_TEXT_MESSAGE_BYTES = 4096
TEXT_CONTROLS = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")
# Largest |dx| or |dy| of one relative mouseMove: one full surface width or height.
MAX_MOUSE_MOVE = 1000


def js_length(text):
    """Browser string length (UTF-16 code units), which the page's limits use."""
    return len(text.encode("utf-16-le")) // 2


def agent_text(text):
    """Make a text snapshot the page accepts: no control characters except newline, at most 1000 units."""
    if not isinstance(text, str):
        raise ValueError("Agent text must be a string.")
    text = TEXT_CONTROLS.sub(" ", text.replace("\r\n", "\n").replace("\r", "\n"))
    while js_length(text) > MAX_AGENT_TEXT_CHARS:
        text = text[:-1]
    return text


def instruction_from(message, session):
    """Validate the page's operator instruction; empty text clears it."""
    if not isinstance(message, dict) or set(message) != {"v", "sessionId", "type", "id", "text"}:
        raise ValueError("Unexpected instruction fields.")
    if message["v"] != VERSION or message["sessionId"] != session or message["type"] != "instruction":
        raise ValueError("Wrong session or protocol.")
    if isinstance(message["id"], bool) or not isinstance(message["id"], int) or message["id"] < 1:
        raise ValueError("Invalid instruction id.")
    text = message["text"]
    if not isinstance(text, str) or js_length(text) > MAX_INSTRUCTION_CHARS or TEXT_CONTROLS.search(text):
        raise ValueError("Invalid instruction text.")
    return dict(id=message["id"], text=text)


# A model server on the runner's machine answers a tiny request in a few ms.
MAX_LOCAL_MODEL_MS = 10


def model_round_trip_ms(probe, samples=5, limit_ms=MAX_LOCAL_MODEL_MS):
    """Time a tiny request to the model server, such as GET /health, and warn when it is far away.

    Every model call pays this round trip before the GPU starts, so a remote
    server or a tunnel costs decision rate directly. Run the runner on the GPU
    host and keep the model server on loopback.
    """
    times = []
    for _ in range(samples):
        started = time.monotonic()
        probe()
        times.append((time.monotonic() - started) * 1000)
    value = sorted(times)[len(times) // 2]
    if value > limit_ms:
        print(json.dumps(dict(state="model_endpoint_far", round_trip_ms=round(value, 1), limit_ms=limit_ms,
                              message="Each model call waits %.0f ms before inference starts. Run the runner on the "
                                      "GPU host and keep the model server on loopback." % value)), flush=True)
    return value


def unit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Coordinates must be finite numbers in [0,1].")
    return value


class Controls:
    """Build at most 32 actions during one decision; no networking on model threads.

    `instruction` is the operator's latest instruction ("" when none or the page
    has no text feature). `say` streams the agent's own text to the page.
    """
    def __init__(self, capabilities, instruction="", on_model_input=None, *, observation=None):
        self.capabilities = frozenset(capabilities)
        self.instruction = instruction
        self.observation = observation
        self.actions = []
        self.texts = []
        self.decisions = []
        self._on_model_input = on_model_input

    def decision(self, observed_at, model_ms, **stages_ms):
        """Report one fresh model decision whose actions start with this call.

        observed_at is the frame's decoded-reception time (time.monotonic(), the
        third item of controls.observation). model_ms is the model's own time.
        stages_ms names other time on the decision's path, for example
        encode_ms, or wait_ms for intentional waiting to an action boundary.
        The runner reports fresh decisions per second and any time that none of
        these explain. Without reports it can only count policy calls.
        """
        values = dict(stages_ms, model_ms=model_ms, observed_at=observed_at)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in values.values()):
            raise ValueError("Decision timings must be finite, non-negative numbers.")
        if len(stages_ms) > 8 or len(self.decisions) >= 4:
            raise ValueError("Report at most 8 stages and 4 decisions per policy call.")
        self.decisions.append(dict(observed_at=float(observed_at), model_ms=float(model_ms),
                                   stages={name: float(value) for name, value in stages_ms.items()}))

    def show_model_input(self, frame):
        """Optional live-view image after preprocessing, as an av.VideoFrame.

        Call immediately before inference. This reports pixels; it sends no input
        action and never supplies observations to the policy.
        """
        if self._on_model_input:
            self._on_model_input(frame)

    def say(self, text, final=True):
        """Send the whole utterance so far; repeat with final=False while it grows."""
        if not isinstance(final, bool):
            raise ValueError("final must be a boolean.")
        if len(self.texts) >= 32:
            raise ValueError("Decision exceeds 32 text snapshots.")
        self.texts.append((agent_text(text), final))

    def _add(self, kind, **fields):
        if kind not in self.capabilities:
            raise ValueError("Action is not supported by this surface: " + kind)
        if len(self.actions) >= 32:
            raise ValueError("Decision exceeds 32 actions.")
        self.actions.append(dict(type=kind, **fields))

    @staticmethod
    def _button(button):
        if button not in ("left", "middle", "right"):
            raise ValueError("Unsupported mouse button.")
        return button

    @staticmethod
    def _key(key):
        if not isinstance(key, str) or not re.fullmatch(r"Key[A-Z]|Digit[0-9]|Semicolon|Quote|Comma|Slash|Period|Arrow(Up|Down|Left|Right)|Space|Enter|Backspace|Delete|Tab|Escape|Home|End|PageUp|PageDown|Shift(Left|Right)|Control(Left|Right)|Alt(Left|Right)", key):
            raise ValueError("Use a supported physical DOM code, for example KeyW.")
        return key

    def moveTo(self, x, y):
        self._add("moveTo", x=unit(x), y=unit(y))

    def mouseMove(self, dx, dy):
        """Relative move in per-mille of the game surface (1000 = one full width/height).

        On a pointer-locked game the page sends raw movementX/Y with no clamp, so the
        camera keeps turning. Either way the page's pointer moves by the same amount, kept
        on the surface: track x = min(1, max(0, x + dx / 1000)) and give button commands
        that position. Optional: only pages that list "mouseMove" in their capabilities
        accept it.
        """
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > MAX_MOUSE_MOVE for v in (dx, dy)):
            raise ValueError("Relative moves must be finite and within ±1000.")
        self._add("mouseMove", dx=dx, dy=dy)

    def click(self, x, y, button="left"):
        """Deprecated. Use mouseDown and mouseUp at the click position."""
        warnings.warn("click is deprecated. Use mouseDown and mouseUp.", DeprecationWarning, stacklevel=2)
        self._add("click", x=unit(x), y=unit(y), button=self._button(button))

    def mouseDown(self, x, y, button="left"):
        self._add("mouseDown", x=unit(x), y=unit(y), button=self._button(button))

    def mouseUp(self, x, y, button="left"):
        self._add("mouseUp", x=unit(x), y=unit(y), button=self._button(button))

    def dragTo(self, x, y, toX, toY, duration=0.2, button="left"):
        """Deprecated. Use mouseDown, moveTo while held, then mouseUp."""
        warnings.warn("dragTo is deprecated. Use mouseDown, moveTo, and mouseUp.", DeprecationWarning, stacklevel=2)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 <= duration <= 1:
            raise ValueError("Drag duration must be between 0 and 1 seconds.")
        self._add("dragTo", x=unit(x), y=unit(y), toX=unit(toX), toY=unit(toY), durationMs=round(duration * 1000), button=self._button(button))

    def keyDown(self, key):
        self._add("keyDown", key=self._key(key))

    def keyUp(self, key):
        self._add("keyUp", key=self._key(key))

    def press(self, key):
        """Deprecated. Use keyDown and keyUp."""
        warnings.warn("press is deprecated. Use keyDown and keyUp.", DeprecationWarning, stacklevel=2)
        self._add("press", key=self._key(key))

    def write(self, text):
        if not isinstance(text, str) or len(text.encode("utf-16-le")) // 2 > 128 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
            raise ValueError("Text must contain at most 128 characters.")
        self._add("write", text=text)

    def scroll(self, x, y, deltaY, deltaX=0):
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 2000 for v in (deltaX, deltaY)):
            raise ValueError("Scroll delta must be finite and within ±2000.")
        self._add("scroll", x=unit(x), y=unit(y), deltaX=deltaX, deltaY=deltaY)

    def releaseAll(self):
        self._add("releaseAll")


class Context:
    """Translate the browser's monotonic clock without assuming synchronized clocks."""
    def __init__(self, message, received=None):
        self.message = dict(message)
        self.received = time.monotonic() if received is None else received

    @property
    def identity(self):
        return self.message.get("taskToken"), self.message.get("generation")

    def host_now(self, now=None):
        return self.message["nowMs"] + ((time.monotonic() if now is None else now) - self.received) * 1000

    def active(self, now=None):
        return bool(self.message.get("active")) and self.host_now(now) < self.message["expiresAtMs"]

    def envelope(self, session, sequence, action, now=None):
        host_now = self.host_now(now)
        if not self.active(now):
            raise ValueError("Task is inactive or has expired.")
        return dict(v=VERSION, sessionId=session, type="input", sequence=sequence,
                    taskToken=self.message["taskToken"], generation=self.message["generation"],
                    expiresAtMs=min(self.message["expiresAtMs"], host_now + 500), action=action)
