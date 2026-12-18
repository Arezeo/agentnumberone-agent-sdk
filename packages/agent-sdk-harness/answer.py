"""The model's answer: short lines, read one at a time so the first action can run early.

    thought: the car on the left is slower than me
    keys: KeyW ShiftLeft
    buttons: none
    move: +40 -12
    scroll: -120
    say: overtaking on the left

Every line is optional. A line the model leaves out changes nothing: keys and
buttons stay as they were. "none" releases. Positions are pixels of the picture
the model was sent; a sign (+ or -) on a number makes the move relative.
"""
from dataclasses import dataclass, field
import re

DOM_KEY = re.compile(r"Key[A-Z]|Digit[0-9]|Semicolon|Quote|Comma|Slash|Period|Arrow(Up|Down|Left|Right)|Space|Enter"
                     r"|Backspace|Delete|Tab|Escape|Home|End|PageUp|PageDown|Shift(Left|Right)|Control(Left|Right)"
                     r"|Alt(Left|Right)")
NAMES = {
    **{letter.lower(): "Key" + letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{digit: "Digit" + digit for digit in "0123456789"},
    **{name: "Arrow" + name.title() for name in ("up", "down", "left", "right")},
    **{name.lower(): name for name in ("Space", "Enter", "Tab", "Backspace", "Delete", "Escape",
                                       "Home", "End", "PageUp", "PageDown")},
    "esc": "Escape", "return": "Enter", "shift": "ShiftLeft", "ctrl": "ControlLeft",
    "control": "ControlLeft", "alt": "AltLeft",
}
BUTTONS = {"left": "left", "right": "right", "middle": "middle", "lmb": "left", "rmb": "right", "mmb": "middle"}
NOTHING = {"", "none", "-", "nothing", "release"}
MAX_KEYS = 12
LINE = re.compile(r"\s*([A-Za-z]+)\s*:\s*(.*?)\s*$")


@dataclass
class Line:
    """One parsed line. kind is thought, say, keys, buttons, move, scroll or ignored."""
    kind: str
    text: str = ""
    names: frozenset = frozenset()
    relative: bool = False
    x: float = 0.0
    y: float = 0.0

    @property
    def acts(self):
        return self.kind in ("keys", "buttons", "move", "scroll")


def _words(value):
    return [word for word in re.split(r"[\s,+]+", value) if word]


def key_code(word):
    if DOM_KEY.fullmatch(word):
        return word
    return NAMES.get(word.lower())


def parse_line(raw):
    match = LINE.match(raw)
    if not match:
        return Line("ignored", raw.strip())
    name, value = match.group(1).lower(), match.group(2)
    if name in ("thought", "say"):
        return Line(name, value) if value else Line("ignored", raw.strip())
    if name in ("keys", "buttons"):
        words = [] if value.lower() in NOTHING else _words(value)
        table = key_code if name == "keys" else lambda word: BUTTONS.get(word.lower())
        found = [table(word) for word in words]
        # A word we cannot read is dropped; the rest of the line still counts.
        return Line(name, value, frozenset(sorted(code for code in found if code)[:MAX_KEYS]))
    if name in ("move", "scroll"):
        parts = re.split(r"[\s,]+", value) if value else []
        try:
            numbers = [float(part) for part in parts]
        except ValueError:
            return Line("ignored", raw.strip())
        if name == "scroll" and len(numbers) == 1:
            return Line("scroll", value, y=numbers[0])
        if name == "move" and len(numbers) == 2:
            return Line("move", value, relative=any(part[0] in "+-" for part in parts), x=numbers[0], y=numbers[1])
    return Line("ignored", raw.strip())


def format_line(line):
    """A parsed line as text, in the one format every client of the local server reads."""
    if line.kind in ("thought", "say"):
        return "%s: %s" % (line.kind, line.text)
    if line.kind in ("keys", "buttons"):
        return "%s: %s" % (line.kind, " ".join(sorted(line.names)) or "none")
    if line.kind == "move":
        return ("move: %+g %+g" if line.relative else "move: %g %g") % (line.x, line.y)
    if line.kind == "scroll":
        return "scroll: %g" % line.y
    raise ValueError("Nothing to write for an ignored line.")


def keys_line(names):
    """Key names or DOM codes -> a keys line."""
    return parse_line("keys: " + " ".join(names))


@dataclass
class Answer:
    lines: list = field(default_factory=list)

    @property
    def thought(self):
        return " ".join(line.text for line in self.lines if line.kind == "thought")

    @property
    def acts(self):
        return any(line.acts for line in self.lines)


def parse(text):
    return Answer([parse_line(raw) for raw in text.splitlines() if raw.strip()])
