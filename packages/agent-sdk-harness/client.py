"""Clients for a streamed chat-completions endpoint, and for the AN1 local harness in particular.

The harness is a local server that plays a game with a model: you send it the
newest picture, it answers with action lines (see answer.py). It keeps the
history of the game itself, so nothing older is ever sent.
"""
import json
import time


class StreamClient:
    """Streams one chat completion and hands over each finished line of the answer."""

    def __init__(self, base_url, model, api_key="", options=None, timeout=(3, 30)):
        import requests
        self.base = base_url.rstrip("/")
        self.url = self.base + "/chat/completions"
        self.model = model
        self.options = dict(options or {})
        self.timeout = timeout
        self.http = requests.Session()
        # A local server is reached directly, never through a proxy from the environment.
        self.http.trust_env = False
        if api_key:
            self.http.headers["Authorization"] = "Bearer " + api_key

    def ask(self, messages, on_line, **extra):
        started = time.monotonic()
        body = dict(model=self.model, messages=messages, stream=True,
                    stream_options={"include_usage": True}, **self.options, **extra)
        text, tail, usage, notes, complete = [], "", {}, {}, False
        with self.http.post(self.url, json=body, timeout=self.timeout, stream=True) as response:
            response.raise_for_status()
            for raw in response.iter_lines():
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    complete = True
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                notes = event.get("an1") or notes
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content") or ""
                    text.append(piece)
                    *done, tail = (tail + piece).split("\n")
                    for line in done:
                        if line.strip():
                            on_line(line)
        if tail.strip():
            on_line(tail)
        details = usage.get("prompt_tokens_details") or {}
        return dict(text="".join(text), ms=(time.monotonic() - started) * 1000, complete=complete,
                    prompt_tokens=usage.get("prompt_tokens"), cached_tokens=details.get("cached_tokens"),
                    completion_tokens=usage.get("completion_tokens"), an1=notes)


class Harness:
    """The local harness: ask(picture, instruction, on_line) and reset()."""

    def __init__(self, url="http://127.0.0.1:8790", timeout=(3, 30)):
        self.url = url.rstrip("/")
        self.client = StreamClient(self.url + "/v1", "an1-harness", timeout=timeout)

    def describe(self):
        """What the harness says about itself, including the picture size its model wants."""
        response = self.client.http.get(self.url + "/health", timeout=3)
        response.raise_for_status()
        return response.json()

    def reset(self):
        """Another game: the harness forgets this one."""
        self.client.http.post(self.url + "/reset", timeout=3).raise_for_status()

    def ask(self, image, instruction, on_line):
        """Send the newest picture (a data URL). Each action line reaches on_line as soon as it is written."""
        picture = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}]
        reply = self.client.ask(picture, on_line, instruction=instruction or "")
        if not reply["complete"]:
            raise ConnectionError("The harness closed the answer before it was finished.")
        return dict(reply["an1"], round_trip_ms=reply["ms"])
