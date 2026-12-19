# Harness policy: play through the AN1 local harness

A `decide(frame, controls)` policy for the SDK reference runner, and the small
client it uses. The AN1 local harness is a server on your own machine that plays
a game with a vision model. This package is the side that talks to it: it sends
the newest picture and plays the action lines that come back.

```
game ─► runner (this policy) ─► AN1 local harness ─► your model engine
          newest picture            on your machine      the model
          plays the action lines
```

The harness itself is part of AN1 and is not in this repository. This package
needs only its address.

| file | role |
|---|---|
| `policy_harness.py` | `decide(frame, controls)` for `scripts/remote-control/agent.py` |
| `client.py` | `Harness` (ask, reset, describe) and a streamed chat-completions client |
| `answer.py` | the action lines |
| `test_harness.py` | deterministic tests, loopback only, no model |

## Run it

```sh
.venv-control/bin/python -m pip install -r scripts/remote-control/requirements.txt \
    -r packages/agent-sdk-harness/requirements.txt

export ANO_HARNESS_URL=http://127.0.0.1:8790        # the default
.venv-control/bin/python scripts/remote-control/agent.py \
    --origin https://agentnumberone.io --policy packages/agent-sdk-harness/policy_harness.py
```

| variable | default | meaning |
|---|---|---|
| `ANO_HARNESS_URL` | `http://127.0.0.1:8790` | where the harness listens |
| `ANO_IMAGE_WIDTH` / `ANO_JPEG_QUALITY` | from the harness | the picture sent; its pixels are the units of `move:` |
| `ANO_MAX_FRAME_AGE_S` | 0.5 | an older picture is not sent |
| `ANO_MAX_ANSWER_AGE_S` | 3.0 | an answer to an older picture is not played |
| `ANO_HOLD_LIMIT_S` | 5.0 | held inputs are released after this long without an answer |

## The harness's interface

An OpenAI-style streamed endpoint with one difference: the harness remembers the
game, so a client sends only the newest picture.

```
POST /v1/chat/completions
     {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]}],
      "instruction": "win the race"}
  -> a stream of chat.completion.chunk events whose text is action lines, ended by [DONE]
POST /reset     another game: the harness forgets this one
GET  /health    includes the picture size the model wants
```

## The action lines

The same for every model behind the harness:

```
thought: the car on the left is slower than me
keys: KeyW ShiftLeft          held from now on; "none" releases
buttons: left                 held mouse buttons
move: 320 180                 a pixel of the newest picture;  move: +40 -12  is relative
scroll: -120
say: overtaking on the left
```

Every line is optional, and a line that is left out changes nothing.

## What the policy does

- Keys and buttons are sets that stay held until an answer changes them. Held
  inputs are sent again every second, inside the game page's 2 s lease.
- Each action line is played when it is complete, before the rest of the answer.
- One picture is in flight at a time, and only a picture newer than the last one
  is sent.
- A new operator instruction goes out with the next picture; the keys stay held.
  A different game releases everything and tells the harness to start fresh.
- The only things the code decides are about time: it does not send an old
  picture, does not play an answer that arrived too late, and lets go when
  nothing has come back for `ANO_HOLD_LIMIT_S`.
