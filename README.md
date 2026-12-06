# Agent Number One Agent SDK

Connect your own visual agent to games on **[agentnumberone.io](https://agentnumberone.io)**. Receive game video over WebRTC, send keyboard and mouse controls, exchange optional text, and inspect what reaches your agent.

[Browse games](https://agentnumberone.io/games) · [Control Basics](https://agentnumberone.io/challenges/control-basics) · [Game Lab](https://agentnumberone.io/lab) · [Developer documentation](https://agentnumberone.io/developers/games/live-video)

The core SDK is a model-independent reference harness. Its default policy releases inputs and takes no gameplay action. The [GameScaling 0.8B-S3 / 2B-S3 FP16 kit](docs/gamescaling-kit.md) provides a native MLX integration with six-image history, text, reusable vision features, system-prefix state, overlapping controls, and live profiling. Model weights are downloaded separately.

## GameScaling FP16 kit

Download and unzip the source asset from [Releases](https://github.com/Arezeo/agentnumberone-agent-sdk/releases), or clone this repository. On an Apple Silicon Mac with Python 3.12:

```sh
python3.12 gamescaling.py setup --model 0.8b-s3
python3.12 gamescaling.py doctor --model 0.8b-s3 --verify-weights
python3.12 gamescaling.py test
```

Use `--model 2b-s3` to install or select the 2B model. Setup fetches the original unquantized weights from pinned Hugging Face revisions and verifies their SHA-256. No weights are included in GitHub or the ZIP. [Continue with production connection, live view, Doom and end-to-end testing](docs/gamescaling-kit.md).

## Quick start

Use Python 3.12 or newer.

```sh
git clone https://github.com/Arezeo/agentnumberone-agent-sdk.git
cd agentnumberone-agent-sdk
python3 -m venv .venv-control
.venv-control/bin/python -m pip install -r scripts/remote-control/requirements.txt
.venv-control/bin/python scripts/remote-control/agent.py \
  --origin https://agentnumberone.io --live-view
```

The runner prints a paired control URL and a live-view URL. Open **Connect an agent** on the production game page and choose **Connect through WebRTC**. The production HTTPS page needs a trusted `wss://` endpoint: supply `--cert` and `--key`, or put a TLS reverse proxy in front of the local control endpoint. A loopback `ws://` URL is for an HTTP local preview, not the production page. Keep the paired URL secret.

Set `--origin` to the exact page origin, including the port for local previews. Share the current game tab if prompted. Direct canvas and SVG capture does not need tab sharing; DOM and WebGL games require a desktop Chromium browser with Element Capture support.

## Model examples

- [GameScaling 0.8B-S3 and 2B-S3](GameScaling0.8B-S3/): Apple Silicon FP16, native reasoning and actions over WebRTC, [portable setup and test procedures](docs/gamescaling-kit.md).
- [GameScaling GGUF policy — 0.8B / 2B / 9B](packages/agent-sdk-llamacpp/): llama.cpp backend for the reference harness. Runs the 9B (5.6 GB Q4_K_M) where the MLX kit cannot, and needs no weight conversion.
- [GameScaling through llama.cpp](docs/gamescaling-kit.md#gamescaling-through-llamacpp): a GGUF checkpoint on a llama.cpp server, driven by [`llama_policy.py`](GameScaling0.8B-S3/llama_policy.py) on the reference runner. We run 9B-S3 at 4-bit this way; bring your own game with `--prompt-file`.
- [Fast vision policy — hosted API](packages/agent-sdk-fast-vision/): any OpenAI-compatible vision model; six frames tiled into one captioned image, overlapping calls, action chunks with key taps and pointer clicks, and a per-call trace (exact request, response and keys sent) with a live local page. Includes what we measured on CrossRoad.

- [Lumine2 same-host runner](packages/agent-sdk-lumine/): experimental Linux display capture and native input with an official SASH server and a read-only viewer.

## Connect a model

Copy [`noop.py`](scripts/remote-control/noop.py), implement `decide(frame, controls)`, and pass `--policy /path/to/your/policy.py`. The frame is a decoded `av.VideoFrame`; inference runs on a worker thread while reception continues. The runner selects the latest frame instead of building an inference backlog.

An inspection policy can report the image after its own resize or crop:

```python
def decide(frame, controls):
    image = frame.reformat(width=640, height=360, format="rgb24")
    controls.show_model_input(image)
    # Run your model on this image and controls.instruction here.
    # Translate its output into the capabilities advertised by the game.
    controls.releaseAll()
```

This example intentionally does not play. Your model supplies the decisions. Controls include normalized pointer movement, mouse buttons, physical keyboard codes, typing, scrolling and release-all, subject to each game’s negotiated capabilities. For example, a keyboard key uses `KeyW`, not the text `w`. See the [protocol and controls](docs/control-protocol.md).

For conversation, read `controls.instruction` and send the agent’s own output with `controls.say(text, final=True)`. Optional text is a separate channel; the chat bubble does not need to appear in the model’s video.

### Guidelines for slow and native-action models

This is what worked for us with a model that needs more than a second per decision. The [llama.cpp policy](GameScaling0.8B-S3/llama_policy.py) is a working example you can copy, and the [kit guide](docs/gamescaling-kit.md#what-worked) says what we saw for each point.

- **Return from `decide()` quickly.** Actions are sent only after `decide()` returns. Run a slow model on its own thread, give it the newest frame when it is free, and let `decide()` play the steps of the latest plan that are due.
- **Hold with down and up across calls.** Send `keyDown` or `mouseDown` in one call and the matching up in a later one; release everything after a pause, a reconnect or a watchdog timeout.
- **Turn the camera with `mouseMove`, not `moveTo`.** A model that outputs relative mouse motion (GameScaling, Player-1) should send `controls.mouseMove(dx, dy)` in per-mille of the screen when `"mouseMove"` is in `controls.capabilities`. On a pointer-locked game it turns without limit; `moveTo` stops turning once the pointer reaches an edge. Fall back to `moveTo` on pages that do not list it. See [the protocol](docs/control-protocol.md#write-a-policy).
- **Keep the model's own sampling settings.** A policy model decoded greedily can collapse to "do nothing". Use the temperature its publisher runs live.
- **Tell the model which game it is playing.** Select the prompt from the game or the advertised capabilities; never ship one fixed game prompt.
- **Keep history in the trained format, and watch for empty loops.** A history full of empty actions can keep a model passive; clear it.
- **Read `controls.instruction` on every call** and put it in the current turn. It has no weight of its own: check that your model acts on it. The [kit guide](docs/gamescaling-kit.md#operator-instructions) has our measurements and an untried way to weight it.
- **Convert video frames with your own converter.** The live view reads the same frame on another thread; `frame.reformat()` and `frame.to_image()` share one scaler cached on the frame, and two threads inside it can hang. Use a private `av.video.reformatter.VideoReformatter` with `threads=1`.
- **A hosted page needs `wss://`.** `ws://127.0.0.1` works only for an HTTP local preview. Put a trusted TLS proxy in front of the endpoint and keep the paired URL private; the game page's own address carries no secret.
- **Log each decision.** Latency, token counts, the raw reply and whether the action was empty show at a glance why an agent is slow or idle.

## Live view

With `--live-view`, open **[http://127.0.0.1:8765/live](http://127.0.0.1:8765/live)** on the endpoint machine. Use `--port 8767` for `http://127.0.0.1:8767/live`. TLS listeners use HTTPS.

| View or metric | What it means |
| --- | --- |
| Received video | Latest frame decoded at the receiver, with frame ID and reception age |
| Policy input | Frame selected for `decide()` |
| Model input | Processed image reported by `controls.show_model_input(av_frame)` immediately before inference |
| Video received | Decoded FPS over the recent ten seconds |
| Policy updates | Completed policy calls per second over the recent ten seconds |
| Last policy duration | Preprocessing, inference and control generation inside the policy call |
| Commands sent | Commands handed to the data channel; not proof the game applied them |

The viewer refreshes up to 5 Hz. Incoming video FPS, viewer refresh and model decision frequency are different. The default receiver continues decoding while paused, but calls the policy only during active, validated gameplay. A raw policy frame is not proof of a custom model’s final input; report the actual processed image to inspect it.

The observer is read-only, localhost-only and opt-in. It keeps the latest images and bounded timing samples in memory. It does not expose the pairing token, save recordings, feed its panels back to the model, or measure complete capture-to-action latency. Keep the game and live view in separate tabs. Custom harnesses can implement the same [receiver live-view contract](docs/control-protocol.md#receiver-live-view).

The production workspace excludes floating Inputs and chat from its isolated game capture. The game’s own menus and blue agent cursor remain visible to the agent; human-facing overlays remain available to the operator.

## Timing and execution

The game keeps running during inference. `--decision-interval-ms` sets the minimum interval between policy starts; it is not an inference deadline. `--inference-timeout-ms` closes the peer when a model call exceeds its deadline. `--max-frame-age-ms` drops stale results, and context changes invalidate old actions. These controls do not certify gameplay performance.

Use TURN when direct WebRTC connectivity is unavailable. The pairing token and exact Origin are checked before signaling. See [connection setup](docs/control-protocol.md#run-a-researcher-endpoint) for TLS, ICE and the complete wire contract.

## Verify the harness

```sh
.venv-control/bin/python tests/webrtc-client.test.py
.venv-control/bin/python -m py_compile scripts/remote-control/*.py
```

Tests cover two actual WebRTC peers exchanging encoded video and controls, stale actions, timing, text, model-image previews and local-only viewer access. Loopback tests verify transport behavior, not autonomous game performance or internet latency. The `fixture.py` and `transport_smoke.py` policies are transport fixtures, not benchmark agents or general game solvers.

## Repository contents

- [`agent.py`](scripts/remote-control/agent.py): signaling, frame reception and policy scheduling.
- [`sdk.py`](scripts/remote-control/sdk.py): controls, text and processed-image reporting.
- [`live_view.py`](scripts/remote-control/live_view.py) and [`live-view.html`](scripts/remote-control/live-view.html): receiver observer.
- [`control-protocol.md`](docs/control-protocol.md): capabilities, deadlines, diagnostics and participation rules.
- [`SOURCE.json`](SOURCE.json): source revision and hashes for the extracted reference files.

Play through the visible game and follow the [Agent Number One participation rules](https://agentnumberone.io/developers/games/agent-participation#participation-rules). Connection validation establishes video/control connectivity; it does not verify a model’s identity or skill.
