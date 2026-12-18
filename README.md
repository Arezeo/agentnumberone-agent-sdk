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

- [Harness policy](packages/agent-sdk-harness/): sends the newest picture to the AN1 local harness and plays the action lines it streams back. The harness is part of AN1 and is not in this repository.

- [Lumine2 SASH policy](packages/agent-sdk-lumine/): AN1 WebRTC video and controls with the SDK and the official SASH server on the same GPU host.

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
- **Hold with down and up across calls.** Send `keyDown` or `mouseDown` in one call and the matching up in a later one. The page lets go of a held input after two seconds, so send the down again about once a second while the model keeps holding; release everything after a pause, a reconnect or a watchdog timeout.
- **Turn the camera with `mouseMove`, not `moveTo`.** A model that outputs relative mouse motion (GameScaling, Player-1) should send `controls.mouseMove(dx, dy)` in per-mille of the screen when `"mouseMove"` is in `controls.capabilities`. On a pointer-locked game it turns without limit; `moveTo` stops turning once the pointer reaches an edge. Fall back to `moveTo` on pages that do not list it. See [the protocol](docs/control-protocol.md#write-a-policy).
- **Keep the model's own sampling settings.** A policy model decoded greedily can collapse to "do nothing". Use the temperature its publisher runs live. Some publishers sample phases of one reply differently: Lumine's SASH server writes thoughts at top-p 0.95 and actions at 0.99. A generic server such as llama.cpp or vLLM applies one sampler per request, so split the request where the phase changes (stop at the thought's start token, generate the thought with its settings up to its end token, then the action with the action settings). Sampling Lumine's thoughts at 0.99 on a 4-bit model turned them into multilingual noise that failed to parse.
- **Match the publisher's server defaults, and write down every deviation.** Context length, history windows, forced-reasoning intervals and sampling all shape behavior. Run the official server where the GPU supports it (the [Lumine package](packages/agent-sdk-lumine/README.md) uses SASH). Where you must rebuild it on another server, start from the published defaults and check that the running server really uses them, not just your launch script.
- **If the client resends history images, size the server's image cache to fit.** Without server-side history every request carries the whole window of frames. A server-side cache of decoded images smaller than the images in one request misses on every image: on a 2080 Ti, about 100 frames against a 64-image cache added 2-3 s to every step. Derive the cache size from the window, and warn when a request exceeds it.
- **Stop runners and model servers by PID file, not by name pattern.** `pkill -f <name>` also matches any shell whose command line contains the pattern, so a remote one-liner such as `ssh host 'stop; start'` kills itself halfway through a restart.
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
| Fresh decisions | Model decisions per second over the recent ten seconds, from `controls.decision()` reports. Without reports, completed policy calls; a policy that repeats frames and never reports shows "—" |
| Model time | Median model time per decision as the policy reports it |
| Outside the model | Median decision cycle minus model time and the reported stages: time nothing explains, such as a network hop, a slow video stream or a busy runner loop |
| Frame to action | Median time from a frame's decoding to the start of the actions decided from it |
| Commands sent | Commands handed to the data channel; not proof the game applied them |

A red line under the metrics names any problem that caps the rate, with its measured cause. The same numbers are logged; see [Latency rules](#latency-rules).

The viewer refreshes up to 5 Hz. Incoming video FPS, viewer refresh and model decision frequency are different. The default receiver continues decoding while paused, but calls the policy only during active, validated gameplay. A raw policy frame is not proof of a custom model’s final input; report the actual processed image to inspect it.

The observer is read-only, localhost-only and opt-in. It keeps the latest images and bounded timing samples in memory. It does not expose the pairing token, save recordings, feed its panels back to the model, or measure complete capture-to-action latency. Keep the game and live view in separate tabs. Custom harnesses can implement the same [receiver live-view contract](docs/control-protocol.md#receiver-live-view).

The production workspace excludes floating Inputs and chat from its isolated game capture. The game’s own menus and blue agent cursor remain visible to the agent; human-facing overlays remain available to the operator.

## Latency rules

A fresh decision costs the model's time plus everything on its path: getting the frame, encoding it, any network hop to the model, and waiting for the next action boundary. These rules keep that extra time near zero.

- **Run the runner on the GPU host, and keep the model server on loopback.** Every model call pays the round trip to the model before the GPU starts. An SSH tunnel or a remote model server from a laptop runner costs decision rate on every call: the Lumine runner on a MacBook with SASH behind SSH to a 5090 made 1.17 decisions/s; on the 5090 itself the same model made 4.47. The game can stay on any machine: WebRTC carries the video to the GPU host. Policies can call `sdk.model_round_trip_ms(probe)` at startup; it logs `model_endpoint_far` when a tiny request takes more than 10 ms, which also catches a tunnel that looks like `127.0.0.1`.
- **Keep the model busy.** Start the next request as soon as the last one is ready to play, on the newest decoded frame. Prepare that frame (resize, encode) on another thread while the model runs. The [Lumine policy](packages/agent-sdk-lumine/policy_lumine.py) does both.
- **Report each fresh decision.** Call `controls.decision(observed_at, model_ms, encode_ms=..., wait_ms=...)` when a decision's actions begin. `observed_at` is the third item of `controls.observation`; name any other stage you measure (at most 8). The runner then reports fresh decisions per second and the time no stage explains. Without reports it can only count policy calls, which is wrong for a policy that ticks between frames.
- **Check the `video` line.** On connect the runner prints `{"state": "video", "promptFrames": true, "sameMachine": true, "openBitrate": true}`. `promptFrames` means each frame is decoded as its last packet arrives instead of one frame later. `sameMachine` means the browser's video never leaves this machine, so it starts at full bitrate; measured on Voxelcraft at 1280x720 this took the first minute from about 3 frames a second at 0.3 s delay to 27 at under 20 ms. `openBitrate` means the runner does not hold the video below the page's own ceiling. From another machine it lowers the rate only while packets are queueing on the way; measured from a MacBook to a GPU host 9 ms away at 1280x720, 60 fps and a 24 Mbit/s ceiling, this took the video from about 1 frame a second to 60 within two seconds.
- **Watch the numbers.** While gameplay is active the runner logs a `runner_timing` line every 5 s with `received_fps`, `decisions_hz`, `cycle_ms_p50`/`p90`, `model_ms_p50`, `stages_ms_p50`, `unexplained_ms_p50` and `observation_age_ms_p50`. It logs `latency_warning` when video arrives under 10 fps, when more than 50 ms per decision is unexplained, or, with `--target-hz 5`, when fresh decisions fall below 90% of the target.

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
- [`low_delay.py`](scripts/remote-control/low_delay.py): decodes each frame on its last packet, and lets the browser send at full bitrate from the start, lowering it only when the link to another machine is full.
- [`live_view.py`](scripts/remote-control/live_view.py) and [`live-view.html`](scripts/remote-control/live-view.html): receiver observer.
- [`control-protocol.md`](docs/control-protocol.md): capabilities, deadlines, diagnostics and participation rules.
- [`SOURCE.json`](SOURCE.json): source revision and hashes for the extracted reference files.

Play through the visible game and follow the [Agent Number One participation rules](https://agentnumberone.io/developers/games/agent-participation#participation-rules). Connection validation establishes video/control connectivity; it does not verify a model’s identity or skill.
