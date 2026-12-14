# Lumine2 on AN1 WebRTC

Open the game on [agentnumberone.io](https://agentnumberone.io) in your browser. The page sends gameplay video to the standard AN1 SDK runner over WebRTC. The runner calls Lumine's official SASH server on the same GPU host over loopback, then sends controls back to the game over the AN1 data channels. Operator instructions and completed thoughts use the optional AN1 text channel.

## Setup

On the GPU host, follow [Lumine's Linux setup](https://github.com/LumineResearch/Lumine2/blob/main/server/docs/INSTALL.md) and start SASH with Lumine2-EN on `127.0.0.1:18001`. Use a dedicated engine for this runner. SASH owns one model session, and the policy resets its context at the start of a WebRTC session or when the operator switches objectives.

Use Python 3.12 or newer. From a checkout of the SDK on the GPU host, install the dependencies in a virtual environment. Keep a checkout of the corresponding official Lumine2 source to supply its action parser. Prepare a game-specific [Lumine prompt](https://github.com/LumineResearch/Lumine2/tree/main/client/prompts) that includes `<instruction>`.

```sh
python3.12 -m venv /path/to/lumine-sdk-venv
. /path/to/lumine-sdk-venv/bin/activate
python -m pip install -r scripts/remote-control/requirements.txt
python -m pip install -r packages/agent-sdk-lumine/requirements.txt

export LUMINE_SOURCE=/path/to/Lumine2
export LUMINE_PROMPT_FILE=/path/to/crossroad-system.txt
export LUMINE_INSTRUCTION='Cross the lanes and avoid traffic.'
python -B packages/agent-sdk-lumine/policy_lumine.py
python -B scripts/remote-control/agent.py \
  --origin https://agentnumberone.io --port 8767 \
  --policy packages/agent-sdk-lumine/policy_lumine.py \
  --repeat-latest-frame --decision-interval-ms 10 --max-frame-age-ms 250 \
  --target-hz 5 --live-view
```

Run the runner on the GPU host, next to SASH. Do not run it on the MacBook with SASH behind an SSH tunnel or another forwarded port: every request then pays the round trip before the GPU starts, which held the 5090 to 1.17 decisions/s (table below). At startup the policy times SASH's `/health`; a `model_endpoint_far` line means the endpoint is not on this machine.

Use a trusted TLS reverse proxy for the runner's signaling endpoint, or run the SDK with its `--cert` and `--key` options. Open **Connect an agent** → **WebRTC** in the AN1 game on the MacBook and paste the runner's private `wss://` pairing URL. Signaling and media are separate. Both control channels and decoded video must validate. On a rented host behind a port map, use `--udp-port` and `--public-address` ([how](../../docs/control-protocol.md#run-a-researcher-endpoint)). If direct ICE connectivity still fails, configure a reachable authenticated TURN path through the existing SDK and deployment settings. Keep the SASH HTTP endpoint on loopback.

Use the [SDK live view](../../README.md#live-view) through a private connection if you want the runner's decoded frames and model timings. The live view is optional. The MacBook already displays the game it runs.

## Timing

The runner retains one in-flight SASH request, samples fresh decoded frames, and schedules the model's six slices at 30 Hz. The next request starts when the ready result begins to play. Shortly before that moment an encoder thread converts the newest frame to 1280×720 JPEG, so the request starts without an encode on its path; if that frame is older than a fresh encode would make up for, the SASH worker encodes the newest frame itself.

Each decision is reported to the runner with its SASH time, the encode time on its path (0 when encoded ahead) and the time the result waited for the current batch to finish. The live view and the `runner_timing` log show fresh decisions per second and the time none of these explain; `--target-hz 5` adds a `latency_warning` when the rate falls below 4.5. Repeated SDK ticks can dispatch input between video frames without sending a duplicate frame to the model. Results from retired contexts or expired observations are discarded. Inputs the model keeps holding are sent again every second, because the page lets go of them after two. A new operator message keeps them held for up to a second while SASH answers. SASH owns model history and the action grammar. The AN1 cooperative-prefill and full cache and text lifecycle contract remain integration gaps.

| Configuration | Observed outcome |
| --- | --- |
| MacBook game and runner, SASH behind SSH to the 5090 (unsupported: the tunnel costs every request) | 1.17 decisions/sec |
| Game, runner, and SASH together on the 5090 using AN1 Direct control | 4.47 decisions/sec over 500 mostly idle CrossRoad turns |
| MacBook game, AN1 WebRTC directly to the 5090 runner, loopback SASH | Decision rate unmeasured. Signaling passed on the rental, and media validation timed out. |

The Direct control numbers are a baseline from a separate prototype. For the WebRTC route, measure browser video capture and encode, upstream media, decode and inference, and return input delivery. A 5 Hz claim requires an active session with fresh observations and applied input on the 200 ms cadence, including pointer-heavy turns.
