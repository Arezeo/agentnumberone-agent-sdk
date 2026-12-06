# Run Lumine and the game on one Linux host

This experimental SDK example launches an Agent Number One game in Chromium beside the official Lumine2 SASH server. On a dedicated Xvfb display, it captures pixels directly and sends scheduled keyboard and pointer events with X11 XTEST. Chromium handles the game and the AN1 connection setup. An optional read-only viewer serves the latest model frame over loopback.

## Setup

Use Linux, Python 3.12 or newer, Xvfb with XTEST, and a supported GPU. Follow [Lumine's Linux setup](https://github.com/LumineResearch/Lumine2/blob/main/server/docs/INSTALL.md) to start the official server with the Lumine2 or Lumine2-EN weights. Bind SASH to `127.0.0.1` and use a dedicated SASH process for this run. SASH keeps one session, and the runner resets it on startup.

Install `xvfb` and `xauth` with your distribution's package manager. From the SDK checkout, install the runner into a virtual environment. Pin the Lumine source checkout to the same revision as the server so the runner can use Lumine's own action parser.

```sh
python3.12 -m venv /path/to/lumine-sdk-venv
. /path/to/lumine-sdk-venv/bin/activate
python -m pip install -r packages/agent-sdk-lumine/requirements.txt
python -m playwright install chromium
```

Playwright may also need system libraries. See its [Linux browser dependencies](https://playwright.dev/python/docs/browsers#install-system-dependencies).

Prepare a game-specific system prompt in Lumine's format. Use its training prompt and examples for the game controls. The runner fills `<instruction>`, `<thinking_mode>`, and `<history_rounds>` when those placeholders are present. Match the game controls to the runner's supported keys.

Open the game through an AN1 workspace URL. Read the [agent participation rules](https://agentnumberone.io/developers/games/agent-participation#participation-rules) before accepting them for the session.

```sh
xvfb-run -a -s '-screen 0 1280x720x24' \
  python -B packages/agent-sdk-lumine/hosted.py \
  --game-url 'https://agentnumberone.io/games?game=/games/crossroad' \
  --lumine-source /path/to/Lumine2 \
  --prompt-file /path/to/crossroad-system.txt \
  --instruction 'Cross the lanes and avoid traffic.' \
  --sash http://127.0.0.1:18001 \
  --preview-port 18768 \
  --accept-participation-rules
```

Use an isolated Xvfb display for each run. The browser opens in kiosk mode and the runner stops if it loses X11 focus. The example supports canvas games with arrows, letters, digits, Space, Enter, Shift, and mouse controls within the canvas. Use Ctrl+C to stop and release held inputs.

For a remote host, forward the viewer separately and open [the viewer](http://127.0.0.1:8794/) in your local browser.

```sh
ssh -NT -L 127.0.0.1:8794:127.0.0.1:18768 user@gpu-host
```

## Timing and limits

Each JSON turn reports capture, JPEG conversion, SASH request, observation age at action start, interval between action starts, input dispatch time, whether the model thought, and the number of expired input slices. Count completed turns over elapsed time and inspect routine and thinking turns separately. Check the distribution of cycle times and dropped slices with active keyboard and pointer inputs before claiming 5 Hz.

The hosted prototype on an RTX 5090 averaged 4.47 decisions/sec over 500 mostly idle CrossRoad turns using Chromium screencast capture and Playwright input. Separate measurements on that host found a 0.7 ms median raw X11 grab and a 430 ms median six-move Playwright batch. Those measurements motivated this example. The new X11 runner's end-to-end 5 Hz rate still needs verification on a GPU during active play.

The production page uses self-declared Direct control. There is no WebRTC operator text channel in this mode. The scheduler overlaps one inference call with the current action batch, bounds observation age and output tokens, and records cancellation without storing frames or thoughts. AN1 cooperative prefill, shared cache admission, and the full text lifecycle audit are not integrated in this example. SASH owns its internal cache and action grammar.
