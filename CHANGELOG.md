# Changelog

## 0.9.3 (2026-12-23)

- When Colab has no GPU free, cllm asks again after 1 second instead of 30.
- `cllm down` clears a Colab session that has already ended, which previously blocked every later launch with "Cannot reserve". If Colab lists a running session without a name, cllm keeps its record and tells you what to check, because that GPU may still be using compute units.
- Private and gated Hugging Face models fail before a GPU starts if your token is missing or refused. Set a token with `cllm hf-token`, or copy your Hugging Face login with `cllm hf-token --from-cache`.
- `cllm reset` clears account cooldowns after failed launches. Editing `config.yaml` or `models.yaml` clears them too, and `cllm status` shows the accounts that are cooling down.

## 0.9.2 (2026-12-12)

- Notebook workers now validate the job before starting a model. Malformed jobs produce a short error without printing the submitted credentials.
- The gateway rejects non-finite numeric settings, such as `.nan` and `.inf`, in configuration and model files.

## 0.9.1 (2026-12-12)

- Local commands start faster and use less memory. On a shared Linux ARM64 host, median repeat `cllm model` time fell from 407 ms to 210 ms and peak memory fell from 80 MiB to 58 MiB compared with 0.9.0.
- The gateway reached readiness in 472 ms, down from 637 ms on the same host. Resident memory after requests fell from 98 MiB to 90 MiB.
- Both `cllm` and `claude-cllm` now use Node’s compile cache automatically. Set `NODE_DISABLE_COMPILE_CACHE=1` to disable it.

## 0.9.0 (2026-12-12)

- The CLI and gateway start faster and use less memory. On a shared Linux ARM64 host, median `cllm model` startup fell from 1.73 s to 0.37 s and gateway resident memory fell from 185 MiB to 101 MiB compared with the previous TypeScript build.
- Use `cllm models --json` to read the catalog from scripts and `cllm connect continue` to add a Continue model. Run `cllm connect continue --undo` to restore your previous profile.
- `claude-cllm` now reserves room for summarization. Set `compact_reserve` on a model or `CLLM_AUTO_COMPACT_CTX` for one launch. The gateway reports `compact_at` for models and live backends.
- Windows login tasks no longer require a case-sensitive `PATH` setting. The repository includes streaming TypeScript examples for the OpenAI and Anthropic SDKs.

## 0.8.0 (2026-12-12)

- **Breaking change.** The CLI and gateway now run on Node.js 22.19 or newer. The npm package includes both `cllm` and `claude-cllm` and no longer installs a Python gateway. Provider CLIs and remote GPU engines still have their own dependencies.
- Stop existing GPUs and the old gateway before upgrading. If you installed a login service, remove it with the old version and reinstall it with `cllm install-service` after upgrading.
- Run `cllm down` after a crash to release the recorded provider sessions. Failed Kaggle cache builds also release their kernels.
- Use `cllm doctor` to check tool calls on the OpenAI and Anthropic endpoints. The model guide includes a Qwen3 4B configuration tested on a Colab T4.

## 0.7.2 (2026-12-11)

- A custom engine counts as up once it answers a one-token chat request. Tintero answers `/health` while the model
  still loads and refused the first requests.
- `cllm bench` no longer sends `ignore_eos`, which Tintero refuses: it asks for a long essay capped at 256 tokens.
- A failed `cllm bench` prints the engine's error message, not just "HTTP Error 400".
- docs/models.md has a tested Tintero recipe (Inkling-2-Mini: 45.4 tok/s decode on a Colab L4).

## 0.7.1 (2026-12-11)

- Custom engines answered 404 when they check the model name (vLLM does): clients send the cllm key or a `claude-*`
  name. The kernel now reads the engine's own model id from `/v1/models` and puts it in each request.
- `cllm bench` reported "None tok/s" when the bench request failed; it now prints the HTTP status and exits 1.

## 0.7.0 (2026-12-11)

- `runtime: custom` runs a text model on any engine. The entry's `setup` and `start` shell commands install the
  engine and start an OpenAI-compatible server on `$CLLM_PORT`; the kernel waits for `/health` or `/v1/models` and
  checks the cllm key in front of it. See "Bring your own engine" in docs/models.md.
- Save an engine once under `engines:` in `models.yaml` and use its name as a model's runtime (`runtime: sglang`).

## 0.6.1 (2026-12-11)

- `cllm add --engine vllm` counted weights twice for repos that keep a second copy in a subfolder, such as
  `openai/gpt-oss-20b` (`original/`). It reported 27.5 GB instead of 13.8 GB and refused GPUs the model fits. It now
  counts only the top-level shards vLLM loads.

## 0.6.0 (2026-12-11)

- `cllm bench <model>` measures a model's speed on a real GPU with one fixed request (about 2,000 tokens in, 256
  out). It starts a GPU for the model if none serves it. `--next` queues the bench instead: the relay runs it the
  next time the model is up and idle, on a GPU that started anyway. Results are logged like any request (client
  `cllm bench`), so `cllm speed` shows them as measured.
- Text models can run on vLLM instead of llama.cpp: `cllm add <repo> --engine vllm` adds a transformers-format repo
  (safetensors, AWQ or GPTQ) as `runtime: vllm`. The kernel installs vLLM at boot, spreads the model over every GPU
  and uses fp16 on T4s. llama.cpp stays the default and the engine cllm is tuned for.
- Requests served by an engine without llama.cpp's timings still record a decode speed, timed from the first token.

## 0.5.0 (2026-12-11)

- cllm no longer has a web interface. The control panel at `/admin`, the chat page at `/chat`, the llama.cpp chat UI
  at `/chat-ui/`, the cllm Agents workspace, the desktop icon (`cllm shortcut`) and the first-run welcome page are
  gone. Everything runs from the `cllm` command.
- New: `cllm connect` replaces the panel's Connect page. With no argument it lists Claude Code, opencode, Codex CLI,
  Gemini CLI, Qwen Code, Cursor, Aider and Antigravity and what it can set up for each. `cllm connect <tool>` points
  the tool's models at cllm, `--mcp` adds cllm's MCP server instead, and `--undo` restores the file from its backup.
- The rest of the panel maps to commands you already have: `cllm init` and `cllm account add` add accounts,
  `cllm up`, `cllm down` and `cllm rotate` start and stop GPUs, `cllm autoscale` changes scaling, `cllm add` adds a
  model, `cllm status` and `cllm sessions` show the pool, and `cllm doctor` runs the checks. To remove or disable an
  account, or to change a setting, edit `config.yaml`. The request log stays in `logs/requests.jsonl`.
- Running `cllm` with no command prints the help instead of opening a browser. `cllm setup` is gone, and `cllm serve`
  never opens a browser, so `--no-browser` is gone too. `cllm up` without an account tells you to run `cllm init`.
- `http://127.0.0.1:8080/` answers every client with a short JSON pointer to the APIs.
- Pinning a backend so autoscale never stops it is gone; it was only possible from the panel.
- The relay no longer keeps copies of generated images and videos (the panel's history), so the `media` folder and
  `media_max_mb` are no longer used. The `webui_port` and `panel_telemetry` settings are gone as well.
- The one-line installers no longer add a desktop icon, and `cllm uninstall` no longer looks for one.

## 0.4.7 (2026-12-11)

- The GPU lookup behind fit checks reads a model's `provider:` pin, so a `provider: kaggle` model sizes against
  Kaggle's two T4s (30 GB) instead of the selected Colab GPU. No current command fit-checks a pinned model, so
  nothing visible changes yet; `cllm speed` now uses the same lookup instead of its own copy.

## 0.4.6 (2026-12-11)

- `cllm speed` uses a measured L4 efficiency (0.70 of its memory bandwidth, from LocalScore's L4 runs) instead of the
  T4's 0.55. Speeds scaled from an L4 measurement were 25% too high: Qwen4 on Kaggle 2xT4 now estimates 28.9 tok/s
  against 26.6 measured (was 36.8).

## 0.4.5 (2026-12-11)

- `cllm speed [model]` shows the expected decode tok/s of a model on every GPU cllm can launch (T4, L4, A100, H100,
  G4, Kaggle 2xT4) without launching it. It uses your own measured requests first, then the same weights measured
  on another GPU, then a memory-bandwidth estimate, and marks the GPUs the model does not fit.
- Each request in `logs/requests.jsonl` now records the GPU that served it (`gpu`).
- A models.yaml entry can set `active_b:` (billions of parameters read per token) for MoE models whose name does
  not say it; gpt-oss-20b sets 3.6.

## 0.4.4 (2026-12-10)

- A Kaggle kernel's title now defaults to its slug. Kaggle names a pushed kernel from the title, so a `kernel_slug`
  set without a matching `kernel_title` pushed one kernel while cllm polled another, and the launch showed
  "launching" forever even after the kernel had stopped.
- The `kgN` wrapper that `cllm account add` writes runs the same kaggle CLI cllm uses. It ran a bare `kaggle`
  from PATH, which a `uv tool install` does not provide.
- `cllm account add` no longer claims an unverified Kaggle account is skipped automatically; it says its launches
  fail and where to verify the phone.

## 0.4.3 (2026-12-10)

- A backend that just came up no longer takes two queued requests that cannot fit in its context together. Before
  the relay's first `/slots` reading it now counts the last admitted request against the backend's launch context,
  instead of admitting the second one blind (two ~61K opencode requests on a 96K L4 failed with "Context size has
  been exceeded").

## 0.4.2 (2026-12-10)

- A loaded model no longer dies when the Cloudflare quick tunnel fails to open: the kernel retries for about
  5 minutes, alternating QUIC and http2, and logs cloudflared's last lines when it gives up.
- Colab runners run in their own systemd user scope, so `systemctl restart cllm`, `cllm update` or the exit of the
  shell that ran `cllm up` no longer kills a running Colab session.
- A request that times out waiting for a backend gets a 503 saying why: still waiting for a GPU, still loading,
  or the account is cooling down after an error (with the error). The "failed to start" message no longer says
  Kaggle when the launch was on Colab.
- `provider: colab|kaggle` on a model entry pins it to that provider's accounts, whatever `runtime:` says. New
  entry `qwen4-35b-a3b-cyber-kaggle` runs Qwen4 Cyber on Kaggle's two T4s (26.6 tok/s measured).
- Removed the files inherited from upstream that this fork does not use: code of conduct, contributing and security
  guides, citation file, issue and PR templates, the landing page, the PyPI page and the release and Pages workflows.

## 0.4.1 (2026-12-09)

- The panel and tool configs say GPU pool and cllm (cloud GPU) instead of naming Kaggle, since Colab runs them too.
- README and docs cover Colab, requirements, connecting tools, updating and uninstalling.

## 0.4.0 (2026-12-09)

- Renamed to cllm: the commands are `cllm` and `claude-cllm`, clients ask for model `cllm`, config lives in
  `~/.config/cllm` (`CLLM_ROOT`), and the service is `cllm.service`. Move an existing install by hand: stop
  `kllm.service`, move `~/.config/kllm` to `~/.config/cllm`, reinstall, then run `cllm install-service`.
- Colab is a runtime provider next to Kaggle, and the recommended one: `cllm init` asks which to use (Enter picks
  Colab; `--provider kaggle` keeps the Kaggle-only setup). A Colab account (`provider: colab`) gets one L4 per
  launch through the colab CLI and runs the same kernel as Kaggle, so routing, warm handoffs, rotation and idle
  stop work unchanged. Stopping a launch stops only its own Colab session.
- New model `qwen4-35b-a3b-cyber` (Qwen4 35B A3B Cyber, Q3_K_M), the Colab default: 96K context on one L4 with
  its n-gram table in host RAM, on llama.cpp b12977.
- The scheduler picks Colab accounts first and never skips them for Kaggle quota; Kaggle accounts are the overflow.
- The panel's Connect page sizes opencode's context limit from the default model instead of a fixed 256K.

## 0.3.6 (2026-12-03)

- The panel's Connect page sets up Qwen Code: it adds a `kllm` provider to `~/.qwen/settings.json`, selects it, and puts the
  key in `~/.qwen/.env`. Undo restores both files.
- New model: GLM-4.7-Flash, with a layer split across both T4s and a tensor-split fallback (thanks @d-kavinraja).
- Chat UI: the model picker keeps showing the model that is actually running (thanks @d-kavinraja).
- `kllm serve` prints a startup banner. A console that can't render it no longer stops the relay.
- Fix: vision replies now carry the model name the client asked for, so clients that check it stop rejecting them.
- README and site: a real Claude Code session on kllm up top, install in three lines, a comparison with running
  llama.cpp in a notebook yourself, and the Agents workspace.

## 0.3.5 (2026-11-19)

- Fix: valid `KGAT_` tokens were rejected on clean installs because `kaggle` 2.2.5 imports `six` without declaring it,
  and kllm misreported that import crash as invalid credentials. `six` is now declared, and environment errors say
  what actually failed instead of blaming your token.
- Fix: adding the first account to a fresh starter config (`accounts: []`) failed to save valid YAML; `yamledit` now
  converts `accounts: []` (and `null`) into a block list and cleans up temporary credential files if saving fails.
- Fix: Windows UTF-16LE / BOM `access_token` or `kaggle.json` files and non-ASCII Kaggle CLI output no longer raise
  `UnicodeDecodeError` during setup or account checks.
- Clean-room smoke tests now check the `kaggle` library import, `kaggle` CLI, credential validation on `accounts: []`,
  and adding an account to the real starter config on Linux, macOS and Windows.

## 0.3.4 (2026-11-19)

- Fix: `kllm serve` crashed in clean installs with `No module named 'numpy'`. The image-analysis code imported
  numpy and Pillow, which were never declared as dependencies. They are now declared, and loaded only when an image
  needs analysing, so a missing image library can no longer stop the relay from starting.
- `kllm update` and `kllm uninstall` work when uv or pipx is no longer on the machine: updates fall back to the
  environment's own pip, and uninstall deletes the environment and its launchers directly. On Windows the final
  step runs from cmd.exe, so it no longer tries to delete the Python it is running from.
- Every release is now installed into a clean, isolated environment and `kllm serve` is started there, on Linux,
  macOS and Windows, before it can be published. A unit test also fails on any undeclared import.

## 0.3.3 (2026-11-19)

- `kllm uninstall` removes kllm completely, after listing what it will do: stops running Kaggle GPUs and the
  relay, removes the background service and the desktop icon, undoes the tool settings the Connect page wrote,
  deletes kllm's config, state and stored token copies, and uninstalls the package with the tool that installed
  it. Your own `~/.kaggle` credentials are never touched; `--keep-config`, `--dry-run` and `--yes` are available.
- `kllm stop` stops the local relay.

## 0.3.2 (2026-11-19)

- Opening `http://127.0.0.1:8080/` in a browser now goes to the panel instead of showing an `all_down` error.
- With no Kaggle account set up, requests fail at once with a pointer to the panel, instead of waiting up to
  20 minutes for a GPU that cannot start.
- `local_fallback` is off by default. Configs written by 0.3.0 and 0.3.1 had it on for a server most machines do
  not run; kllm switches it off once on the next `kllm serve` (a fallback you enabled yourself is left alone).
- `kllm serve` opens the panel in your browser (the welcome page on a first run). It never does this for
  the background service, over SSH or on a headless machine; `--no-browser` turns it off.
- Desktop icon: `kllm shortcut` adds a kllm icon to the desktop and app menu (Windows, macOS, Linux) that
  starts kllm and opens the panel with no terminal window. The one-line installers add it automatically.
- Update checks: kllm looks for a newer version on PyPI once a day in the background and says so in the terminal
  and the panel. `kllm update` upgrades with the tool that installed it (uv, pipx, pip or git).
  Turn checks off with `update_check: false`.

## 0.3.1 (2026-11-18)

- PyPI page: images load from absolute URLs, richer metadata and project links.
- Docs: `qwen3.8-27b` family and real usage numbers; community files, issue templates and a landing page.

## 0.3.0 (2026-11-18)

First public release, published to PyPI as `kllm-gateway`.

- One-command install: `pipx install kllm-gateway`, `uv tool install kllm-gateway`, or the one-line
  installers for machines without Python.
- Setup in the browser: `kllm` opens the panel; the first-run page takes a Kaggle token or a dropped
  `kaggle.json`. Existing `~/.kaggle` credentials are picked up automatically.
- No GitHub token needed: kernels report their tunnel URL over ntfy, encrypted and signed with a per-install
  secret. A private gist remains optional.
- Linux, macOS and Windows, Python 3.10 to 3.13, with CI on all three.
