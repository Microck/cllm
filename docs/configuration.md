# Configuration and reference

Everything lives in one folder: `$CLLM_ROOT`, else the checkout, else `~/.config/cllm` (Windows:
`%APPDATA%\cllm`). `cllm init` writes it; this page is for when you want to know what it holds.

## How do I point each tool at cllm?
| Harness | How | Notes |
|---|---|---|
| Claude Code | `claude-cllm [claude args]` | Picks your default model if running (else `$CLLM_MODEL`, else whatever runs), sets the context window from the live backend, lean tool set (`LEAN=0` keeps MCP). |
| opencode | `opencode -m cllm/cllm` or `cllm/<model key>` | `cllm connect opencode` adds the provider and sizes `limit.context` from the default model. By hand: merge `clients/opencode.jsonc` into `~/.config/opencode/opencode.jsonc`. |
| OpenAI-compatible | `http://127.0.0.1:8080/v1` (the relay itself) | model `cllm` = whatever runs, or a model key. No key from this machine. |
| Anthropic API | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` | the relay; no key needed locally. |
| Other tools | `cllm connect` | Lists Codex CLI, Gemini CLI, Qwen Code, Cursor, Aider and Antigravity with what it can set up; `cllm connect <tool> [--mcp]` writes the config (backup first), `--undo` restores it. |
| Other devices | `remote_enabled: true` (or `cllm remote`), or your LAN | public tunnel / LAN to the relay's model API only, gated by `gateway_api_key` (`Authorization: Bearer` or `x-api-key`). |

## Why did Claude Code auto-compact after one or two prompts?
Claude Code reserves an autocompact buffer of ~13K + its max-output setting (32K by default) out of
the context window. With a 60K window that left ~22K usable. `claude-cllm` now uses the backend's
real window (256K for the default model) and sizes max-output to the model: **~224K usable**
(Qwen3.6) / ~64K (Qwen3-Coder). Check any time with `claude-cllm -p /context`.

## How do remote access, the gateway key and LiteLLM work?
- **Local clients need no key.** Requests from 127.0.0.1/::1 are trusted. Anything else (LAN, tunnel)
  must send `gateway_api_key` and may only use the model API (`/v1/*`); `/admin`, `/mcp` and
  `/__relay` stay local-only. With no real key configured, non-local requests are refused. A tunnel
  connects from localhost but adds `X-Forwarded-For`/`CF-Connecting-IP`, so it is correctly treated as remote.
- **Remote tunnel** is off by default: `remote_enabled: true` makes `cllm serve` keep a cloudflared quick
  tunnel up (the binary is downloaded into the config dir on first use only); `cllm remote` runs it alone.
  `cllm serve` prints the tunnel URL when it is up.
- **LiteLLM is optional and off.** The relay already speaks OpenAI and Anthropic. If you want LiteLLM's
  usage UI: `uv tool install --force 'cllm-gateway[litellm] @ git+https://github.com/Microck/cllm'`, set `litellm_enabled: true`, `cllm litellm-config`, and run
  `litellm --config <root>/litellm/config.yaml --port 4000` (or `systemd/cllm-litellm.service`, edit its paths).
  `cllm doctor` then checks it too.
- **Runtime and Colab accounts:** `runtime: colab` or `runtime: kaggle` picks which accounts launch. A Colab account
  is `{name: colab, provider: colab}` with optional `auth: oauth2|adc` (the colab CLI's own sign-in) and
  `gpu: T4|L4|A100|H100|G4` (default L4). Colab sessions spend compute units, not Kaggle quota.
  A model entry with `provider: colab` or `provider: kaggle` in `models.yaml` ignores `runtime:` and launches only on
  that provider's accounts, so the same weights can appear twice in a model picker, one per GPU.
- **Wait limits:** `autoscale.max_wait_seconds` (default 1200) is how long a request waits for a backend to start
  before it gets a 503 that says whether the launch is queued, loading or cooling down. Keep it at or below your
  client's timeout (opencode: `headerTimeout`). `autoscale.queue_timeout_seconds` (default 240) is when a launch still
  waiting for a GPU counts as stuck; with a single account, raise it so a queued Colab launch keeps retrying.
- **Accounts without wrapper scripts:** per account, `kaggle_json: /path/kaggle.json` or
  `kaggle_config_dir: /dir/with/kaggle.json` (credentials go to the kaggle CLI by environment, never on
  the command line). Old `kg1..kgN` wrapper scripts keep working when neither key is set.
- **Rendezvous:** sealed ntfy messages by default (`rendezvous_secret`, `ntfy_server`); optional private GitHub
  gist (`rendezvous: gist`, `gist_id`, `gist_token`), in which case the PC talks to the gist API directly.

## Can I run the relay and supervisor separately?
`cllm relay` and `cllm watch` still work separately (and `systemd/cllm-relay.service`,
`cllm-supervisor.service`): `cllm serve` is the same two in one process. Only one supervisor runs at a
time (a lock in `state/`), so mixing them is safe but pointless: don't run two relays on one port.

## Where is each part in the code?
| path | role |
|---|---|
| `gateway/relay.py` | local endpoint: routing, failover, stream conversion, loop guard, request log, `/admin/api/state` |
| `gateway/auth.py` | `gateway_api_key` check for non-local callers (replaces LiteLLM's key) |
| `gateway/rendezvous.py` | kernel status/URL handoff: sealed ntfy (default) or private gist |
| `gateway/sealbox.py` | encrypt-then-MAC for rendezvous messages (stdlib HMAC-SHA256) |
| `gateway/setup.py`, `gateway/service.py` | `cllm init` wizard; `cllm install-service` (systemd / launchd) |
| `gateway/tunnel.py` | optional cloudflared tunnel (downloaded on demand) |
| `gateway/claude_launcher.py` | `claude-cllm` as a console script (Python port of `bin/claude-cllm`) |
| `gateway/accounts.py`, `gateway/yamledit.py` | `cllm account add`, comment-preserving YAML edits |
| `gateway/connect.py` | `cllm connect`: write and undo tool configs (Claude Code, opencode, Codex and others) |
| `gateway/spawner.py`, `gateway/mcp_server.py` | `cllm spawn` / `cllm subagents` and the MCP server (`/mcp`, `cllm mcp`) |
| `gateway/supervisor.py` | health, failover, rotation, keep-alive |
| `gateway/orchestrator.py` | render + push kernels, promote ready backends, stop |
| `gateway/speed.py` | `cllm speed`: expected tok/s per GPU from measured requests and the bandwidth roofline; `cllm bench`: the fixed bench request |
| `gateway/inspect_model.py` | `cllm add`: inspect a HF repo, write the `models.yaml` entry |
| `gateway/media.py` | runtimes/kinds, image/video routing helpers |
| `gateway/common.py` | config, model registry, locked state file |
| `gateway/colab.py` | Colab runtime: the runner that allocates a session, copies the kernel over SSH and stops the session |
| `kernel/server_kernel.tmpl.py` | what runs on Kaggle or Colab: llama.cpp CUDA binary or diffusers runtime, warm-up, keep-alive proxy, tunnel, heartbeats |
| `models.yaml` | model registry (sampling and llama-server flags per model) |
| `templates/` | patched chat templates shipped to kernels |
| `bin/claude-cllm` | Claude Code launcher (bash version; the installed `claude-cllm` is the Python one) |
| `pyproject.toml` | package metadata (PyPI name `cllm-gateway`; commands `cllm`, `claude-cllm`); deps: fastapi, uvicorn, httpx, pyyaml, kaggle |
| `clients/opencode.jsonc` | opencode provider |
| `tests/` | unit tests: loop guard, scheduler, rendezvous (ntfy + gist), accounts, gateway key, init, service files, diffusers kernel (fake pipeline), media relay, cllm add |
