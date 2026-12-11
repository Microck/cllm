<div align="center">
  <img src=".github/assets/logo.png" width="128" height="128" alt="cllm logo">
  <h1>cllm</h1>
  <p>open-weight models on a Colab or Kaggle GPU, served as a local OpenAI-compatible endpoint.</p>
  <p>
    <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="https://shieldcn.dev/github/license/Microck/cllm.svg?variant=secondary&amp;size=xs&amp;logo=false&amp;mode=dark"><img src="https://shieldcn.dev/github/license/Microck/cllm.svg?variant=secondary&amp;size=xs&amp;logo=false&amp;mode=light" alt="license"></picture></a>
    <a href="pyproject.toml"><picture><source media="(prefers-color-scheme: dark)" srcset="https://shieldcn.dev/badge/python-3.10%2B.svg?variant=secondary&amp;size=xs&amp;logo=false&amp;mode=dark"><img src="https://shieldcn.dev/badge/python-3.10%2B.svg?variant=secondary&amp;size=xs&amp;logo=false&amp;mode=light" alt="python 3.10+"></picture></a>
  </p>
</div>

---

`cllm` runs open-weight models on a Colab or Kaggle GPU and gives you a local endpoint that speaks both the OpenAI API (`/v1/chat/completions`) and the Anthropic API (`/v1/messages`), so opencode, Claude Code or your own code can use them. the first request starts the GPU and waits through the cold start, and the GPU stops itself after 25 idle minutes. any GGUF model from Hugging Face that fits the GPU works, and diffusers image and video models run the same way.

## requirements

- Python 3.10 or newer. `uv tool install` fetches it for you if it's missing.
- a Google account with Colab compute units, or a phone-verified Kaggle account.
- the Colab runtime needs Linux or macOS, because it drives the GPU over OpenSSH. Kaggle also works on Windows.
- for the npm install: Node 18 or newer, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

## install

```bash
uv tool install git+https://github.com/Microck/cllm   # or: pipx install git+https://github.com/Microck/cllm
npm i -g @microck/cllm                               # same thing through npm; installs with uv on first run
```

then set up one runtime.

### colab

uses one Colab GPU (an L4 unless you pick another) and spends your Colab compute units. install the [colab cli](https://pypi.org/project/google-colab-cli/) and sign in once:

```bash
uv tool install google-colab-cli
colab usage                        # signs you in and shows your compute units
cllm init --provider colab         # --colab-gpu T4|L4|A100|H100|G4, --colab-auth adc for gcloud credentials
```

### kaggle

uses two T4s (2x16 GB) and Kaggle's free weekly GPU hours. create a token at kaggle.com → settings → api → create new token, then run:

```bash
cllm init --provider kaggle --account ~/.kaggle/kaggle.json
```

read Kaggle's [acceptable use policy](https://www.kaggle.com/aup) first: it forbids server farming, and a persistent inference endpoint comes close.

## run

```bash
cllm install-service               # runs at login; or run `cllm serve` in a terminal
```

the relay listens on `http://127.0.0.1:8080` (`relay_port` in `config.yaml` changes it). requests from this machine need no key. cllm has no web interface: everything runs from the `cllm` command, and `cllm --help` lists it all.

## connect your tools

`cllm connect` finds Claude Code, opencode, Codex CLI, Gemini CLI, Qwen Code, Cursor, Aider and Antigravity, and shows what it can set up for each. every change keeps a backup, and `--undo` puts the file back.

```bash
cllm connect                       # list the tools on this machine and their state
cllm connect opencode              # add the cllm provider to opencode's config
cllm connect claude-code --mcp     # add cllm's MCP server to Claude Code (spawn subagents from it)
cllm connect opencode --undo       # restore opencode's config from the backup
```

after that:

```bash
claude-cllm                        # Claude Code on cllm, with the context window sized to the running model
opencode -m cllm/cllm
```

anything else that speaks the OpenAI API can use base URL `http://127.0.0.1:8080/v1` and model `cllm`, which means whatever model is running or the default one. to reach cllm from another device, set `gateway_api_key` and either `remote_enabled: true` in `config.yaml` or run `cllm serve --remote`.

## models

```bash
cllm models                                  # what's installed
cllm speed qwen4-35b-a3b-cyber               # expected tok/s on each GPU, no launch
cllm bench qwen4-35b-a3b-cyber --next        # measure it for real the next time it runs
cllm add Qwen/Qwen2.5-7B-Instruct-AWQ --engine vllm   # serve a transformers repo with vLLM instead of llama.cpp
# or any engine: `runtime: custom` with your own setup/start commands (docs/models.md)
cllm add org/Some-Model-GGUF:Q4_K_M --default
cllm add org/Some-Model-GGUF --dry-run       # show the pick without saving it
```

`cllm add` picks the quant and context for the selected GPU and warns when a model will not fit. gated repos need `hf_token` in `config.yaml`. [docs/models.md](docs/models.md) covers the shipped models and image and video models.

## runtimes

| | colab | kaggle |
| --- | --- | --- |
| gpu | one T4 (15 GB), L4 (22.5 GB, default), A100 (40 GB), H100 (80 GB) or G4 (96 GB) | two T4s, 30 GB |
| cost | colab compute units | free, about 30 h per week |
| cold start | about 7 min | 8 to 20 min, longer when Kaggle queues |
| default model | `qwen4-35b-a3b-cyber` | `qwen3.6-35b-abliterated` |

only the selected runtime ever launches. switch the runtime or the Colab GPU with `runtime:` and the colab account's `gpu:` in `config.yaml`. bigger GPUs spend compute units faster.

## update and uninstall

```bash
uv tool install --force git+https://github.com/Microck/cllm   # or: npm i -g @microck/cllm@latest
systemctl --user restart cllm                                # if you used install-service
cllm uninstall                                               # lists what it removes, then stops GPUs and deletes everything
```

`cllm update` only checks PyPI, where this fork is not published, so update with the commands above.

## when something breaks

run `cllm doctor`. it checks the relay, the GPU pool, context size, tool calls and speed, and prints the command that fixes each failing check. [docs/troubleshooting.md](docs/troubleshooting.md) covers the common errors.

## docs

- [how it works](docs/how-it-works.md): the relay, the kernel, autoscale and how sessions move between GPUs
- [models](docs/models.md): the shipped models, `cllm add`, image and video models
- [configuration](docs/configuration.md): `config.yaml`, remote access, where each part is in the code
- [troubleshooting](docs/troubleshooting.md)
- [changelog](CHANGELOG.md)

## credits

cllm is a fork of [kllm](https://github.com/SANTHAN-KUMAR/kllm) by SANTHAN-KUMAR, which built the relay, the Kaggle kernel and almost everything else here. this fork adds Google Colab as a runtime, a GPU picker that sizes models to the selected GPU, and the cllm name. the [changelog](CHANGELOG.md) lists the changes.

## license

MIT, see [LICENSE](LICENSE).
