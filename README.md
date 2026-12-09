<p align="center">
  <img src=".github/assets/logo.png" width="140" alt="kllm-colab logo">
</p>

<h1 align="center">kllm-colab</h1>

<p align="center">
  <a href="https://github.com/Microck/kllm-colab/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Microck/kllm-colab/tests.yml?branch=main&style=flat-square&label=tests&color=000000" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-mit-000000?style=flat-square" alt="license"></a>
</p>

---

`kllm` runs open-weight models on a free or low-cost cloud GPU and gives you a local OpenAI-compatible endpoint for opencode, Claude Code or your own code. the first request starts the GPU and waits through the cold start, and the GPU stops itself after 25 idle minutes. any GGUF model from Hugging Face that fits the GPU works. this is a fork of [SANTHAN-KUMAR/kllm](https://github.com/SANTHAN-KUMAR/kllm) that adds Google Colab as a runtime next to Kaggle.

[how it works](docs/how-it-works.md) | [models](docs/models.md) | [configuration](docs/configuration.md) | [troubleshooting](docs/troubleshooting.md)

## install

```bash
uv tool install git+https://github.com/Microck/kllm-colab   # or: pipx install git+https://...
```

then set up one runtime.

### colab

uses one Colab GPU (an L4 unless you pick another) and spends your Colab compute units. install the [colab cli](https://pypi.org/project/google-colab-cli/) and sign in once:

```bash
uv tool install google-colab-cli
colab usage                        # signs you in and shows your compute units
kllm init --provider colab         # --colab-gpu T4|L4|A100|H100|G4, --colab-auth adc for gcloud credentials
```

### kaggle

uses two T4s (2x16 GB) and Kaggle's free weekly GPU hours. you need a phone-verified Kaggle account. create a token at kaggle.com → settings → api → create new token, then either paste it into the panel on first run or:

```bash
kllm init --provider kaggle --account ~/.kaggle/kaggle.json
```

read Kaggle's [acceptable use policy](https://www.kaggle.com/aup) first: it forbids server farming, and a persistent inference endpoint comes close.

## run

```bash
kllm install-service               # or: kllm serve
```

the relay and panel live at `http://127.0.0.1:8080`. point any client at `http://127.0.0.1:8080/v1` with model `kllm`, or run `opencode -m kllm/kllm`. `claude-kllm` starts Claude Code on the same endpoint.

## models

```bash
kllm models                                  # what's installed
kllm add org/Some-Model-GGUF:Q4_K_M --default
```

`kllm add` picks the quant and context for the selected GPU and warns when a model will not fit. gated repos need `hf_token` in `config.yaml`.

## runtimes

| | colab | kaggle |
| --- | --- | --- |
| gpu | one T4 (15 GB), L4 (22.5 GB, default), A100 (40 GB), H100 (80 GB) or G4 (96 GB) | two T4s, 30 GB |
| cost | colab compute units | free, about 30 h per week |
| cold start | about 7 min | 8 to 20 min, longer when Kaggle queues |

only the selected runtime ever launches. switch the runtime or the Colab GPU in the panel under settings, or with `runtime:` and the colab account's `gpu:` in `config.yaml`. bigger GPUs spend compute units faster.

## license

MIT, see [LICENSE](LICENSE).
