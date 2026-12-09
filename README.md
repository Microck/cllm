<p align="center">
  <img src=".github/assets/kllm-colab-logo.png" width="120" alt="kllm-colab logo">
</p>

<h1 align="center">kllm-colab</h1>

<p align="center">
  <a href="https://github.com/Microck/kllm-colab/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/Microck/kllm-colab/tests.yml?branch=main&style=flat-square&label=tests&color=000000" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-mit-000000?style=flat-square" alt="license"></a>
</p>

---

`kllm` gives opencode, Claude Code and any OpenAI-compatible client a local endpoint backed by a GPU in the cloud. the first request starts a Colab L4 (or Kaggle's two T4s), waits through the cold start, and the GPU stops itself after 25 idle minutes. this is a fork of [SANTHAN-KUMAR/kllm](https://github.com/SANTHAN-KUMAR/kllm) that adds Colab as a runtime.

[how it works](docs/how-it-works.md) | [models](docs/models.md) | [configuration](docs/configuration.md) | [troubleshooting](docs/troubleshooting.md)

## quickstart

install [google-colab-cli](https://pypi.org/project/google-colab-cli/) and sign in once with `colab new`, then:

```bash
uv tool install git+https://github.com/Microck/kllm-colab
kllm init                # pick colab (default) or kaggle
kllm install-service     # relay + panel on http://127.0.0.1:8080
```

point your client at `http://127.0.0.1:8080/v1` with model `kllm`, or run `opencode -m kllm/kllm`.

## runtimes

| | colab | kaggle |
| --- | --- | --- |
| gpu | one L4, 24 GB | two T4s, 2x16 GB |
| billed as | colab compute units | 30 h per week, free |
| default model | `qwen4-35b-a3b-cyber` (98k context) | `qwen3.6-35b-abliterated` |

only the selected runtime ever launches. switch it in the panel under settings, or set `runtime:` in `config.yaml`. on a Colab L4 the first answer arrives about 7 minutes after a cold start, then runs at about 54 tokens/s.

kaggle's terms forbid using notebooks as a server farm, and a persistent inference endpoint is close to that, so read their [acceptable use policy](https://www.kaggle.com/aup) before choosing it.

## license

MIT, see [LICENSE](LICENSE).
