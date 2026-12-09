# cllm

Runs open-weight models on a Colab or Kaggle GPU and serves them as a local OpenAI-compatible endpoint for opencode, Claude Code or your own code.

This npm package is a launcher. cllm is written in Python, so the first run installs the matching release with [uv](https://docs.astral.sh/uv/), which you need on your machine.

```bash
npx @microck/cllm init --provider colab      # or: npm i -g @microck/cllm
cllm install-service
```

Setup, models and configuration are in the [main README](https://github.com/Microck/cllm#readme).
