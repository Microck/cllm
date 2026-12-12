# Models and engines

`cllm models` lists the catalog. A key selects the model, while `cllm` follows the running chat pool or your default. Use `cllm model KEY` to change that default. `cllm up --model KEY` prewarms a model without changing it.

## Add a model

```sh
cllm add Qwen/Qwen2.5-0.5B-Instruct-GGUF --dry-run
cllm add Qwen/Qwen2.5-0.5B-Instruct-GGUF --name small --ctx 8192
cllm speed small
```

Inspection reads repository metadata and bounded file headers. Use `--file` to pick an exact GGUF or quantization and `--engine vllm` for compatible safetensors repositories. Memory and speed estimates depend on model size, context and GPU. `cllm bench KEY` measures a running model. `--next` queues a measurement for an idle backend.

The editable `models.yaml` starts as a copy of the bundled [catalog](../models.yaml). Keep custom templates beside that file. A model may specify `alias_of` or name an engine defined under `engines`. For llama.cpp, set `hf`, `file` or `quant`, and `ctx`. Engine arguments follow the built-in defaults. An optional `mmproj` enables native vision. For text-only engines the gateway replaces embedded images with pixel measurements, which cannot identify objects or read text.

A custom engine supplies `runtime: custom`, an optional `setup` command and a `start` command. These run on the provider in a private working directory. The environment includes `CLLM_PORT`, `CLLM_CTX`, `CLLM_MODEL_HF`, `CLLM_GPUS` and `CLLM_API_KEY`. The server must answer `/health`, list its model on `/v1/models` and accept an OpenAI chat warmup. Only use commands and model repositories you trust.

## Check tool calls on Colab

The small `validate-3b` model can answer chat prompts but may write a tool call as plain text. For a tool test, the following configuration passed both the OpenAI and Anthropic checks on a single Colab T4. Start with a running gateway and an idle pool. These commands start a billable GPU and change the default model.

```sh
cllm add unsloth/Qwen3-4B-Instruct-2507-GGUF --name qwen3-tools --ctx 16384 --default --file Qwen3-4B-Instruct-2507-Q4_K_M.gguf
cllm up --model qwen3-tools
cllm doctor
cllm down
```

The 16K context is enough for this test. For long Claude Code sessions, choose a larger context that fits your GPU.

## Images and video

Send JSON containing a model key and prompt to `/v1/images/generations` or `/v1/videos/generations`. Set `default_image_model` or `default_video_model` to select a default per route. Diffusers, FastVideo and ComfyUI options belong in the model's `opts`. Media generation uses a single slot per backend.

## Experimental distributed models

Swarm models require a reachable hub and enough free accounts and slots for every stage. Enable the hub explicitly with `swarm.enabled`, set a private `swarm.hub_key`, and set `swarm.hub_url` to the hub origin. Use TLS outside loopback. Shards exchange binary frames over WebSockets. The pool admits requests only when all stages are ready. Missing weights fail the launch. The catalog's experimental throughput figures are estimates.

For a custom llama.cpp build on Kaggle, set the repository and ref on the default model, then run `cllm cache` to build its private dataset. Use `prefer_cached_binary: true` only with models that use that build. Official release pins use the requested CUDA archives by default.
