# Models

cllm ships a registry of models in `models.yaml` and can add any GGUF or diffusers repo from Hugging Face.

## Which chat model should I use?
| key | what | context | measured on 2×T4 |
|---|---|---|---|
| **qwen4-35b-a3b-cyber** (Colab default) | Qwen4-35B-A3B MoE, Q3_K_M with its n-gram table kept in host RAM | 96K | runs on one Colab L4 |
| **qwen4-35b-a3b-cyber-kaggle** | the same weights pinned to Kaggle (`provider: kaggle`) | 96K | 26.6 tok/s on 2×T4 (2026-12-10) |
| **qwen3.8-27b** (+ `-vision`, `-abliterated`, `-256k` variants) | Qwen3.8-27B dense, thinking; highest answer quality | 128K (256K variants) | 16 to 19 t/s median over 6,889 real requests (99.3% success, up to 190K context) |
| **qwen3.6-35b-abliterated** (Kaggle default) | Qwen3.6-35B-A3B MoE, thinking | **256K** | 70 t/s short · 54 t/s @ 90K · 43 t/s @ 209K |
| qwen3-coder-30b-abliterated | Qwen3-Coder-30B-A3B MoE, no thinking | 96K | 84 t/s short · 48 t/s @ 43K · 35 t/s @ 84K |
| gpt-oss-20b-abliterated | gpt-oss-20B MoE, reasoning | 128K | unverified |
| qwen3-30b-a3b / qwen3-32b / qwq-32b / r1-distill-32b / coder-32b (abliterated) | older dense/MoE | 32K | unverified |

Which one?
- **Best answers:** `qwen3.8-27b`. A dense 27B, so it decodes at 16 to 19 t/s instead of 40+, but it was the
  daily driver for over 6,800 requests. Pick `qwen3.8-27b-vision-abliterated-256k` to paste screenshots and keep 256K of context.
- **Quality first, long sessions:** `qwen3.6-35b-abliterated`. In a 4-turn Claude Code session that
  grew past 55K tokens it gave the most precise code summaries and perfect recall of early context.
  It thinks before answering, so short replies take a few seconds longer.
- **Fastest turnaround:** `qwen3-coder-30b-abliterated`. Same tool-call reliability, no thinking,
  but 96K context and slightly more prone to confident mistakes in long summaries.
- Run both at once on two accounts (`cllm up --model qwen3-coder-30b-abliterated`), then pick per
  session: `CLLM_MODEL=qwen3-coder-30b-abliterated claude-cllm`.

Add any GGUF with `cllm add <repo>`. On Kaggle, keep weights + KV under ~28 GB. On Colab the selected GPU sets the limit. Image and video models: see *Any model* below.

## How fast will a model run on each GPU?
`cllm speed [model]` prints the expected decode tok/s on every GPU cllm can launch, without launching anything:

```
qwen4-35b-a3b-cyber  (~18 GB)
  GPU     VRAM   tok/s  prefill  source
  H100      80   193.5        -  scaled from L4
  A100      40   106.6        -  scaled from L4
  L4      22.5    37.9     1930  measured, 27 requests  <- this model's GPU
  2xT4      30    28.9        -  scaled from L4
```

- **measured:** the median speed of your own requests on that GPU. Every request in `logs/requests.jsonl` records
  its GPU.
- **scaled:** the same weights measured on another GPU, adjusted for the two GPUs' memory bandwidth.
- **estimate:** nothing measured yet. Decode reads every active weight once per token, so the estimate is the GPU's
  memory bandwidth divided by the active weight size, times an efficiency per GPU taken from the llama.cpp CUDA
  scoreboard and LocalScore (localscore.ai).
  The model name gives the active size (`35B-A3B` is 3B active). For a name that does not, set `active_b:` on the
  entry (gpt-oss-20b: `active_b: 3.6`).

Estimates land within about 25% of the speeds measured on 2×T4 and L4 (Qwen4 on Kaggle: 28.9 estimated, 26.6
measured), but a model can be far off: Qwen4 Cyber estimates 85.9 tok/s on an L4 and measures 37.9. Use estimates to
rank GPUs, not as a promise, and bench the model to get a real number.

No public database has llama.cpp speeds per model, quant and GPU, and llama.cpp cannot time a model without loading
its weights, so a real number needs one run on a GPU:

```bash
cllm bench qwen4-35b-a3b-cyber          # now: starts a GPU for it if none serves it, waits, prints tok/s
cllm bench qwen4-35b-a3b-cyber --next   # queue it: runs the next time the model is up and idle
cllm bench                              # list the queue
```

The bench is one fixed request: about 2,000 tokens of prompt (prefill speed) and a long essay capped at 256 tokens (decode
speed). It goes through the relay like any request, so it lands in `logs/requests.jsonl` (client `cllm bench`) and
`cllm speed` shows it as measured. A queued bench costs nothing extra: it uses a GPU that started anyway.

## Can I use another engine than llama.cpp?
Yes, for text models: vLLM, or any engine you bring yourself (below). llama.cpp stays the main engine: it is the one cllm tunes and tests, and it is the only
one `cllm speed` can estimate (it reads GGUF quant sizes). vLLM is opt-in per model:

```bash
cllm add Qwen/Qwen2.5-7B-Instruct-AWQ --engine vllm    # a transformers repo (safetensors: bf16, AWQ or GPTQ)
```

This writes an entry with `runtime: vllm`. To switch an existing entry, set `runtime: vllm` and point `hf:` at a
transformers-format repo; vLLM does not take the GGUF files llama.cpp uses. On launch the kernel installs vLLM
(2 to 4 minutes on each boot), runs `vllm serve` across every GPU (both T4s on Kaggle), and uses fp16 on T4s, which
have no bf16. vLLM serves both the OpenAI and Anthropic APIs. Coding tools send tools on every request, and vLLM
needs a tool-call parser for the model's family to accept them: `cllm add` writes one into the entry's `args`
(Qwen, Llama, Mistral, gpt-oss, DeepSeek V3, GLM-4.5 and Gemma 4 families) and warns when it knows none.

What differs from llama.cpp:
- vLLM is faster when many requests run at once on a big GPU (A100, H100). For one user on a T4 or L4, llama.cpp is
  usually as fast and starts minutes sooner.
- The relay's per-slot context checks read llama.cpp's `/slots`, so they do not apply; vLLM queues requests itself.
- Its speed in the request log is timed from the first token, not reported by the engine, so it reads slightly low.
- New `runtime: vllm` entries are tagged `unverified` until you have run them.

### Bring your own engine
Any other engine can serve a text model with `runtime: custom`. The entry gives two shell commands: `setup` runs
once per boot (install or build the engine, download weights), and `start` must leave an OpenAI-compatible server
running on `127.0.0.1:$CLLM_PORT`. Both run in their own folder on the GPU machine, with these variables set:

| Variable | Value |
|---|---|
| `CLLM_PORT` | the port the server must listen on |
| `CLLM_MODEL_HF` | the entry's `hf` |
| `CLLM_CTX` | the entry's `ctx` (32768 if unset) |
| `CLLM_GPUS` | how many GPUs the machine has |
| `CLLM_API_KEY` | the cllm key, if your engine wants one |
| `HF_TOKEN` | your HuggingFace token, when `hf_token` is set in `config.yaml` |

```yaml
sglang-qwen3-8b:
  runtime: custom
  hf: Qwen/Qwen3-8B
  ctx: 32768
  setup: pip install -q "sglang[all]"
  start: python -m sglang.launch_server --model-path "$CLLM_MODEL_HF" --host 127.0.0.1 --port "$CLLM_PORT" --context-length "$CLLM_CTX"
  start_timeout: 1800        # seconds to wait for the server (default 1800)
  vram_gb: 21                # optional: lets `cllm speed` mark GPUs it does not fit
  desc: "Qwen3-8B on SGLang"
```

To reuse an engine across models, save it once under `engines:` at the top level of `models.yaml` and use its name
as the runtime. A model's own `setup` or `start` overrides the saved one.

```yaml
engines:
  sglang:
    setup: pip install -q "sglang[all]"
    start: python -m sglang.launch_server --model-path "$CLLM_MODEL_HF" --host 127.0.0.1 --port "$CLLM_PORT" --context-length "$CLLM_CTX"

models:
  qwen3-8b-sglang:
    runtime: sglang
    hf: Qwen/Qwen3-8B
  qwen25-7b-sglang:
    runtime: sglang
    hf: Qwen/Qwen2.5-7B-Instruct
```

Tested recipe: [Tintero](https://github.com/GodGMN/tintero) serving Inkling-2-Mini. On a Colab L4 the setup takes
about 8 minutes (build from source, 18 GB download) and `cllm bench` measured 45.4 tok/s decode and 1,384 tok/s
prefill. The 12 GB preset keeps the hottest experts in VRAM and the rest in RAM; on a GPU with 24 GB or more, use
`docs/inkling2-mini/cuda-24gb-fp4.json` instead.

```yaml
engines:
  tintero:
    setup: |
      set -e
      git clone -q --depth 1 https://github.com/GodGMN/tintero .
      pip install -q ninja -U huggingface_hub -r docker/requirements.txt
      cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=native
      cmake --build build --target tintero
      hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
      python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-IQ4_NL.gguf --out ik2 --chat-template tools/ik2/chat_template.jinja
    start: exec python serve/server.py --engine tintero --config docs/inkling2-mini/cuda-12gb-tiered.json --host 127.0.0.1 --port "$CLLM_PORT"

models:
  inkling-2-mini:
    runtime: tintero
    provider: colab
    hf: ggml-org/Inkling-2-Mini-GGUF
    ctx: 32768
```

The kernel counts the engine as up once it answers a one-token chat request (some servers answer `/health` while
the model still loads), sends each request under the model id the engine lists in `/v1/models`, and checks the cllm
key in front of it, so the engine needs no key check of its own. When setup fails or the server never comes up, the launch fails
at stage `custom_setup` or `server_health`, and the engine's output is in `llama-server.log` in the kernel's working
folder. Custom engines are experimental by design: cllm has no fit check or speed estimate
for them (`cllm bench` measures them like any model), and the example above is a sketch, not a tested recipe.

## How do I add a model, or run image and video models?
Every model in `models.yaml` has a **runtime** and a **kind**: `runtime: llama.cpp` (the default, all
the abliterated chat models above) or `runtime: diffusers` for image and video pipelines;
`kind: chat | image | video`. Existing entries need no edits. Image/video models run in the same
Kaggle kernel (fp16: the T4 has no bf16), behind the same tunnel keep-alive and relay, and are
autoscaled like chat models (a request for a model that is not running starts it).

**Add a model with one command:**
```bash
cllm add mradermacher/Some-Model-abliterated-i1-GGUF            # GGUF -> llama.cpp chat model
cllm add https://huggingface.co/org/name --file Q5_K_M --ctx 65536 --name my-model --default
cllm add stabilityai/sdxl-turbo                                 # diffusers repo -> image model
cllm add Lightricks/LTX-Video --dry-run                         # inspect only: prints the entry, writes nothing
cllm up --model sdxl-turbo                                      # or just send a request: autoscale starts it
```
`cllm add` asks the HuggingFace API (public repos need no token; `hf_token` in `config.yaml` for gated ones):
- **GGUF repo**: lists the `.gguf` files (split files grouped) and picks the best quant that fits the selected GPU (two T4s on Kaggle, the
  chosen Colab GPU otherwise) with room for context (imatrix `i1-Q4_K_M`, then `Q4_K_M`, `Q4_K_S`/`IQ4_XS`; `Q5_K_M` when the model is small),
  reads the context length and KV shape from the GGUF header, bounds `ctx` by VRAM, estimates VRAM, and writes
  sampling flags by family (coder: temp 0.7/top-p 0.8; Qwen3/thinking: 0.6/0.95/top-k 20 + reasoning flags) plus
  an f16 KV cache, and `-sm tensor` when there are two GPUs. mmproj, imatrix and LoRA adapter files are skipped.
  The fit check counts all weights as VRAM, so it can call a model too big that a hand-tuned `models.yaml` entry
  runs by keeping part of it in host RAM (as `qwen4-35b-a3b-cyber` does on an L4). Entries are appended to `models.yaml` (comments untouched, always valid YAML).
- **diffusers repo** (`model_index.json`): image or video from the pipeline class (Wan, LTX, CogVideoX,
  HunyuanVideo, Mochi are video), fp16 footprint from the safetensors sizes, per-family default size/steps/frames.
  Image-to-video pipelines (they need an input image) are refused.
- **anything else** (a transformers-format LLM, for example): a clear error and GGUF repos to look for.

**Calling them** (through the relay; `model` routes to the backend serving it, one request at a time per
backend; `model` may be omitted/any alias when only one model of that kind exists, or set
`default_image_model` / `default_video_model` in `config.yaml`):
```bash
# image: OpenAI Images API (b64_json by default; response_format "url" returns a data: URL)
curl -s http://127.0.0.1:8080/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model": "sdxl-turbo", "prompt": "a lighthouse at dusk, oil painting", "size": "512x512", "n": 1,
  "negative_prompt": "blurry", "steps": 4, "guidance_scale": 0, "seed": 42}' \
 | python3 -c "import sys,json,base64; d=json.loads(sys.stdin.read()); open('out.png','wb').write(base64.b64decode(d['data'][0]['b64_json']))"

# video: cllm-specific, returns an mp4 as base64
curl -s http://127.0.0.1:8080/v1/videos/generations -H 'Content-Type: application/json' -d '{
  "model": "ltx-video", "prompt": "waves rolling onto a beach", "size": "704x480", "num_frames": 49, "fps": 24,
  "steps": 30, "guidance_scale": 3, "seed": 1}' \
 | python3 -c "import sys,json,base64; d=json.loads(sys.stdin.read()); open('out.mp4','wb').write(base64.b64decode(d['data'][0]['b64_mp4']))"
```
Responses: images `{"created", "data": [{"b64_json", "seed"}]}`; videos `{"created", "data": [{"b64_mp4", "seed"}], "fps", "frames"}`;
errors `{"error": {"message", "type"}}`. Chat clients (opencode, Claude Code, `claude-cllm`) are unchanged and never
pick an image/video model. `cllm models` marks image and video models with their kind.

**How it works.** The kernel pip-installs what the Kaggle image lacks (diffusers, transformers, accelerate,
imageio-ffmpeg for video; never torch), loads the pipeline in fp16, and chooses placement from the loaded size:
the whole pipeline on one T4 (<= ~11.5 GB), model CPU offload (largest component <= ~13.5 GB), or sequential
offload; the VAE is tiled for video and offloaded models. It serves a small API on the port llama-server would
use, with the same API-key check. Generation takes minutes, so the kernel's keep-alive proxy commits a slow image/video
request to `200 application/json` after 60 s and sends a space every 10 s (valid JSON whitespace), then the
JSON body, or a JSON `error` object if it fails late (the HTTP status is then already 200: check for `error`).
The relay waits for a free backend slot without bytes, so a client behind the public tunnel should give image
requests a start-up allowance (~10 min cold) or pre-start the model with `cllm up`.

**What does not fit.** On Colab, a bigger GPU (up to 96 GB on a G4) moves these limits. On Kaggle, 2xT4 is 30 GB of VRAM and 31 GB of RAM: a ~230B model such as **MiniMax-M2** does not fit
(even at 2-bit it is far above 30 GB), and MiniMax's **Hailuo** video model is not open-weights, so neither can be
added. Large video models (Wan 14B, HunyuanVideo 13B, CogVideoX-5B, FLUX) exceed a T4 and fall back to very slow
sequential offload or are refused by `cllm add`. The shipped `sdxl-turbo`, `wan2.1-t2v-1.3b` and `ltx-video` entries are
marked `unverified`: repos and sizes were checked, they were never launched on a real GPU, and fp16 (instead of the
published bf16) can degrade or break some video models.
