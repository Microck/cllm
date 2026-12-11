"""Expected generation speed (decode tok/s) of a llama.cpp model on each GPU cllm can launch: `cllm speed`.

Nothing is launched. Three sources, best first:
  measured   median gen_tps of real requests on that GPU (logs/requests.jsonl)
  scaled     the same weights measured on another GPU, moved by the two GPUs' bandwidth and efficiency
  estimate   bandwidth roofline. Decode reads every active weight once per token, so
             tok/s ~= bandwidth / (active params * bits per weight / 8) * GPU_EFFICIENCY[gpu] * k[class]

GPU_EFFICIENCY is the share of that bound llama.cpp reached per GPU in the llama.cpp CUDA scoreboard
(github.com/ggml-org/llama.cpp/discussions/15013, Llama 2 7B Q4_0 tg128) and, for the L4, in LocalScore. `k` corrects for the model class: MoE
models lose more to expert routing than dense ones. It starts at 1.0 (dense) and 0.6 (MoE, a guess) and is refitted
from this install's measurements, so estimates sharpen as you use cllm.

Active parameters come from the model name (35B-A3B -> 3B active, 27B -> 27B) or `active_b:` on the models.yaml
entry for names that do not say (gpt-oss-20b is 3.6B active). Estimates ignore prompt length and KV-cache reads:
they rank GPUs and models, they do not promise a number. Measured numbers include speculative decoding
(ngram, MTP) where a model enables it; estimates do not.
"""
import json, re, statistics
from . import common
from .inspect_model import norm_quant

MIN_OUT = 64                 # shorter replies are dominated by per-request overhead and understate decode speed

# measured decode tok/s / bandwidth bound, per GPU. T4, A100, H100 and G4 (RTX PRO 6000) come from the scoreboard.
# L4 has no row there; its figure comes from LocalScore (localscore.ai, blob.localscore.ai/db/localscore-latest.sqlite.gz,
# 2026-12-07): 42.9 tok/s on Llama 3.1 8B Q4_K_M and 23.6 on Qwen2.5 14B Q4_K_M, 0.70 and 0.71 of the 300 GB/s bound.
# 2xT4 by default splits by layer: the two halves run one after the other, so it reads at one T4's speed and pays a
# little for the hand-off between the cards.
GPU_EFFICIENCY = {"T4": 0.55, "L4": 0.70, "A100": 0.38, "H100": 0.32, "G4": 0.67, "2xT4": 0.5}
CLASS_K = {"dense": 1.0, "moe": 0.6}
TENSOR_SPLIT_GAIN = 1.3      # `-sm tensor` on 2xT4: both cards read at once; measured +13-54% (models.yaml header)

# Approximate bits per weight of llama.cpp quant types (weights only, averaged over the tensor mix).
BPW = {"IQ2_XXS": 2.06, "IQ2_XS": 2.31, "IQ2_S": 2.5, "IQ2_M": 2.7, "Q2_K": 2.96, "Q2_K_L": 3.2,
       "IQ3_XXS": 3.06, "IQ3_XS": 3.3, "IQ3_S": 3.44, "IQ3_M": 3.66, "Q3_K_S": 3.5, "Q3_K_M": 3.91, "Q3_K_L": 4.27,
       "IQ4_XS": 4.25, "IQ4_NL": 4.5, "Q4_0": 4.55, "Q4_1": 5.0, "Q4_K_S": 4.58, "Q4_K_M": 4.89, "Q4_K_L": 5.1,
       "Q4_K_XL": 5.0, "MXFP4": 4.25, "MXFP4_MOE": 4.25, "Q5_K_S": 5.54, "Q5_K_M": 5.69, "Q6_K": 6.56,
       "Q8_0": 8.5, "F16": 16.0, "BF16": 16.0}

_MOE = re.compile(r"(\d+(?:\.\d+)?)B-A(\d+(?:\.\d+)?)B", re.I)
_DENSE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)B(?![\w])", re.I)


def gpus():
    """{label: (usable VRAM GB, bandwidth GB/s)} for every GPU cllm can launch on."""
    out = {g: (v, common.GPU_BANDWIDTH_GBS[g]) for g, v in common.COLAB_GPUS.items()}
    out[common.KAGGLE_HW[0]] = (common.KAGGLE_HW[1], common.GPU_BANDWIDTH_GBS[common.KAGGLE_HW[0]])
    return out


def _name(m):
    return (m.get("file") or m.get("hf") or "").replace("_", "-")


def model_class(m):
    return "moe" if m.get("active_b") or _MOE.search(_name(m)) else "dense"


def active_params_b(m):
    """Billions of parameters read per token, or None when neither the entry nor its name says."""
    if m.get("active_b"):
        return float(m["active_b"])
    if hit := _MOE.search(_name(m)):
        return float(hit.group(2))
    sizes = [float(x) for x in _DENSE.findall(_name(m))]
    return max(sizes) if sizes else None


def bits_per_weight(m):
    q = norm_quant(m.get("quant") or "").upper().removeprefix("I1-").removeprefix("UD-")
    return BPW.get(q.split("-")[0])          # IQ3_S-mtp -> IQ3_S


def gpu_factor(m, gpu):
    """Effective GB/s this model gets on this GPU: bandwidth * efficiency, * the tensor-split gain on 2xT4."""
    args = [str(a) for a in m.get("args") or []]
    split = any(f in ("-sm", "--split-mode") and v == "tensor" for f, v in zip(args, args[1:]))
    gain = TENSOR_SPLIT_GAIN if gpu == "2xT4" and split else 1.0
    return gpus()[gpu][1] * GPU_EFFICIENCY[gpu] * gain


def roofline(m, gpu):
    """Bandwidth-bound decode tok/s (efficiency 1), or None when the model's size is unknown."""
    act, bpw = active_params_b(m), bits_per_weight(m)
    return gpus()[gpu][1] / (act * bpw / 8) if act and bpw else None


def weights_id(m):
    """Entries that load the same file (one model pinned to Colab and to Kaggle) share measurements."""
    return (m.get("hf"), m.get("file") or m.get("quant"))


def measured(log_path=None, cfg=None):
    """{(model key, gpu): {"tps": median gen_tps, "prefill": median prompt_tps or None, "n": samples}}.
    Rows written before requests carried `gpu` are attributed through their account's configured GPU."""
    rows = {}
    try:
        f = open(log_path or common.LOG_DIR / "requests.jsonl", encoding="utf-8")
    except OSError:
        return {}
    with f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("status") != 200 or not r.get("gen_tps") or (r.get("out") or 0) < MIN_OUT:
                continue
            backend = r.get("backend") or ""
            gpu = r.get("gpu") or (common.account_gpu(backend.split(":", 1)[1], cfg)
                                   if backend.startswith("kaggle:") else None)
            if not gpu or not r.get("model"):
                continue
            rec = rows.setdefault((r["model"], gpu), {"tps": [], "prefill": []})
            rec["tps"].append(r["gen_tps"])
            if (r.get("prompt_n") or 0) >= 1024 and r.get("prompt_tps"):   # short prompts hide prefill speed
                rec["prefill"].append(r["prompt_tps"])
    return {k: {"tps": round(statistics.median(v["tps"]), 1),
                "prefill": round(statistics.median(v["prefill"])) if v["prefill"] else None,
                "n": len(v["tps"])} for k, v in rows.items()}


def class_k(models, meas):
    """CLASS_K refitted: per class, the median of measured / (roofline * efficiency) over measured pairs. Needs two
    different weights in the class: one odd model (a mixed-precision quant the name does not reveal) would drag every
    estimate with it. The prior already matches the speeds recorded in models.yaml (MoE on 2xT4: 67 vs 70 t/s)."""
    seen = {}
    for (k, g), v in meas.items():
        if k in models and g in gpus() and (r := roofline(models[k], g)):
            seen.setdefault(model_class(models[k]), {})[weights_id(models[k])] = v["tps"] / (r * gpu_factor(models[k], g) / gpus()[g][1])
    return {c: statistics.median(seen[c].values()) if len(seen.get(c, {})) >= 2 else k0 for c, k0 in CLASS_K.items()}


def table(key, models, meas):
    """Rows for one model, fits first then fastest: {gpu, vram, fits, tps, source, prefill}."""
    m = models[key]
    k = class_k(models, meas)[model_class(m)]
    own = {}                                   # gpu -> best-sampled measurement of these weights
    for (mk, g), v in meas.items():
        if mk in models and g in gpus() and weights_id(models[mk]) == weights_id(m) and v["n"] > own.get(g, {}).get("n", 0):
            own[g] = v
    ref = max(own, key=lambda g: own[g]["n"]) if own else None
    rows = []
    for gpu, (vram, _bw) in gpus().items():
        if gpu in own:
            tps, src = own[gpu]["tps"], f"measured, {own[gpu]['n']} requests"
        elif ref:
            tps, src = own[ref]["tps"] * gpu_factor(m, gpu) / gpu_factor(m, ref), f"scaled from {ref}"
        elif r := roofline(m, gpu):
            tps, src = r * gpu_factor(m, gpu) / gpus()[gpu][1] * k, "estimate"
        else:
            tps, src = None, "size unknown"
        need = m.get("vram_gb")
        rows.append({"gpu": gpu, "vram": vram, "fits": need is None or float(need) <= vram - 1,
                     "tps": round(tps, 1) if tps else None, "source": src,
                     "prefill": own.get(gpu, {}).get("prefill")})
    return sorted(rows, key=lambda r: (not r["fits"], -(r["tps"] or 0)))


# ---- cllm bench: one fixed request on a real GPU ---------------------------------------------------------------
# The prompt is ~2K tokens of seeded word salad (prefill speed) and asks for a long essay, capped at BENCH_OUT tokens
# (decode speed). No ignore_eos: Tintero refuses it, and at temperature 0 a model writes the same length every run. Word salad, not repeated text: Qwen4 Cyber's n-gram drafting would speed up a decode
# that copies its prompt. The request goes through the relay like any other (so it is logged in requests.jsonl
# with its GPU and `cllm speed` counts it as measured); the user agent marks it as client "cllm bench".
BENCH_OUT = 256
BENCH_UA = "cllm-bench"


def bench_payload(key):
    import random
    rng = random.Random(7)
    vocab = ("harbor lantern granite orbit velvet signal copper meadow thunder ledger saffron canyon pixel "
             "quarry ember willow cobalt anchor tundra glacier falcon prism bramble walnut").split()
    notes = " ".join(rng.choice(vocab) for _ in range(1600))
    return {"model": key, "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": BENCH_OUT, "temperature": 0,
            "cache_prompt": False,          # llama.cpp: prefill the whole prompt even if a slot has it cached
            "messages": [{"role": "user", "content": "Notes: " + notes + "\n\nWrite a long, original essay about "
                          "the history of lighthouses. Do not quote the notes."}]}


def run_bench(key, relay=None, timeout=3600):
    """Send the bench request through the relay and wait for it (the relay starts a GPU if none serves `key`).
    -> {"tps", "prefill", "out"}. llama.cpp reports its own timings; other engines are timed from the first token."""
    import time, urllib.error, urllib.request
    req = urllib.request.Request((relay or common.relay_base()) + "/v1/chat/completions",
                                 data=json.dumps(bench_payload(key)).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": BENCH_UA})
    t_first, out, timings = None, 0, None
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:         # keep the engine's reason: "HTTP Error 400: Bad Request" says nothing
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:400].decode('utf-8', 'replace')}") from None
    with r:
        for line in r:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                d = json.loads(line[5:])
            except ValueError:
                continue
            if "error" in d:
                raise RuntimeError(str(d["error"])[:300])
            if t_first is None and any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content")
                                       for c in d.get("choices") or []):
                t_first = time.time()
            out = (d.get("usage") or {}).get("completion_tokens") or out
            timings = d.get("timings") or timings
    if timings:
        return {"tps": round(timings.get("predicted_per_second", 0), 1),
                "prefill": round(timings.get("prompt_per_second", 0)), "out": timings.get("predicted_n")}
    took = time.time() - t_first if t_first else 0
    return {"tps": round((out - 1) / took, 1) if out > 1 and took > 0 else None, "prefill": None, "out": out}


def bench_result(key, since, log_path=None):
    """The newest `cllm bench` row for `key` logged at or after `since` (unix time), or None."""
    path = log_path or (common.LOG_DIR / "requests.jsonl")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ts", 0) < since:
            return None
        if r.get("client") == "cllm bench" and r.get("model") == key:
            return r
    return None
