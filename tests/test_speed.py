"""cllm speed: expected decode tok/s per GPU from measurements and the bandwidth roofline, without a launch."""
import json
from gateway import common, speed

CFG = {"accounts": [{"name": "colab", "provider": "colab", "gpu": "L4"}, {"name": "kg1", "user": "u"}]}

MOE = {"hf": "x/Qwen3.6-35B-A3B-GGUF", "file": "Qwen3.6-35B-A3B.i1-Q4_K_M.gguf", "quant": "i1-Q4_K_M", "vram_gb": 26}
DENSE = {"hf": "x/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-Q4_K_M.gguf", "quant": "Q4_K_M", "vram_gb": 27,
         "args": ["-sm", "tensor"]}


def _log(tmp_path, rows):
    p = tmp_path / "requests.jsonl"
    p.write_text("".join(json.dumps(dict({"status": 200, "out": 500}, **r)) + "\n" for r in rows))
    return p


def test_model_size_from_name_and_override():
    assert speed.active_params_b(MOE) == 3 and speed.model_class(MOE) == "moe"
    assert speed.active_params_b(DENSE) == 27 and speed.model_class(DENSE) == "dense"
    assert speed.active_params_b({"file": "gpt-oss-20b-MXFP4.gguf", "active_b": 3.6}) == 3.6
    assert speed.bits_per_weight(MOE) == speed.BPW["Q4_K_M"]
    assert speed.bits_per_weight({"quant": "IQ3_S-mtp"}) == speed.BPW["IQ3_S"]


def test_account_gpu():
    assert common.account_gpu("colab", CFG) == "L4"
    assert common.account_gpu("kg1", CFG) == "2xT4"


def test_hardware_follows_the_models_provider_pin():
    assert common.hardware(CFG)[0] == "L4"                              # unpinned: the selected runtime
    assert common.hardware(CFG, {"provider": "kaggle"}) == common.KAGGLE_HW
    assert common.hardware({**CFG, "runtime": "kaggle"}, {"provider": "colab"})[0] == "L4"


def test_measured_groups_by_gpu_and_skips_short_replies(tmp_path):
    log = _log(tmp_path, [
        {"model": "m", "backend": "kaggle:colab", "gen_tps": 40, "prompt_n": 5000, "prompt_tps": 2000},  # gpu via account
        {"model": "m", "backend": "kaggle:x", "gpu": "L4", "gen_tps": 38},
        {"model": "m", "backend": "kaggle:kg1", "gen_tps": 99, "out": 10},                                # too short
        {"model": "m", "backend": "kaggle:kg1", "gen_tps": 26},
    ])
    got = speed.measured(log, CFG)
    assert got[("m", "L4")] == {"tps": 39.0, "prefill": 2000, "n": 2}
    assert got[("m", "2xT4")]["tps"] == 26


def test_table_prefers_measured_then_scaled():
    models = {"a": MOE, "b": dict(MOE, provider="kaggle")}            # same weights under two keys
    rows = {r["gpu"]: r for r in speed.table("b", models, {("a", "L4"): {"tps": 40, "prefill": None, "n": 9}})}
    assert rows["L4"]["tps"] == 40 and rows["L4"]["source"].startswith("measured")
    assert rows["A100"]["source"] == "scaled from L4"
    eff = speed.GPU_EFFICIENCY
    assert rows["A100"]["tps"] == round(40 * 1555 * eff["A100"] / (300 * eff["L4"]), 1)
    assert not rows["T4"]["fits"]


def test_estimate_without_measurements():
    rows = {r["gpu"]: r for r in speed.table("d", {"d": DENSE}, {})}
    bound = 320 / (27 * speed.BPW["Q4_K_M"] / 8)
    # -sm tensor reads both T4s at once; a single T4 would not fit the model anyway
    assert rows["2xT4"]["tps"] == round(bound * 0.5 * speed.TENSOR_SPLIT_GAIN, 1)
    assert rows["2xT4"]["source"] == "estimate"


def test_class_factor_needs_two_models():
    other = dict(MOE, hf="y/Other-30B-A3B-GGUF", file="Other-30B-A3B-Q4_K_M.gguf")
    one = {("a", "L4"): {"tps": 10, "n": 5}}
    assert speed.class_k({"a": MOE}, one)["moe"] == speed.CLASS_K["moe"]
    two = {**one, ("b", "L4"): {"tps": 10, "n": 5}}
    assert speed.class_k({"a": MOE, "b": other}, two)["moe"] != speed.CLASS_K["moe"]
