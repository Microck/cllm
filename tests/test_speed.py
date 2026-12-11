import pytest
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


def _sse_relay(chunks):
    """A local HTTP server that answers any POST with these SSE data chunks; -> (base url, received bodies)."""
    import http.server, threading
    got = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.headers.get("User-Agent"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for c in chunks:
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", got


def test_bench_reads_llama_cpp_timings():
    url, got = _sse_relay([{"choices": [{"delta": {"content": "Light"}}]},
                           {"choices": [{"delta": {}, "finish_reason": "length"}],
                            "timings": {"predicted_per_second": 37.94, "prompt_per_second": 1931.2, "predicted_n": 256}}])
    assert speed.run_bench("m", url) == {"tps": 37.9, "prefill": 1931, "out": 256}
    ua, body = got[0]
    assert ua == speed.BENCH_UA and body["model"] == "m" and body["max_tokens"] == speed.BENCH_OUT and "ignore_eos" not in body
    assert body == speed.bench_payload("m")                      # fixed prompt: runs are comparable


def test_bench_times_engines_without_timings():
    url, _ = _sse_relay([{"choices": [{"delta": {"content": "x"}}]}, {"choices": [], "usage": {"completion_tokens": 256}}])
    res = speed.run_bench("m", url)
    assert res["out"] == 256 and res["tps"] and res["prefill"] is None


def test_bench_failure_keeps_the_engines_reason():
    import http.server, threading
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"error": {"message": "ignore_eos: this engine does not apply token biases"}}'
            self.send_response(400); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with pytest.raises(RuntimeError, match="HTTP 400: .*ignore_eos: this engine"):
        speed.run_bench("m", f"http://127.0.0.1:{srv.server_address[1]}")
    srv.shutdown()


def test_bench_next_queues_once(capsys, tmp_path, monkeypatch):
    from gateway import cli
    import argparse
    monkeypatch.setattr(common, "MODELS_FILE", tmp_path / "models.yaml")   # the session root's models.yaml is shared
    common.MODELS_FILE.write_text("models:\n  m:\n    hf: x/m-GGUF\n    quant: Q4_K_M\n", encoding="utf-8")
    try:
        for _ in range(2):
            cli.cmd_bench(argparse.Namespace(key="m", next=True))
        assert common.read_state()["bench_queue"] == ["m"]
        cli.cmd_bench(argparse.Namespace(key=None, next=False))
        assert "queued benches: m" in capsys.readouterr().out
    finally:
        with common.mutate_state() as st:
            st.pop("bench_queue", None)


def test_bench_result_finds_the_newest_bench_row_since(tmp_path):
    log = _log(tmp_path, [
        {"ts": 100, "model": "m", "client": "cllm bench", "gen_tps": 30},
        {"ts": 200, "model": "m", "client": "API", "gen_tps": 99},
        {"ts": 210, "model": "m", "client": "cllm bench", "gen_tps": 38},
    ])
    assert speed.bench_result("m", 150, log)["gen_tps"] == 38
    assert speed.bench_result("m", 300, log) is None and speed.bench_result("other", 0, log) is None
