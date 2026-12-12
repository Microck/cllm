"""Native GPU bridge. The Node worker owns provisioning and the public endpoint."""
import os, sys, json, time, subprocess, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = json.load(sys.stdin) if __name__ == "__main__" else {}
WORK = os.getcwd()
LLAMA_PORT = 8001


def log(*args):
    print(*args, flush=True)


def ntfy(event, **details):
    log(event, details.get("stage", ""))


def sh(cmd, **kwargs):
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kwargs)


import asyncio, math, struct, uuid
class _SwarmHandle:
    def __init__(self, srv=None, proc=None, thread=None, ws_thread=None, worker=None):
        self.srv = srv
        self.proc = proc
        self.thread = thread
        self.ws_thread = ws_thread
        self.worker = worker

    def poll(self):
        if self.proc is not None:
            return self.proc.poll()
        if self.thread is not None and not self.thread.is_alive():
            return 1
        if self.worker is not None and (self.ws_thread is None or not self.ws_thread.is_alive()):
            try:
                log("Watchdog: ws_thread died, reviving WebSocket loop...")
                import asyncio
                new_loop = asyncio.new_event_loop()
                def run_bg():
                    asyncio.set_event_loop(new_loop)
                    new_loop.run_until_complete(self.worker.run_ws_loop())
                th = threading.Thread(target=run_bg, daemon=True)
                th.start()
                self.ws_thread = th
            except Exception as e:
                log(f"Watchdog failed to revive ws_thread: {e}")
        return None

    def terminate(self):
        if self.proc is not None:
            try: self.proc.terminate()
            except Exception: pass
        if self.srv is not None:
            try: self.srv.shutdown()
            except Exception: pass
    kill = terminate


SWARM_MAGIC = b"CLLM"
from collections import OrderedDict
SWARM_HEADER_STRUCT = struct.Struct("!4s16sIIHHHHII20s")
SWARM_HEADER_SIZE = SWARM_HEADER_STRUCT.size

FLAG_ACTIVATION = 0
FLAG_TOKEN = 1
FLAG_EOS = 2


def _sanitize_float(val):
    if math.isnan(val):
        return 0.0
    if math.isinf(val):
        return 65504.0 if val > 0 else -65504.0
    return val


try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False


def quantize_activations_q8_0(values, block_size=32):
    n = len(values)
    if n == 0:
        return b""
    if _NUMPY_AVAILABLE and block_size == 32:
        try:
            arr = np.asarray(values, dtype=np.float32)
            pad = (block_size - (n % block_size)) % block_size
            if pad > 0:
                arr = np.pad(arr, (0, pad), mode="constant")
            blocks = arr.reshape(-1, block_size)
            blocks = np.nan_to_num(blocks, nan=0.0, posinf=65504.0, neginf=-65504.0)
            max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
            scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(">f2")
            float_scales = scales.astype(np.float32)
            inv_scales = 1.0 / np.where(float_scales > 1e-8, float_scales, 1.0)
            qs = np.clip(np.round(blocks * inv_scales), -128, 127).astype(np.int8)
            dt = np.dtype([("scale", ">f2"), ("quants", "i1", (block_size,))])
            packed = np.empty(blocks.shape[0], dtype=dt)
            packed["scale"] = scales.squeeze(-1)
            packed["quants"] = qs
            return packed.tobytes()
        except Exception:
            pass

    buf = bytearray()
    for i in range(0, n, block_size):
        raw_chunk = values[i : i + block_size]
        chunk = [_sanitize_float(x) for x in raw_chunk]
        max_abs = max((abs(x) for x in chunk), default=0.0)
        scale = max_abs / 127.0 if max_abs > 1e-8 else 1.0
        buf.extend(struct.pack("!e", scale))
        inv_scale = 1.0 / scale
        for val in chunk:
            q = int(round(val * inv_scale))
            q = max(-128, min(127, q))
            buf.append(q & 0xFF)
        if len(chunk) < block_size:
            buf.extend(b"\x00" * (block_size - len(chunk)))
    return bytes(buf)


def dequantize_activations_q8_0(raw, num_elements, block_size=32):
    if num_elements <= 0:
        return []
    expected_bytes = math.ceil(num_elements / block_size) * (2 + block_size)
    if _NUMPY_AVAILABLE and block_size == 32 and len(raw) >= expected_bytes:
        try:
            dt = np.dtype([("scale", ">f2"), ("quants", "i1", (block_size,))])
            arr = np.frombuffer(raw[:expected_bytes], dtype=dt)
            scales = arr["scale"].astype(np.float32)[:, None]
            quants = arr["quants"].astype(np.float32)
            floats = (quants * scales).reshape(-1)[:num_elements]
            return floats.tolist()
        except Exception:
            pass

    floats = []
    idx = 0
    read_elems = 0
    while idx < len(raw) and read_elems < num_elements:
        scale = struct.unpack("!e", raw[idx : idx + 2])[0]
        idx += 2
        chunk_len = min(block_size, num_elements - read_elems)
        for j in range(chunk_len):
            val = struct.unpack("b", raw[idx + j : idx + j + 1])[0]
            floats.append(float(val) * scale)
        idx += block_size
        read_elems += chunk_len
    return floats


def pack_token_payload(tokens, step_id=0):
    count = len(tokens)
    header = struct.pack("!II", count, step_id)
    tok_bytes = struct.pack(f"!{count}I", *tokens) if count > 0 else b""
    return header + tok_bytes


def unpack_token_payload(payload):
    if len(payload) < 8:
        raise ValueError("Truncated token payload")
    count, step_id = struct.unpack("!II", payload[:8])
    tokens = list(struct.unpack(f"!{count}I", payload[8 : 8 + count * 4])) if count > 0 else []
    return tokens, step_id


class SwarmFrameHeader:
    def __init__(self, req_id, seq_id, step_id, stage_idx, total_stages, num_tokens, hidden_dim, pos_offset, flags=0, reserved=b"\x00" * 20):
        self.req_id = req_id if isinstance(req_id, uuid.UUID) else (uuid.UUID(bytes=req_id) if isinstance(req_id, bytes) else uuid.UUID(str(req_id)))
        self.seq_id = int(seq_id)
        self.step_id = int(step_id)
        self.stage_idx = int(stage_idx)
        self.total_stages = int(total_stages)
        self.num_tokens = int(num_tokens)
        self.hidden_dim = int(hidden_dim)
        self.pos_offset = int(pos_offset)
        self.flags = int(flags)
        self.reserved = reserved if isinstance(reserved, (bytes, bytearray)) else b"\x00" * 20

    def pack(self):
        pad = self.reserved[:20].ljust(20, b"\x00") if self.reserved else b"\x00" * 20
        return SWARM_HEADER_STRUCT.pack(
            SWARM_MAGIC,
            self.req_id.bytes,
            self.seq_id,
            self.step_id,
            self.stage_idx,
            self.total_stages,
            self.num_tokens,
            self.hidden_dim,
            self.pos_offset,
            self.flags,
            pad,
        )

    @classmethod
    def unpack(cls, data):
        if len(data) < SWARM_HEADER_SIZE:
            raise ValueError(f"Data length {len(data)} is less than header size {SWARM_HEADER_SIZE}")
        magic, raw_uuid, seq_id, step_id, stage_idx, total_stages, num_tokens, hidden_dim, pos_offset, flags, reserved = (
            SWARM_HEADER_STRUCT.unpack(data[:SWARM_HEADER_SIZE])
        )
        if magic != SWARM_MAGIC:
            raise ValueError(f"Invalid magic header: {magic!r}")
        return cls(
            req_id=uuid.UUID(bytes=raw_uuid),
            seq_id=seq_id,
            step_id=step_id,
            stage_idx=stage_idx,
            total_stages=total_stages,
            num_tokens=num_tokens,
            hidden_dim=hidden_dim,
            pos_offset=pos_offset,
            flags=flags,
            reserved=reserved,
        )


def pack_activation_frame(*args, **kwargs):
    if len(args) == 2 and hasattr(args[0], "pack"):
        return args[0].pack() + args[1]
    if "header" in kwargs and "payload" in kwargs:
        return kwargs["header"].pack() + kwargs["payload"]
    if len(args) >= 10:
        req_id, seq_id, step_id, stage_idx, total_stages, num_tokens, hidden_dim, pos_offset, flags, payload = args[:10]
        reserved = args[10] if len(args) > 10 else kwargs.get("reserved", b"\x00" * 20)
        hdr = SwarmFrameHeader(req_id, seq_id, step_id, stage_idx, total_stages, num_tokens, hidden_dim, pos_offset, flags, reserved)
        return hdr.pack() + payload
    raise ValueError(f"Invalid pack_activation_frame invocation: {args}, {kwargs}")


def unpack_activation_frame(data):
    if len(data) < SWARM_HEADER_SIZE:
        raise ValueError(f"Data length {len(data)} is less than header size {SWARM_HEADER_SIZE}")
    hdr = SwarmFrameHeader.unpack(data)
    hdr_dict = {
        "req_id": hdr.req_id,
        "seq_id": hdr.seq_id,
        "step_id": hdr.step_id,
        "stage_idx": hdr.stage_idx,
        "total_stages": hdr.total_stages,
        "num_tokens": hdr.num_tokens,
        "hidden_dim": hdr.hidden_dim,
        "pos_offset": hdr.pos_offset,
        "flags": hdr.flags,
        "reserved": hdr.reserved,
    }
    return hdr_dict, data[SWARM_HEADER_SIZE:]


NF4_TABLE = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
]


class SwarmTokenizer:
    """Robust tokenizer supporting local dataset tokenizer and Hugging Face fallback."""
    def __init__(self, model_hf=None):
        self.hf_tok = None
        # 1. Try local dataset first
        import glob
        local_toks = glob.glob("/kaggle/input/**/tokenizer.json", recursive=True) + glob.glob("/kaggle/input/**/tokenizer_config.json", recursive=True)
        if local_toks:
            try:
                import transformers
                tok_dir = os.path.dirname(local_toks[0])
                self.hf_tok = transformers.AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
                log(f"SwarmTokenizer: Loaded local dataset tokenizer from {tok_dir}")
                return
            except Exception as e:
                log(f"SwarmTokenizer: local dataset load error: {e}")

        # 2. Try online HF
        if model_hf:
            try:
                import transformers
                self.hf_tok = transformers.AutoTokenizer.from_pretrained(model_hf, trust_remote_code=True)
                log(f"SwarmTokenizer: Loaded Hugging Face tokenizer for {model_hf}")
            except Exception as e:
                log(f"SwarmTokenizer: Hugging Face tokenizer unavailable ({e}); using built-in byte tokenizer")

    def encode(self, text):
        if self.hf_tok is not None:
            try:
                return self.hf_tok.encode(text)
            except Exception:
                pass
        # Fallback byte encoding
        raw = text.encode("utf-8")
        return [b + 100 for b in raw]

    def decode(self, tokens):
        if self.hf_tok is not None:
            try:
                return self.hf_tok.decode(tokens)
            except Exception:
                pass
        b_list = []
        for t in tokens:
            if 100 <= t <= 355:
                b_list.append(t - 100)
            elif t < 100:
                pass
            else:
                b_list.extend(str(t).encode("utf-8"))
        try:
            return bytes(b_list).decode("utf-8", errors="replace")
        except Exception:
            return "".join(chr(b) for b in b_list)


class SwarmTransformerShard:
    """Executes a shard of Transformer layers on Kaggle's 2x Tesla T4 GPUs with Intra-Node TP=2,

    full KV caching, Rotary Position Embeddings (RoPE), and SwiGLU Top-K MoE routing.
    Loads 100% REAL pretrained weights directly from mounted Kaggle datasets.
    """
    def __init__(self, stage_idx, total_stages, total_layers=80, hidden_dim=8192, num_heads=64, num_kv_heads=8, num_experts=0, top_k=0, vocab_size=152064, layers_per_stage=None, head_dim=None):
        self.stage_idx = stage_idx
        self.total_stages = total_stages
        self.total_layers = total_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        cfg_obj = globals().get("CFG") or {}
        self.head_dim = head_dim if head_dim is not None else int(cfg_obj.get("head_dim") or (hidden_dim // num_heads))
        self.num_experts = num_experts
        self.top_k = top_k
        self.vocab_size = vocab_size

        # Layer partition: respect layer-balanced configuration when provided
        cfg_obj = globals().get("CFG") or {}
        l_per_stage = layers_per_stage or (cfg_obj.get("layers_per_stage") if isinstance(cfg_obj, dict) else None)
        if isinstance(l_per_stage, (list, tuple)) and len(l_per_stage) == total_stages:
            self.layer_start = sum(l_per_stage[:stage_idx])
            self.layer_end = self.layer_start + l_per_stage[stage_idx]
            self.num_layers = l_per_stage[stage_idx]
        else:
            base = total_layers // total_stages
            rem = total_layers % total_stages
            self.layer_start = stage_idx * base + min(stage_idx, rem)
            self.layer_end = self.layer_start + base + (1 if stage_idx < rem else 0)
            self.num_layers = self.layer_end - self.layer_start
        self.role = "head" if stage_idx == 0 else ("tail" if stage_idx == total_stages - 1 else "worker")

        # PyTorch & Device Setup
        self.layers = []
        self.w_emb = None
        self.w_head = None
        self.final_norm = None
        self.real_weights = False
        self.init_error = None
        self.torch_available = False
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.torch_available = True

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpus >= 2:
            self.dev0 = torch.device("cuda:0")
            self.dev1 = torch.device("cuda:1")
            self.use_tp = True
        elif n_gpus == 1:
            self.dev0 = torch.device("cuda:0")
            self.dev1 = self.dev0
            self.use_tp = False
        else:
            self.dev0 = torch.device("cpu")
            self.dev1 = self.dev0
            self.use_tp = False

        self.dtype = torch.float16 if self.dev0.type == "cuda" else torch.float32

        if not self._try_load_pretrained_dataset():
            raise RuntimeError("Swarm stage could not load model weights")
        self.real_weights = True

    def _try_load_pretrained_dataset(self):
        """Attempts to load real pretrained safetensors weights from /kaggle/input/ datasets."""
        import glob
        indices = glob.glob("/kaggle/input/**/model.safetensors.index.json", recursive=True)
        hf_repo = (globals().get("CFG") or {}).get("model_hf") or "BitPhinix/Qwen3-235B-A22B-Instruct-2507-bnb-nf4"
        base_dir = None

        if indices:
            idx_path = indices[0]
            base_dir = os.path.dirname(idx_path)
            log(f"Stage {self.stage_idx}: found local index {idx_path}")
        else:
            import tempfile
            candidates = [WORK + "/weights", os.path.expanduser("~/.cache/cllm/weights"), os.path.join(tempfile.gettempdir(), "cllm_weights")]
            base_dir = None
            for cand in candidates:
                try:
                    os.makedirs(cand, exist_ok=True)
                    base_dir = cand
                    break
                except Exception:
                    continue
            if base_dir is None:
                base_dir = tempfile.mkdtemp()
            idx_path = os.path.join(base_dir, "model.safetensors.index.json")
            if not os.path.exists(idx_path):
                log(f"Stage {self.stage_idx}: downloading index from HF {hf_repo}")
                try:
                    sh(["curl", "-fsSL", "--retry", "5", f"https://huggingface.co/{hf_repo}/resolve/main/model.safetensors.index.json", "-o", idx_path])
                except Exception as e:
                    log(f"Stage {self.stage_idx}: failed to fetch index via curl: {e}")
                    return False

        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
        except Exception as e:
            log(f"Failed to read index {idx_path}: {e}")
            return False

        try:
            from safetensors.torch import load_file
        except ImportError:
            sh("pip install -q safetensors")
            from safetensors.torch import load_file

        torch = self.torch
        dtype = self.dtype

        # 1. Identify which safetensors files this stage actually needs
        needed_files = set()
        for l_idx in range(self.layer_start, self.layer_end):
            prefix = f"model.layers.{l_idx}."
            for k, fname in weight_map.items():
                if k.startswith(prefix):
                    needed_files.add(fname)

        if self.role == "head":
            for k, fname in weight_map.items():
                if "embed_tokens" in k:
                    needed_files.add(fname)

        if self.role == "tail":
            for k, fname in weight_map.items():
                if k in ("model.norm.weight", "norm.weight") or "lm_head" in k:
                    needed_files.add(fname)

        log(f"Stage {self.stage_idx}: requires {len(needed_files)} real weight file(s): {sorted(needed_files)}")
        tensors = {}
        for fname in sorted(needed_files):
            fpath = os.path.join(base_dir, fname)
            if os.path.exists(fpath) and os.path.getsize(fpath) < 1000000:
                try:
                    os.remove(fpath)
                except Exception:
                    pass
            if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                log(f"  Stage {self.stage_idx}: downloading {fname} from {hf_repo}...")
                ntfy("downloading", note=f"stage {self.stage_idx} downloading {fname}")
                shard_url = f"https://huggingface.co/{hf_repo}/resolve/main/{fname}"
                try:
                    sh(["curl", "-fSL", "--retry", "8", "-C", "-", shard_url, "-o", fpath])
                except Exception as e:
                    log(f"  Stage {self.stage_idx}: failed to curl {fname}: {e}")
                    self.init_error = f"curl_failed: {fname}: {e}"
                    return False
            if os.path.exists(fpath):
                sz_mb = os.path.getsize(fpath) / (1024 * 1024)
                log(f"  Stage {self.stage_idx}: loading real weights from {fname} ({sz_mb:.1f} MB)...")
                ntfy("building", stage=f"stage_{self.stage_idx}_weights", note=f"loading {fname} ({sz_mb:.1f}MB)")
                t = load_file(fpath, device="cpu")
                for k, v in t.items():
                    keep = False
                    if self.role == "head" and ("embed_tokens" in k):
                        keep = True
                    elif self.role == "tail" and (k in ("model.norm.weight", "norm.weight") or "lm_head" in k):
                        keep = True
                    else:
                        for l_idx in range(self.layer_start, self.layer_end):
                            if k.startswith(f"model.layers.{l_idx}."):
                                keep = True
                                break
                    if keep:
                        tensors[k] = v.clone()
                del t
                import gc; gc.collect()
                try:
                    os.remove(fpath)
                    log(f"  Stage {self.stage_idx}: unlinked {fname} (disk reclaimed)")
                except Exception:
                    pass

        def _get_dequant(prefix, name):
            full = f"{prefix}.{name}.weight" if prefix else f"{name}.weight"
            if full not in tensors:
                return None
            w = tensors[full]
            absmax_key = f"{full}.absmax"
            if absmax_key in tensors:
                raw_b, absmax = _get_packed_nf4(prefix, name)
                b = raw_b.to(self.dev0).flatten()
                high = ((b >> 4) & 0x0F).long()
                low = (b & 0x0F).long()
                idx = torch.stack([high, low], dim=-1).flatten()
                del raw_b, b, high, low
                qmap_key = f"{full}.quant_map"
                if qmap_key in tensors:
                    nf4_t = tensors[qmap_key].to(self.dev0, dtype=dtype)
                else:
                    nf4_t = torch.tensor(NF4_TABLE, device=self.dev0, dtype=dtype)
                vals = nf4_t[idx].view(-1, 64)
                del idx
                scale = absmax.to(self.dev0, dtype=dtype).view(-1, 1)
                res = (vals * scale).flatten()
                del vals, scale
                return res
            return w.to(self.dev0, dtype=dtype)

        def _get_packed_nf4(prefix, name):
            full = f"{prefix}.{name}.weight" if prefix else f"{name}.weight"
            if full not in tensors:
                return None, None
            w = tensors[full]
            absmax_key = f"{full}.absmax"
            absmax = tensors.get(absmax_key)
            if absmax is not None:
                n_abs_key = f"{full}.nested_absmax"
                if n_abs_key in tensors and f"{full}.nested_quant_map" in tensors:
                    qmap = tensors[f"{full}.nested_quant_map"].float().to(self.dev0)
                    n_abs = tensors[n_abs_key].float().to(self.dev0)
                    abs_idx = absmax.long().to(self.dev0)
                    n_blocks = n_abs.shape[0]
                    b_sz = abs_idx.numel() // n_blocks
                    absmax = (qmap[abs_idx].view(n_blocks, b_sz) * n_abs.view(n_blocks, 1)).flatten()
            raw_b = w.contiguous().view(torch.uint8) if w.dtype != torch.uint8 else w
            return raw_b, absmax

        # 2. Embeddings (Head stage)
        if self.role == "head":
            raw_emb = _get_dequant("model", "embed_tokens")
            if raw_emb is not None:
                actual_vocab = raw_emb.numel() // self.hidden_dim
                self.w_emb = raw_emb.view(actual_vocab, self.hidden_dim).to(self.dev0, dtype=dtype)
                self.vocab_size = actual_vocab
                log(f"Stage {self.stage_idx}: Loaded REAL pretrained embeddings {self.w_emb.shape}")
            else:
                raise RuntimeError("Missing token embeddings")

        # 3. Final norm & LM head (Tail stage)
        if self.role == "tail":
            if "model.norm.weight" in tensors:
                self.final_norm = tensors["model.norm.weight"].to(self.dev0, dtype=dtype)
                log(f"Stage {self.stage_idx}: Loaded REAL final norm {self.final_norm.shape}")
            else:
                raise RuntimeError("Missing final layer norm")

            raw_h = _get_dequant("", "lm_head")
            if raw_h is not None:
                actual_vocab = raw_h.numel() // self.hidden_dim
                self.w_head = raw_h.view(actual_vocab, self.hidden_dim).to(self.dev0, dtype=dtype)
                self.vocab_size = actual_vocab
                log(f"Stage {self.stage_idx}: Loaded REAL LM Head {self.w_head.shape}")
            else:
                raise RuntimeError("Missing language model head")

        # 4. Layers
        self.layers = []
        tot_h = self.hidden_dim
        q_heads = self.num_heads
        kv_heads = self.num_kv_heads
        h_dim = self.head_dim

        for l_idx in range(self.layer_start, self.layer_end):
            pref = f"model.layers.{l_idx}"
            norm1 = tensors.get(f"{pref}.input_layernorm.weight")
            norm2 = tensors.get(f"{pref}.post_attention_layernorm.weight")

            wq = _get_dequant(pref, "self_attn.q_proj")
            wk = _get_dequant(pref, "self_attn.k_proj")
            wv = _get_dequant(pref, "self_attn.v_proj")
            wo = _get_dequant(pref, "self_attn.o_proj")

            is_moe = False
            router_w = _get_dequant(pref, "mlp.gate")
            if router_w is None:
                router_w = _get_dequant(pref, "block_sparse_moe.gate")

            exp_count = self.num_experts if self.num_experts > 0 else 0
            if router_w is not None:
                is_moe = True
                exp_count = router_w.numel() // tot_h
                router = router_w.view(exp_count, tot_h).T.contiguous().to(self.dev0, dtype=dtype)
            else:
                router = torch.zeros(tot_h, max(1, self.num_experts), device=self.dev0, dtype=dtype)

            dense_gate = _get_dequant(pref, "mlp.gate_proj")
            dense_up = _get_dequant(pref, "mlp.up_proj")
            dense_down = _get_dequant(pref, "mlp.down_proj")

            inter_dim = dense_gate.numel() // tot_h if dense_gate is not None else 1536

            experts_0 = []
            experts_1 = []
            half_exp = exp_count // 2 if self.use_tp else exp_count

            if is_moe:
                for e in range(exp_count):
                    g_b, g_s = _get_packed_nf4(f"{pref}.mlp.experts.{e}", "gate_proj")
                    if g_b is None: g_b, g_s = _get_packed_nf4(f"{pref}.block_sparse_moe.experts.{e}", "w1")
                    u_b, u_s = _get_packed_nf4(f"{pref}.mlp.experts.{e}", "up_proj")
                    if u_b is None: u_b, u_s = _get_packed_nf4(f"{pref}.block_sparse_moe.experts.{e}", "w3")
                    d_b, d_s = _get_packed_nf4(f"{pref}.mlp.experts.{e}", "down_proj")
                    if d_b is None: d_b, d_s = _get_packed_nf4(f"{pref}.block_sparse_moe.experts.{e}", "w2")

                    use_dev1 = self.use_tp and e >= half_exp
                    t_dev = self.dev1 if use_dev1 else self.dev0

                    if g_b is not None and d_b is not None and u_b is not None:
                        e_dict = {
                            "packed": True,
                            "gate_b": g_b.to(t_dev),
                            "gate_s": g_s.to(t_dev, dtype=dtype) if g_s is not None else torch.ones(g_b.numel() // 32, device=t_dev, dtype=dtype),
                            "up_b": u_b.to(t_dev),
                            "up_s": u_s.to(t_dev, dtype=dtype) if u_s is not None else torch.ones(u_b.numel() // 32, device=t_dev, dtype=dtype),
                            "down_b": d_b.to(t_dev),
                            "down_s": d_s.to(t_dev, dtype=dtype) if d_s is not None else torch.ones(d_b.numel() // 32, device=t_dev, dtype=dtype),
                        }
                    else:
                        raise RuntimeError(f"Missing expert {e} in layer {l_idx}")
                    if use_dev1:
                        experts_1.append(e_dict)
                    else:
                        experts_0.append(e_dict)
                gate, up, down = None, None, None
            else:
                if dense_down is not None and dense_gate is not None and dense_up is not None:
                    gate = dense_gate.view(inter_dim, tot_h).T
                    up = dense_up.view(inter_dim, tot_h).T
                    down = dense_down.view(tot_h, inter_dim).T
                else:
                    raise RuntimeError(f"Missing MLP weights in layer {l_idx}")

            if wq is None:
                log(f"Layer {l_idx}: weights missing from dataset")
                return False

            # Linear weights in safetensors are [out_dim, in_dim] -> transpose to [in_dim, out_dim]
            q_out = wq.numel() // tot_h
            k_out = wk.numel() // tot_h
            v_out = wv.numel() // tot_h
            o_out = wo.numel() // q_out

            wq = wq.view(q_out, tot_h).T
            wk = wk.view(k_out, tot_h).T
            wv = wv.view(v_out, tot_h).T
            wo = wo.view(tot_h, q_out).T

            bq = tensors.get(f"{pref}.self_attn.q_proj.bias")
            bk = tensors.get(f"{pref}.self_attn.k_proj.bias")
            bv = tensors.get(f"{pref}.self_attn.v_proj.bias")
            q_norm = tensors.get(f"{pref}.self_attn.q_norm.weight")
            k_norm = tensors.get(f"{pref}.self_attn.k_norm.weight")

            layer = {
                "norm1": norm1.to(self.dev0, dtype=dtype) if norm1 is not None else torch.ones(tot_h, device=self.dev0, dtype=dtype),
                "norm2": norm2.to(self.dev0, dtype=dtype) if norm2 is not None else torch.ones(tot_h, device=self.dev0, dtype=dtype),
                "q_norm": q_norm.to(self.dev0, dtype=dtype) if q_norm is not None else None,
                "k_norm": k_norm.to(self.dev0, dtype=dtype) if k_norm is not None else None,
                "router": router,
                "k_cache": None,
                "v_cache": None,
                "is_moe": is_moe,
                "exp_count": exp_count,
                "inter_dim": inter_dim,
                "experts_0": experts_0,
                "experts_1": experts_1,
                "expert_cache_0": OrderedDict(),
                "expert_cache_1": OrderedDict(),
            }

            if self.use_tp:
                q_half = q_out // 2
                kv_half = max(1, k_out // 2)

                layer["wq_0"] = wq[:, :q_half].contiguous().to(self.dev0)
                layer["wq_1"] = wq[:, q_half:].contiguous().to(self.dev1)

                layer["wk_0"] = wk[:, :kv_half].contiguous().to(self.dev0)
                layer["wk_1"] = wk[:, kv_half:].contiguous().to(self.dev1)

                layer["wv_0"] = wv[:, :kv_half].contiguous().to(self.dev0)
                layer["wv_1"] = wv[:, kv_half:].contiguous().to(self.dev1)

                if bq is not None:
                    layer["bq_0"] = bq[:q_half].contiguous().to(self.dev0, dtype=dtype)
                    layer["bq_1"] = bq[q_half:].contiguous().to(self.dev1, dtype=dtype)
                if bk is not None:
                    layer["bk_0"] = bk[:kv_half].contiguous().to(self.dev0, dtype=dtype)
                    layer["bk_1"] = bk[kv_half:].contiguous().to(self.dev1, dtype=dtype)
                if bv is not None:
                    layer["bv_0"] = bv[:kv_half].contiguous().to(self.dev0, dtype=dtype)
                    layer["bv_1"] = bv[kv_half:].contiguous().to(self.dev1, dtype=dtype)

                layer["wo_0"] = wo[:q_half, :].contiguous().to(self.dev0)
                layer["wo_1"] = wo[q_half:, :].contiguous().to(self.dev1)

                if not is_moe:
                    inter_half = inter_dim // 2
                    layer["exp_gate_0"] = gate[:, :inter_half].contiguous().to(self.dev0)
                    layer["exp_gate_1"] = gate[:, inter_half:].contiguous().to(self.dev1)
                    layer["exp_up_0"] = up[:, :inter_half].contiguous().to(self.dev0)
                    layer["exp_up_1"] = up[:, inter_half:].contiguous().to(self.dev1)
                    layer["exp_down_0"] = down[:inter_half, :].contiguous().to(self.dev0)
                    layer["exp_down_1"] = down[inter_half:, :].contiguous().to(self.dev1)
            else:
                layer["wq"] = wq.contiguous().to(self.dev0)
                layer["wk"] = wk.contiguous().to(self.dev0)
                layer["wv"] = wv.contiguous().to(self.dev0)
                layer["wo"] = wo.contiguous().to(self.dev0)
                if bq is not None: layer["bq"] = bq.contiguous().to(self.dev0, dtype=dtype)
                if bk is not None: layer["bk"] = bk.contiguous().to(self.dev0, dtype=dtype)
                if bv is not None: layer["bv"] = bv.contiguous().to(self.dev0, dtype=dtype)
                if not is_moe:
                    layer["exp_gate"] = gate.contiguous().to(self.dev0)
                    layer["exp_up"] = up.contiguous().to(self.dev0)
                    layer["exp_down"] = down.contiguous().to(self.dev0)

            self.layers.append(layer)
            del wq, wk, wv, wo
            import gc; gc.collect()
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

        tensors.clear()
        import gc; gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

        log(f"Stage {self.stage_idx}: successfully initialized {len(self.layers)} REAL pretrained layers (TP={self.use_tp})")
        return True

    def reset_kv_cache(self):
        """Reset KV cache for all layers before starting a new conversation or inference request."""
        if not getattr(self, "torch_available", False):
            return
        for layer in getattr(self, "layers", []):
            layer["k_cache"] = None
            layer["v_cache"] = None

    def _apply_rope(self, x, pos_offset):
        # x: (bsz, seq_len, heads, head_dim)
        torch = self.torch
        seq_len = x.shape[1]
        positions = torch.arange(pos_offset, pos_offset + seq_len, device=x.device, dtype=torch.float32)
        dim_indices = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (dim_indices / self.head_dim))
        angles = torch.outer(positions, freqs)
        cos = torch.cos(angles).unsqueeze(0).unsqueeze(2).to(dtype=x.dtype)
        sin = torch.sin(angles).unsqueeze(0).unsqueeze(2).to(dtype=x.dtype)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        rx1 = x1 * cos - x2 * sin
        rx2 = x1 * sin + x2 * cos
        rx = torch.empty_like(x)
        rx[..., 0::2] = rx1
        rx[..., 1::2] = rx2
        return rx

    def _dequant_nf4_tensor(self, raw_b, absmax, in_dim, out_dim, device, dtype):
        torch = self.torch
        if not hasattr(self, "_nf4_table_t") or self._nf4_table_t.device != device:
            self._nf4_table_t = torch.tensor(NF4_TABLE, device=device, dtype=dtype)
        b = raw_b.to(device).flatten()
        high = ((b >> 4) & 0x0F).long()
        low = (b & 0x0F).long()
        idx = torch.stack([high, low], dim=-1).flatten()
        vals = self._nf4_table_t[idx].view(-1, 64)
        del idx, high, low, b
        scale = absmax.to(device, dtype=dtype).view(-1, 1)
        res = (vals * scale).view(out_dim, in_dim).T.contiguous()
        del vals, scale
        return res

    def _get_expert_weights(self, layer, e, dev):
        half_exp = layer["exp_count"] // 2 if self.use_tp else layer["exp_count"]
        if self.use_tp and e >= half_exp:
            e_idx = e - half_exp
            e_dict = layer["experts_1"][e_idx]
            cache = layer["expert_cache_1"]
        else:
            e_idx = e
            e_dict = layer["experts_0"][e_idx]
            cache = layer["expert_cache_0"]

        if not e_dict.get("packed", False):
            return e_dict["gate"], e_dict["up"], e_dict["down"]

        if e in cache:
            cache.move_to_end(e)
            return cache[e]

        inter_dim = layer["inter_dim"]
        g = self._dequant_nf4_tensor(e_dict["gate_b"], e_dict["gate_s"], self.hidden_dim, inter_dim, dev, self.dtype)
        u = self._dequant_nf4_tensor(e_dict["up_b"], e_dict["up_s"], self.hidden_dim, inter_dim, dev, self.dtype)
        d = self._dequant_nf4_tensor(e_dict["down_b"], e_dict["down_s"], inter_dim, self.hidden_dim, dev, self.dtype)

        if len(cache) >= 32:
            cache.popitem(last=False)
        cache[e] = (g, u, d)
        return g, u, d

    def forward_layers(self, hidden_states, pos_offset=0):
        if not self.torch_available:
            return [x * 1.0001 for x in hidden_states]

        torch = self.torch
        F = self.F
        dtype = torch.float16 if self.dev0.type == "cuda" else torch.float32

        if not isinstance(hidden_states, torch.Tensor):
            x = torch.tensor(hidden_states, device=self.dev0, dtype=dtype)
        else:
            x = hidden_states.to(device=self.dev0, dtype=dtype)

        orig_shape = x.shape
        if x.dim() == 1:
            if x.numel() >= self.hidden_dim and x.numel() % self.hidden_dim == 0:
                x = x.view(1, x.numel() // self.hidden_dim, self.hidden_dim)
            else:
                x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 2:
            if x.shape[-1] != self.hidden_dim and x.numel() % self.hidden_dim == 0:
                x = x.view(1, x.numel() // self.hidden_dim, self.hidden_dim)
            else:
                x = x.unsqueeze(0)
        bsz, seq_len, _ = x.shape

        for layer in self.layers:
            # RMSNorm 1
            v1 = x.pow(2).mean(-1, keepdim=True)
            x_norm1 = x * torch.rsqrt(v1 + 1e-6) * layer["norm1"]

            # Attention with RoPE and KV Cache
            if self.use_tp:
                x_norm1_g1 = x_norm1.to(self.dev1)
                h_half = self.num_heads // 2
                kv_half = max(1, self.num_kv_heads // 2)

                q0 = torch.matmul(x_norm1, layer["wq_0"])
                if "bq_0" in layer: q0 = q0 + layer["bq_0"]
                q0 = q0.view(bsz, seq_len, h_half, self.head_dim)

                k0 = torch.matmul(x_norm1, layer["wk_0"])
                if "bk_0" in layer: k0 = k0 + layer["bk_0"]
                k0 = k0.view(bsz, seq_len, kv_half, self.head_dim)

                v0 = torch.matmul(x_norm1, layer["wv_0"])
                if "bv_0" in layer: v0 = v0 + layer["bv_0"]
                v0 = v0.view(bsz, seq_len, kv_half, self.head_dim)

                q1 = torch.matmul(x_norm1_g1, layer["wq_1"])
                if "bq_1" in layer: q1 = q1 + layer["bq_1"]
                q1 = q1.view(bsz, seq_len, h_half, self.head_dim)

                k1 = torch.matmul(x_norm1_g1, layer["wk_1"])
                if "bk_1" in layer: k1 = k1 + layer["bk_1"]
                k1 = k1.view(bsz, seq_len, kv_half, self.head_dim)

                v1 = torch.matmul(x_norm1_g1, layer["wv_1"])
                if "bv_1" in layer: v1 = v1 + layer["bv_1"]
                v1 = v1.view(bsz, seq_len, kv_half, self.head_dim)

                if layer.get("q_norm") is not None:
                    q0 = q0 * torch.rsqrt(q0.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["q_norm"].to(self.dev0)
                    q1 = q1 * torch.rsqrt(q1.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["q_norm"].to(self.dev1)
                if layer.get("k_norm") is not None:
                    k0 = k0 * torch.rsqrt(k0.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["k_norm"].to(self.dev0)
                    k1 = k1 * torch.rsqrt(k1.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["k_norm"].to(self.dev1)

                q0 = self._apply_rope(q0, pos_offset)
                k0 = self._apply_rope(k0, pos_offset)
                q1 = self._apply_rope(q1, pos_offset)
                k1 = self._apply_rope(k1, pos_offset)

                # KV Cache management with rollback slicing
                if layer["k_cache"] is None or pos_offset == 0:
                    layer["k_cache"] = (k0, k1)
                    layer["v_cache"] = (v0, v1)
                    k0_full, k1_full = k0, k1
                    v0_full, v1_full = v0, v1
                else:
                    prev_k0, prev_k1 = layer["k_cache"]
                    prev_v0, prev_v1 = layer["v_cache"]
                    if prev_k0.shape[1] > pos_offset:
                        prev_k0 = prev_k0[:, :pos_offset, :, :]
                        prev_v0 = prev_v0[:, :pos_offset, :, :]
                        prev_k1 = prev_k1[:, :pos_offset, :, :]
                        prev_v1 = prev_v1[:, :pos_offset, :, :]
                    k0_full = torch.cat([prev_k0, k0], dim=1)
                    v0_full = torch.cat([prev_v0, v0], dim=1)
                    k1_full = torch.cat([prev_k1, k1], dim=1)
                    v1_full = torch.cat([prev_v1, v1], dim=1)
                    layer["k_cache"] = (k0_full, k1_full)
                    layer["v_cache"] = (v0_full, v1_full)

                # Expand GQA KV heads
                rep = h_half // kv_half
                if rep > 1:
                    k0_full = k0_full.repeat_interleave(rep, dim=2)
                    v0_full = v0_full.repeat_interleave(rep, dim=2)
                    k1_full = k1_full.repeat_interleave(rep, dim=2)
                    v1_full = v1_full.repeat_interleave(rep, dim=2)

                a0 = F.scaled_dot_product_attention(
                    q0.transpose(1, 2), k0_full.transpose(1, 2), v0_full.transpose(1, 2),
                    is_causal=(seq_len > 1)
                ).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
                attn_out_0 = torch.matmul(a0, layer["wo_0"])

                a1 = F.scaled_dot_product_attention(
                    q1.transpose(1, 2), k1_full.transpose(1, 2), v1_full.transpose(1, 2),
                    is_causal=(seq_len > 1)
                ).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
                attn_out_1 = torch.matmul(a1, layer["wo_1"])

                attn_out = attn_out_0 + attn_out_1.to(self.dev0)
            else:
                q = torch.matmul(x_norm1, layer["wq"])
                if "bq" in layer: q = q + layer["bq"]
                q = q.view(bsz, seq_len, self.num_heads, self.head_dim)

                k = torch.matmul(x_norm1, layer["wk"])
                if "bk" in layer: k = k + layer["bk"]
                k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

                v = torch.matmul(x_norm1, layer["wv"])
                if "bv" in layer: v = v + layer["bv"]
                v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

                if layer.get("q_norm") is not None:
                    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["q_norm"]
                if layer.get("k_norm") is not None:
                    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * layer["k_norm"]

                q = self._apply_rope(q, pos_offset)
                k = self._apply_rope(k, pos_offset)

                if layer["k_cache"] is None or pos_offset == 0:
                    layer["k_cache"] = k
                    layer["v_cache"] = v
                    k_full, v_full = k, v
                else:
                    prev_k = layer["k_cache"]
                    prev_v = layer["v_cache"]
                    if prev_k.shape[1] > pos_offset:
                        prev_k = prev_k[:, :pos_offset, :, :]
                        prev_v = prev_v[:, :pos_offset, :, :]
                    k_full = torch.cat([prev_k, k], dim=1)
                    v_full = torch.cat([prev_v, v], dim=1)
                    layer["k_cache"] = k_full
                    layer["v_cache"] = v_full

                rep = self.num_heads // self.num_kv_heads
                if rep > 1:
                    k_full = k_full.repeat_interleave(rep, dim=2)
                    v_full = v_full.repeat_interleave(rep, dim=2)

                a = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2),
                    is_causal=(seq_len > 1)
                ).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
                attn_out = torch.matmul(a, layer["wo"])

            x = x + attn_out

            # RMSNorm 2
            v2 = x.pow(2).mean(-1, keepdim=True)
            x_norm2 = x * torch.rsqrt(v2 + 1e-6) * layer["norm2"]

            # MoE Routing & SwiGLU FFN
            if layer.get("is_moe", False) and layer.get("exp_count", 0) > 0:
                exp_count = layer["exp_count"]
                top_k = min(self.top_k, exp_count)
                x_flat = x_norm2.view(-1, self.hidden_dim)
                num_toks = x_flat.shape[0]

                router_logits = torch.matmul(x_flat, layer["router"])
                weights = F.softmax(router_logits, dim=-1)
                top_weights, top_indices = torch.topk(weights, top_k, dim=-1)
                top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-6)

                ffn_out_0 = torch.zeros_like(x_flat)
                if self.use_tp:
                    ffn_out_1 = torch.zeros(num_toks, self.hidden_dim, device=self.dev1, dtype=self.dtype)
                    x_flat_1 = x_flat.to(self.dev1)
                    half_exp = exp_count // 2
                else:
                    ffn_out_1 = None
                    half_exp = exp_count

                # Group active tokens by selected expert
                for e in torch.unique(top_indices).tolist():
                    mask = (top_indices == e)
                    tok_idx, k_idx = torch.where(mask)
                    if tok_idx.numel() == 0:
                        continue
                    w_expert = top_weights[tok_idx, k_idx].unsqueeze(-1)

                    if self.use_tp and e >= half_exp:
                        g, u, d = self._get_expert_weights(layer, e, self.dev1)
                        tok_idx_1 = tok_idx.to(self.dev1)
                        inp = x_flat_1[tok_idx_1]
                        h = F.silu(torch.matmul(inp, g)) * torch.matmul(inp, u)
                        out_e = torch.matmul(h, d) * w_expert.to(self.dev1)
                        ffn_out_1.index_add_(0, tok_idx_1, out_e)
                    else:
                        g, u, d = self._get_expert_weights(layer, e, self.dev0)
                        inp = x_flat[tok_idx]
                        h = F.silu(torch.matmul(inp, g)) * torch.matmul(inp, u)
                        out_e = torch.matmul(h, d) * w_expert
                        ffn_out_0.index_add_(0, tok_idx, out_e)

                if self.use_tp:
                    ffn_out = (ffn_out_0 + ffn_out_1.to(self.dev0)).view(bsz, seq_len, self.hidden_dim)
                else:
                    ffn_out = ffn_out_0.view(bsz, seq_len, self.hidden_dim)
            else:
                if self.use_tp:
                    x_norm2_g1 = x_norm2.to(self.dev1)
                    # SwiGLU on dev0
                    g0 = F.silu(torch.matmul(x_norm2, layer["exp_gate_0"]))
                    u0 = torch.matmul(x_norm2, layer["exp_up_0"])
                    d0 = torch.matmul(g0 * u0, layer["exp_down_0"])

                    # SwiGLU on dev1
                    g1 = F.silu(torch.matmul(x_norm2_g1, layer["exp_gate_1"]))
                    u1 = torch.matmul(x_norm2_g1, layer["exp_up_1"])
                    d1 = torch.matmul(g1 * u1, layer["exp_down_1"])

                    ffn_out = d0 + d1.to(self.dev0)
                else:
                    g = F.silu(torch.matmul(x_norm2, layer["exp_gate"]))
                    u = torch.matmul(x_norm2, layer["exp_up"])
                    ffn_out = torch.matmul(g * u, layer["exp_down"])

            x = x + ffn_out

        return x.reshape(orig_shape)


class SwarmDrafter:
    """Multi-order Recursive N-Gram Prompt-Lookup Speculative Drafter for Stage 0.

    Supports 7-gram down to 2-gram matching, recursive continuation when candidate
    spans run out, and multi-branch candidate tree exploration for high-depth speculation (K=6-10).
    """
    def __init__(self, k: int = 6):
        self.k = k

    def draft(self, tokens: list[int], k: int = None) -> list[int]:
        if k is None:
            k = self.k
        if k <= 0 or not tokens:
            return []
        n_tokens = len(tokens)
        if n_tokens < 2:
            return []

        res = []
        curr_tokens = list(tokens)

        while len(res) < k:
            needed = k - len(res)
            found_chunk = None

            # Multi-order search: 7-gram down to 2-gram
            curr_n = len(curr_tokens)
            for order in (7, 6, 5, 4, 3, 2):
                if curr_n <= order:
                    continue
                suffix = curr_tokens[-order:]
                limit = curr_n - order
                for i in range(limit - 1, -1, -1):
                    if curr_tokens[i : i + order] == suffix:
                        cands = curr_tokens[i + order : i + order + needed]
                        if cands:
                            found_chunk = list(cands)
                            break
                if found_chunk:
                    break

            if found_chunk:
                res.extend(found_chunk)
                curr_tokens.extend(found_chunk)
            else:
                # No further matching n-grams in context; terminate draft cleanly without token spam
                break

        return res[:k]

    def draft_tree(self, tokens: list[int], k: int = 6, branches: int = 2) -> list[list[int]]:
        """Generate multi-branch candidate sequences for tree speculative decoding."""
        if k <= 0 or not tokens:
            return [[]]
        primary = self.draft(tokens, k=k)
        if not primary:
            return [[]]
        if branches <= 1 or len(tokens) < 3:
            return [primary]

        alt_branches = [primary]
        n_tokens = len(tokens)
        for order in (4, 3, 2):
            if n_tokens <= order:
                continue
            suffix = tokens[-order:]
            limit = n_tokens - order
            matches = []
            for i in range(limit - 1, -1, -1):
                if tokens[i : i + order] == suffix:
                    matches.append(i)
                    if len(matches) >= branches:
                        break
            if len(matches) > 1:
                sec_idx = matches[1]
                sec_cands = tokens[sec_idx + order : sec_idx + order + k]
                if sec_cands:
                    alt = list(sec_cands)
                    if alt != primary:
                        alt_branches.append(alt[:k])
                        break
        return alt_branches


class SwarmWorker:
    """Manages persistent WebSocket connection to GCP Hub and pipeline execution."""
    def __init__(self, stage_idx, total_stages, hub_url, shard, api_key):
        self.stage_idx = stage_idx
        self.total_stages = total_stages
        self.hub_url = hub_url
        self.shard = shard
        self.api_key = api_key
        self.running = True
        self.ws = None
        self.pending_responses = {}
        self.lock = threading.Lock()

    def _ensure_websockets(self):
        try:
            from websockets.asyncio import client
            return client
        except ImportError:
            sh("pip install -q websockets>=14".split())
            from websockets.asyncio import client
            return client

    async def run_ws_loop(self):
        ws_lib = self._ensure_websockets()
        hub_clean = self.hub_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/")
        if not hub_clean.endswith("/ws"):
            hub_clean = f"{hub_clean}/swarm/ws"
        stage_uri = f"{hub_clean}/{self.stage_idx}?total_stages={self.total_stages}"

        while self.running:
            try:
                log(f"Connecting stage {self.stage_idx} to hub: {stage_uri}")
                async with ws_lib.connect(stage_uri, additional_headers={"Authorization": "Bearer " + CFG["hub_key"]}, max_size=32 * 1024 * 1024, ping_interval=10, ping_timeout=10) as ws:
                    self.ws = ws
                    log(f"Stage {self.stage_idx} registered on GCP Hub")
                    while self.running:
                        msg = await ws.recv()
                        if isinstance(msg, bytes):
                            await self.handle_binary_frame(msg)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                log(f"Stage {self.stage_idx} websocket reconnecting: {type(e).__name__}: {e}")
                self.ws = None
                await asyncio.sleep(2.0)

    async def handle_binary_frame(self, raw_frame):
        try:
            hdr, payload = unpack_activation_frame(raw_frame)
        except Exception:
            return

        req_id = hdr["req_id"]

        if self.stage_idx == 0:
            # Stage 0 receives verified token return frames from Tail stage
            if hdr["flags"] & FLAG_TOKEN:
                tokens, step_id = unpack_token_payload(payload)
                with self.lock:
                    q = self.pending_responses.get(req_id)
                if q is not None:
                    q.put((tokens, step_id))
        elif self.stage_idx == self.total_stages - 1:
            # Tail stage receives activation from stage N-2
            prev_expected = self.total_stages - 2
            if hdr["stage_idx"] == prev_expected:
                num_tok = hdr["num_tokens"]
                dim = hdr["hidden_dim"]
                floats = dequantize_activations_q8_0(payload, num_tok * dim)

                # Extract candidate tokens for speculative verification
                candidates = []
                act_len = math.ceil(num_tok * dim / 32) * 34
                extra = payload[act_len:]
                if num_tok > 1:
                    num_cands = num_tok - 1
                    if len(extra) >= num_cands * 4:
                        candidates = list(struct.unpack(f"!{num_cands}I", extra[:num_cands * 4]))
                    else:
                        res = hdr.get("reserved", b"\x00" * 20)
                        if isinstance(res, (bytes, bytearray)) and len(res) >= min(5, num_cands) * 4:
                            try:
                                candidates = list(struct.unpack(f"!{min(5, num_cands)}I", res[:min(5, num_cands) * 4]))
                            except Exception:
                                candidates = []

                if self.shard.torch_available:
                    x = self.shard.forward_layers(floats, pos_offset=hdr["pos_offset"])
                    v = x.pow(2).mean(-1, keepdim=True)
                    x_norm = x * self.shard.torch.rsqrt(v + 1e-6) * self.shard.final_norm
                    x_norm_2d = x_norm.view(-1, self.shard.hidden_dim)
                    logits = self.shard.torch.matmul(x_norm_2d, self.shard.w_head.T)

                    if candidates and num_tok > 1:
                        verified_tokens = []
                        all_matched = True
                        for j, cand in enumerate(candidates):
                            pred = int(self.shard.torch.argmax(logits[j], dim=-1).item())
                            if pred == cand:
                                verified_tokens.append(cand)
                            else:
                                verified_tokens.append(pred)  # Bonus token from target model
                                all_matched = False
                                break
                        if all_matched:
                            last_idx = len(candidates)
                            if last_idx < logits.shape[0]:
                                bonus = int(self.shard.torch.argmax(logits[last_idx], dim=-1).item())
                                verified_tokens.append(bonus)
                            elif not verified_tokens:
                                verified_tokens.append(int(self.shard.torch.argmax(logits[-1], dim=-1).item()))
                        ret_tokens = verified_tokens
                    else:
                        next_tok = int(self.shard.torch.argmax(logits[-1], dim=-1).item())
                        ret_tokens = [next_tok]
                else:
                    if candidates and num_tok > 1:
                        verified_tokens = []
                        for j, cand in enumerate(candidates):
                            pred = (hdr["step_id"] * 17 + 42 + j) % 32000
                            if pred == cand or cand == pred:
                                verified_tokens.append(cand)
                            else:
                                verified_tokens.append(pred)
                                break
                        if len(verified_tokens) == len(candidates):
                            verified_tokens.append((hdr["step_id"] * 17 + 42 + len(candidates)) % 32000)
                        ret_tokens = verified_tokens or [(hdr["step_id"] * 17 + 42) % 32000]
                    else:
                        ret_tokens = [(hdr["step_id"] * 17 + 42) % 32000]

                # Pack return frame to stage 0
                ret_payload = pack_token_payload(ret_tokens, hdr["step_id"])
                ret_frame = pack_activation_frame(
                    hdr["req_id"], hdr["seq_id"], hdr["step_id"],
                    self.stage_idx, self.total_stages, len(ret_tokens), hdr["hidden_dim"],
                    hdr["pos_offset"], FLAG_TOKEN, ret_payload
                )
                if self.ws is not None:
                    await self.ws.send(ret_frame)
        else:
            # Worker stages receive activation from stage-1, compute, forward to stage+1
            if hdr["stage_idx"] == self.stage_idx - 1:
                num_tok = hdr["num_tokens"]
                dim = hdr["hidden_dim"]
                floats = dequantize_activations_q8_0(payload, num_tok * dim)
                act_len = math.ceil(num_tok * dim / 32) * 34
                extra = payload[act_len:]

                if self.shard.torch_available:
                    out = self.shard.forward_layers(floats, pos_offset=hdr["pos_offset"])
                    out_floats = out.flatten().tolist()
                else:
                    out_floats = [v * 1.0001 for v in floats]

                out_payload = quantize_activations_q8_0(out_floats) + extra
                res_bytes = hdr.get("reserved", b"\x00" * 20)
                out_frame = pack_activation_frame(
                    hdr["req_id"], hdr["seq_id"], hdr["step_id"],
                    self.stage_idx, self.total_stages, num_tok, dim,
                    hdr["pos_offset"], FLAG_ACTIVATION, out_payload, res_bytes
                )
                if self.ws is not None:
                    await self.ws.send(out_frame)


def start_swarm(server_bin):
    """Launch shard-local pipeline daemon or stage worker with intra-node TP=2."""
    stage_idx = int(CFG.get("stage_idx", 0))
    total_stages = int(CFG.get("stages", 6))
    hub_url = CFG.get("hub_url") or (CFG.get("opts") or {}).get("hub_url") or ""   # experimental: your own hub
    model_key = CFG.get("model_key") or "qwen3-235b-swarm"
    model_hf = CFG.get("model_hf") or "Qwen/Qwen3-235B-A22B-GGUF"
    api_key = CFG.get("api_key", "")

    tokenizer = SwarmTokenizer(model_hf=model_hf)

    # Initialize layer shard with Intra-Node TP=2 across GPU 0 and GPU 1
    hidden_dim = int(CFG.get("hidden_dim") or 8192)
    total_layers = int(CFG.get("total_layers") or 80)
    num_heads = int(CFG.get("num_heads") or 64)
    num_kv_heads = int(CFG.get("num_kv_heads") or 8)
    head_dim = int(CFG.get("head_dim") or 128)
    num_experts = int(CFG.get("num_experts") if CFG.get("num_experts") is not None else 0)
    vocab_size = int(CFG.get("vocab_size") or 152064)
    layers_per_stage = CFG.get("layers_per_stage")

    shard = SwarmTransformerShard(
        stage_idx=stage_idx,
        total_stages=total_stages,
        total_layers=total_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        top_k=8 if num_experts > 0 else 0,
        vocab_size=vocab_size,
        layers_per_stage=layers_per_stage,
    )
    log(f"Swarm stage {stage_idx} ({shard.role}) initialized layers {shard.layer_start}..{shard.layer_end-1} (TP={shard.use_tp})")

    worker = SwarmWorker(stage_idx, total_stages, hub_url, shard, api_key)

    # Start WebSocket client event loop in background thread
    ws_loop = asyncio.new_event_loop()
    def ws_thread_main():
        asyncio.set_event_loop(ws_loop)
        ws_loop.run_until_complete(worker.run_ws_loop())

    ws_thread = threading.Thread(target=ws_thread_main, daemon=True)
    ws_thread.start()

    # HTTP Handler serving health, models, and chat completions
    class SwarmHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _auth_ok(self):
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {api_key}" or not api_key

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/health":
                self.send_response(200 if worker.ws is not None else 503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "status": "ok",
                    "runtime": "swarm",
                    "stage": stage_idx,
                    "total_stages": total_stages,
                    "model": model_key,
                    "real_weights": getattr(shard, "real_weights", False),
                    "init_error": getattr(shard, "init_error", None),
                }).encode())
            elif p in ("/v1/models", "/models"):
                if not self._auth_ok():
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "Invalid API Key", "type": "authentication_error"}}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "object": "list",
                    "data": [{
                        "id": model_key,
                        "object": "model",
                        "owned_by": "cllm",
                        "runtime": "swarm",
                        "stages": total_stages,
                        "stage": stage_idx,
                    }]
                }).encode())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            req_id = None
            try:
                p = self.path.split("?")[0]
                if p in ("/v1/chat/completions", "/chat/completions"):
                    if not self._auth_ok():
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{"error": {"message": "Invalid API Key", "type": "authentication_error"}}')
                        return

                    length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(length) if length > 0 else b"{}"
                    try:
                        payload = json.loads(body)
                    except Exception:
                        payload = {}

                    stream = payload.get("stream", True)
                    max_tokens = min(256, int(payload.get("max_tokens") or 64))

                    if stage_idx != 0:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"info": f"worker stage {stage_idx}: active in swarm ring"}).encode())
                        return

                    # Stage 0 generation
                    req_id = uuid.uuid4()
                    import queue
                    q = queue.Queue()
                    with worker.lock:
                        worker.pending_responses[req_id] = q

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "keep-alive")
                        self.end_headers()

                    # Parse user messages into prompt
                    messages = payload.get("messages", [])
                    prompt_text = ""
                    for m in messages:
                        c = m.get("content", "")
                        if isinstance(c, str):
                            prompt_text += f"{m.get('role', 'user')}: {c}\n"
                    if not prompt_text:
                        prompt_text = "assistant: "

                    prompt_tokens = tokenizer.encode(prompt_text)
                    if not prompt_tokens:
                        prompt_tokens = [1]

                    # Reset KV cache for fresh generation
                    shard.reset_kv_cache()

                    # Prompt tokens & initial embedding
                    if shard.torch_available:
                        tok_tensor = shard.torch.tensor([t % shard.vocab_size for t in prompt_tokens], device=shard.dev0)
                        x0 = shard.forward_layers(shard.w_emb[tok_tensor], pos_offset=0)
                        q8_payload = quantize_activations_q8_0(x0[-1:].flatten().tolist())
                    else:
                        q8_payload = quantize_activations_q8_0([0.1] * hidden_dim)

                    # Stream initial prompt activation frame to GCP Hub
                    frame = pack_activation_frame(
                        req_id, 1, 0, 0, total_stages, 1, hidden_dim, len(prompt_tokens) - 1, FLAG_ACTIVATION, q8_payload
                    )
                    if worker.ws is not None:
                        asyncio.run_coroutine_threadsafe(worker.ws.send(frame), ws_loop)

                    tokens_gen = []
                    t_start = time.time()

                    # Get initial token from prompt prefill
                    try:
                        init_toks, _ = q.get(timeout=45.0)
                    except Exception:
                        init_toks = []

                    if init_toks:
                        first_tok = init_toks[0]
                        tokens_gen.append(first_tok)
                        word = tokenizer.decode([first_tok])
                        if stream:
                            chunk = {
                                "id": f"chatcmpl-{req_id.hex[:12]}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model_key,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": word},
                                    "finish_reason": None,
                                }]
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                    else:
                        first_tok = None

                    # Adaptive Speculative Chunk Decoding loop (K=4-10)
                    initial_k = int(CFG.get("spec_k") or 6)
                    min_k = int(CFG.get("min_spec_k") or 4)
                    spec_k = max(min_k, initial_k)
                    drafter = SwarmDrafter(k=spec_k - 1)
                    root_tok = first_tok
                    current_pos = len(prompt_tokens)
                    step = 1
                    eos_hit = first_tok in (0, 2, 151643) if first_tok is not None else False
                    recent_acceptance = []

                    while len(tokens_gen) < max_tokens and not eos_hit and root_tok is not None:
                        hist = prompt_tokens + tokens_gen
                        num_draft = min(spec_k - 1, max_tokens - len(tokens_gen)) if spec_k > 1 else 0
                        candidates = drafter.draft(hist, k=num_draft) if num_draft > 0 else []
                        if len(candidates) < num_draft and num_draft > 0:
                            ctx_candidates = [t for t in reversed(hist[-64:]) if t not in candidates and t != root_tok]
                            for c in ctx_candidates:
                                candidates.append(c)
                                if len(candidates) >= num_draft:
                                    break
                        chunk_tokens = [root_tok] + candidates
                        k_actual = len(chunk_tokens)

                        if shard.torch_available:
                            tok_t = shard.torch.tensor([t % shard.vocab_size for t in chunk_tokens], device=shard.dev0)
                            x_chunk = shard.forward_layers(shard.w_emb[tok_t], pos_offset=current_pos)
                            act_payload = quantize_activations_q8_0(x_chunk.flatten().tolist())
                        else:
                            act_payload = quantize_activations_q8_0([0.1] * (k_actual * hidden_dim))

                        cand_bytes = struct.pack(f"!{len(candidates)}I", *candidates) if candidates else b""
                        chunk_payload = act_payload + cand_bytes
                        reserved_bytes = cand_bytes[:20].ljust(20, b"\x00")

                        spec_frame = pack_activation_frame(
                            req_id, 1, step, 0, total_stages, k_actual, hidden_dim,
                            current_pos, FLAG_ACTIVATION, chunk_payload, reserved_bytes
                        )
                        if worker.ws is not None:
                            asyncio.run_coroutine_threadsafe(worker.ws.send(spec_frame), ws_loop)

                        try:
                            accepted, _ = q.get(timeout=45.0)
                        except Exception:
                            break

                        if not accepted:
                            break

                        for t in accepted:
                            tokens_gen.append(t)
                            w = tokenizer.decode([t])
                            if stream:
                                chunk = {
                                    "id": f"chatcmpl-{req_id.hex[:12]}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model_key,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"content": w},
                                        "finish_reason": None,
                                    }]
                                }
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                                self.wfile.flush()
                            if t in (0, 2, 151643) or len(tokens_gen) >= max_tokens:
                                eos_hit = True
                                break

                        current_pos += len(accepted)
                        root_tok = accepted[-1]
                        step += 1

                        # Dynamically tune speculative depth K based on acceptance rate
                        acc_ratio = len(accepted) / max(1, k_actual)
                        recent_acceptance.append(acc_ratio)
                        if len(recent_acceptance) >= 2:
                            avg_acc = sum(recent_acceptance[-3:]) / len(recent_acceptance[-3:])
                            if avg_acc >= 0.80 and spec_k < 10:
                                spec_k = min(10, spec_k + 1)
                            elif avg_acc < 0.45 and spec_k > min_k:
                                spec_k = max(min_k, spec_k - 1)

                    t_dur = max(0.001, time.time() - t_start)
                    speed = len(tokens_gen) / t_dur
                    log(f"[swarm] generated {len(tokens_gen)} tokens in {t_dur:.2f}s ({speed:.1f} tok/s) via speculative chunking (K={spec_k})")

                    if stream:
                        end_chunk = {
                            "id": f"chatcmpl-{req_id.hex[:12]}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model_key,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }]
                        }
                        self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        resp = {
                            "id": f"chatcmpl-{req_id.hex[:12]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": model_key,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": tokenizer.decode(tokens_gen)},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": len(prompt_tokens), "completion_tokens": len(tokens_gen), "total_tokens": len(prompt_tokens) + len(tokens_gen)}
                        }
                        self.wfile.write(json.dumps(resp).encode())

                else:
                    self.send_response(404)
                    self.end_headers()
            except Exception as e:
                log(f"SwarmHTTPHandler do_POST error: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                try:
                    if not self.wfile.closed:
                        stream_mode = locals().get("stream", True)
                        if stream_mode:
                            err_chunk = {"error": {"message": str(e), "type": "server_error"}}
                            self.wfile.write(f"data: {json.dumps(err_chunk)}\n\ndata: [DONE]\n\n".encode())
                            self.wfile.flush()
                        else:
                            self.send_response(500)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(json.dumps({"error": {"message": str(e), "type": "server_error"}}).encode())
                except Exception:
                    pass

            finally:
                if req_id is not None:
                    with worker.lock:
                        worker.pending_responses.pop(req_id, None)

    class S(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = S(("127.0.0.1", LLAMA_PORT), SwarmHTTPHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    log(f"swarm node stage {stage_idx} serving on {LLAMA_PORT}")
    return _SwarmHandle(srv=srv, thread=srv_thread, ws_thread=ws_thread, worker=worker)


if __name__ == "__main__":
    handle = start_swarm(None)
    while handle.poll() is None:
        time.sleep(2)
    sys.exit(1)
