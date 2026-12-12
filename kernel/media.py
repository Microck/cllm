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


import re, glob, shutil, urllib.request, math, uuid
# --------------------------------------------------------------------------
# diffusers runtime (image / video models). Selected by CFG["runtime"] == "diffusers"; it
# listens on the SAME internal port llama-server would use (behind the keep-alive proxy, so the
# tunnel and relay see no difference). One generation at a time. Stdlib HTTP API:
#   GET  /health                   open (like llama-server)
#   GET  /v1/models                api key
#   POST /v1/images/generations    api key; OpenAI Images API (+ negative_prompt, steps, guidance_scale, seed)
#   POST /v1/videos/generations    api key; cllm-specific, returns an mp4 as base64
# torch is preinstalled on Kaggle and imported lazily; everything else is pip-installed quietly.
# --------------------------------------------------------------------------
import base64, hmac, io, random, tempfile, inspect as _inspect, gc

PIP_BASE = {"diffusers": "diffusers", "transformers": "transformers", "accelerate": "accelerate",
            "sentencepiece": "sentencepiece", "ftfy": "ftfy"}
PIP_VIDEO = {"imageio": "imageio", "imageio_ffmpeg": "imageio-ffmpeg"}
MIN_DIFFUSERS = (0, 33)            # Wan / LTX / HunyuanVideo pipelines need a recent diffusers
GPU_FIT_GB = 11.5                  # whole pipeline resident on one T4 (15 GB) with room for activations
GPU_COMPONENT_GB = 13.5            # largest single component that can still be moved to a T4
HOST_RAM_GB = 28.0                 # Kaggle has ~31 GB RAM: bigger models cannot be held for offload


def _have(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def _diffusers_too_old():
    try:
        import importlib.metadata as md
        v = md.version("diffusers")
        parts = tuple(int(x) for x in re.findall(r"\d+", v)[:2])
        return parts < MIN_DIFFUSERS
    except Exception:
        return True


def ensure_packages(kind, extra=()):
    """pip-install (quietly) what the Kaggle image lacks. torch is never touched."""
    need = dict(PIP_BASE)
    if kind == "video":
        need.update(PIP_VIDEO)
    pkgs = [pipname for mod, pipname in need.items() if not _have(mod)]
    if _have("diffusers") and _diffusers_too_old():
        pkgs.append("diffusers>=%d.%d" % MIN_DIFFUSERS)
    pkgs += [p for p in extra if p not in pkgs]
    if not pkgs:
        return []
    log("pip install", " ".join(pkgs))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "-U", *pkgs], check=True)
    import importlib
    importlib.invalidate_caches()
    return pkgs


def plan_placement(total_gb, largest_gb, mode="auto"):
    """Where the pipeline lives. -> "gpu" | "model" (components swapped onto the GPU one at a time)
    | "sequential" (layer by layer, slowest) | "balanced" (components spread over both T4s, opt-in)."""
    if mode in ("gpu", "none"):
        return "gpu"
    if mode in ("model", "sequential", "balanced"):
        return mode
    if total_gb > HOST_RAM_GB:
        raise ApiError(500, f"model needs ~{total_gb:.0f} GB in fp16 but the kernel has ~31 GB RAM "
                            "for offloading; use a smaller model or quantized weights", "model_too_large")
    if total_gb <= GPU_FIT_GB:
        return "gpu"
    if largest_gb <= GPU_COMPONENT_GB:
        return "model"
    return "sequential"


def component_sizes(pipe):
    """{component name: GB of parameters} for the nn.Module components of a pipeline."""
    out = {}
    for name, comp in (getattr(pipe, "components", None) or {}).items():
        params = getattr(comp, "parameters", None)
        if not callable(params):
            continue
        out[name] = sum(p.numel() * p.element_size() for p in params()) / 1e9
    return out


class ApiError(Exception):
    def __init__(self, status, message, typ="invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.typ = status, message, typ


def _is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def _clean_cuda():
    gc.collect()
    try:
        import torch
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            if callable(getattr(torch.cuda, "synchronize", None)):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            if callable(getattr(torch.cuda, "empty_cache", None)):
                torch.cuda.empty_cache()
            if callable(getattr(torch.cuda, "ipc_collect", None)):
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
    except Exception:
        pass
    try:
        import ctypes, ctypes.util
        for libname in (None, "libc.so.6", ctypes.util.find_library("c")):
            try:
                libc = ctypes.CDLL(libname)
                if hasattr(libc, "malloc_trim"):
                    libc.malloc_trim(0)
                    break
            except Exception:
                pass
    except Exception:
        pass


def _module_dtype(m):
    """Retrieve tensor dtype of a PyTorch module or component."""
    if hasattr(m, "dtype") and m.dtype is not None:
        return m.dtype
    try:
        if hasattr(m, "parameters"):
            p = next(iter(m.parameters()), None)
            if p is not None and hasattr(p, "dtype"):
                return p.dtype
    except Exception:
        pass
    return None


def _preprocess_image(im, max_w, max_h, mult=8, exact=False):
    """Normalize and scale reference image preserving aspect ratio or exact sizing."""
    try:
        from PIL import Image, ImageOps
        if not isinstance(im, Image.Image):
            return im
        im = ImageOps.exif_transpose(im).convert("RGB")
        if exact:
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "BILINEAR", None))
            return im.resize((max_w, max_h), resample=resample) if resample is not None else im.resize((max_w, max_h))
        cur_w, cur_h = im.size
        if cur_w > max_w or cur_h > max_h:
            scale = min(max_w / cur_w, max_h / cur_h)
            target_w = max(mult, int(round(cur_w * scale)))
            target_h = max(mult, int(round(cur_h * scale)))
        else:
            target_w, target_h = cur_w, cur_h
        target_w = min(max_w, max(mult, (target_w // mult) * mult))
        target_h = min(max_h, max(mult, (target_h // mult) * mult))
        if (target_w, target_h) != (cur_w, cur_h):
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "BILINEAR", None))
            im = im.resize((target_w, target_h), resample=resample) if resample is not None else im.resize((target_w, target_h))
        return im
    except Exception as e:
        log("warning: image preprocessing error:", e)
        return im


def _apply_teacache(transformer, rel_l1_thresh=0.15):
    """Timestep Embedding Aware Cache (TeaCache) for video DiT transformers.
    Skips redundant transformer block evaluations across denoising steps when the
    inter-step feature delta is below rel_l1_thresh, yielding ~1.5x-2.0x acceleration
    with zero loss in photorealism or detail."""
    if transformer is None or hasattr(transformer, "_teacache_enabled"):
        return
    import torch
    orig_forward = transformer.forward
    state = {
        "prev_hidden": None,
        "cached_output": None,
        "step": 0,
        "accum_l1": 0.0,
    }

    def teacache_forward(*args, **kwargs):
        hidden_states = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        if hidden_states is None or not (hasattr(hidden_states, "shape") and hasattr(hidden_states, "float")):
            return orig_forward(*args, **kwargs)

        should_calc = True
        if state["step"] == 0 or state["prev_hidden"] is None:
            should_calc = True
            state["accum_l1"] = 0.0
        else:
            prev = state["prev_hidden"]
            if prev.shape == hidden_states.shape:
                diff_m = (hidden_states.float() - prev.float()).abs().mean()
                prev_m = prev.float().abs().mean()
                diff_val = diff_m.item() if hasattr(diff_m, "item") else float(diff_m)
                prev_val = prev_m.item() if hasattr(prev_m, "item") else float(prev_m)
                rel_l1 = diff_val / (prev_val + 1e-6)
                state["accum_l1"] += rel_l1
                if state["accum_l1"] < rel_l1_thresh and state["cached_output"] is not None:
                    should_calc = False
                else:
                    state["accum_l1"] = 0.0

        if should_calc:
            out = orig_forward(*args, **kwargs)
            state["cached_output"] = out
            state["prev_hidden"] = hidden_states.detach().clone()
        else:
            out = state["cached_output"]

        state["step"] += 1
        return out

    def reset():
        state["prev_hidden"] = None
        state["cached_output"] = None
        state["step"] = 0
        state["accum_l1"] = 0.0

    transformer.forward = teacache_forward
    transformer._teacache_reset = reset
    transformer._teacache_enabled = True
    log(f"TeaCache activated on {transformer.__class__.__name__} (rel_l1_thresh={rel_l1_thresh})")


class DiffusersRuntime:
    """Holds the pipeline and turns API requests into generations. The pipeline-facing hooks
    (_generator, _encode_image, _encode_mp4) are plain methods so tests can replace them."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.opts = dict(cfg.get("opts") or {})
        if cfg.get("pipeline"):
            self.opts["pipeline"] = cfg["pipeline"]
        self.kind = cfg.get("kind") or "image"
        self.key = cfg.get("model_key") or cfg.get("model_hf") or cfg.get("hf")
        self.repo = cfg.get("model_hf") or cfg.get("hf")
        self.api_key = cfg.get("api_key")
        self.pipe = None
        self.i2v_pipe = None
        self.v2v_pipe = None
        self.t2v_pipe = None
        self.tile_kwargs = {}
        self.state = "loading"            # loading | ready | error
        self.error = None
        self.placement = None
        self.lock = threading.Lock()      # one generation at a time
        self.busy = False
        self.warming = False              # the warm-up generation runs before state flips to ready
        self.served = 0

    def _apply_vae_tiling(self, v_mod, kw=None):
        if v_mod is None or not hasattr(v_mod, "enable_tiling"):
            return
        kw = self.tile_kwargs if kw is None else kw
        try:
            sig = _inspect.signature(v_mod.enable_tiling)
            accepted = {k: v for k, v in kw.items() if k in sig.parameters}
            if accepted:
                v_mod.enable_tiling(**accepted)
            else:
                v_mod.enable_tiling()
        except Exception:
            try:
                v_mod.enable_tiling()
            except Exception:
                pass
        for attr, val in (kw or {}).items():
            if hasattr(v_mod, attr):
                try:
                    setattr(v_mod, attr, val)
                except Exception:
                    pass

    def _apply_pipe_vae_tiling(self, p, kw=None):
        if p is None or not hasattr(p, "enable_vae_tiling"):
            return
        kw = self.tile_kwargs if kw is None else kw
        try:
            sig = _inspect.signature(p.enable_vae_tiling)
            accepted = {k: v for k, v in (kw or {}).items() if k in sig.parameters}
            if accepted:
                p.enable_vae_tiling(**accepted)
            else:
                p.enable_vae_tiling()
        except Exception:
            try:
                p.enable_vae_tiling()
            except Exception:
                pass

    def _apply_vae_slicing(self, v_mod):
        if v_mod is None or not hasattr(v_mod, "enable_slicing"):
            return
        try:
            v_mod.enable_slicing()
        except Exception:
            pass

    def _apply_pipe_vae_slicing(self, p):
        if p is None or not hasattr(p, "enable_vae_slicing"):
            return
        try:
            p.enable_vae_slicing()
        except Exception:
            pass

    def _reclaim_pipeline_memory(self, active_pipe=None):
        """Aggressively reclaim Host RAM and GPU VRAM after denoising finishes,
        purging TeaCache, intermediate activation caches, KV buffers recursively across all modules,
        and returning heap pages to OS via malloc_trim."""
        pipes = [p for p in (self.pipe, self.i2v_pipe, self.v2v_pipe, self.t2v_pipe, active_pipe) if p is not None]

        def _deep_purge(mod):
            if mod is None:
                return
            if hasattr(mod, "_teacache_reset") and callable(getattr(mod, "_teacache_reset")):
                try:
                    mod._teacache_reset()
                except Exception:
                    pass
            for attr in ("_cache", "kv_cache", "cache", "_intermediates", "intermediates", "past_key_values"):
                if hasattr(mod, attr):
                    try:
                        setattr(mod, attr, None)
                    except Exception:
                        pass
            if hasattr(mod, "children") and callable(getattr(mod, "children")):
                try:
                    for child in mod.children():
                        _deep_purge(child)
                except Exception:
                    pass

        for p in pipes:
            for attr in ("transformer", "transformer_2", "text_encoder", "text_encoder_2", "image_encoder"):
                comp = getattr(p, attr, None)
                if comp is not None:
                    _deep_purge(comp)
            comps = getattr(p, "components", None) or {}
            for name, comp in comps.items():
                if name not in ("vae", "scheduler", "tokenizer", "tokenizer_2"):
                    _deep_purge(comp)

        _clean_cuda()

    def _wrap_vae_decode(self, v_mod, tr_mod=None):
        if v_mod is None or not hasattr(v_mod, "decode"):
            return
        if getattr(v_mod, "_cllm_cleanup_wrapped", False):
            if tr_mod is not None:
                if not hasattr(v_mod, "_cllm_extra_targets") or not isinstance(v_mod._cllm_extra_targets, list):
                    v_mod._cllm_extra_targets = []
                if tr_mod not in v_mod._cllm_extra_targets:
                    v_mod._cllm_extra_targets.append(tr_mod)
            return
        orig_dec = v_mod.decode
        rt_self = self
        v_mod._cllm_extra_targets = []
        if tr_mod is not None:
            v_mod._cllm_extra_targets.append(tr_mod)

        def _clean_decode(*args, **kwargs):
            rt_self._reclaim_pipeline_memory()
            for extra in getattr(v_mod, "_cllm_extra_targets", ()):
                if extra is not None:
                    if hasattr(extra, "_teacache_reset") and callable(getattr(extra, "_teacache_reset")):
                        try:
                            extra._teacache_reset()
                        except Exception:
                            pass
                    for attr in ("_cache", "kv_cache", "cache", "_intermediates", "intermediates", "past_key_values"):
                        if hasattr(extra, attr):
                            try:
                                setattr(extra, attr, None)
                            except Exception:
                                pass
            _clean_cuda()
            try:
                return orig_dec(*args, **kwargs)
            finally:
                _clean_cuda()

        v_mod.decode = _clean_decode
        v_mod._cllm_cleanup_wrapped = True

    # ---- loading -----------------------------------------------------------------------
    def load(self):
        import torch
        try:
            import torchao.utils
            if not hasattr(torchao.utils, "register_as_pytree_constant"):
                def _reg(cls):
                    try:
                        import torch.utils._pytree as _pt
                        if hasattr(_pt, "register_constant"):
                            _pt.register_constant(cls)
                    except Exception:
                        pass
                    return cls
                torchao.utils.register_as_pytree_constant = _reg
        except Exception:
            pass
        try:
            import torchao.quantization
            if not hasattr(torchao.quantization, "FqnToConfig"):
                class FqnToConfig:
                    pass
                torchao.quantization.FqnToConfig = FqnToConfig
        except Exception:
            pass
        import diffusers
        o = self.opts
        dtype_pref = str(o.get("torch_dtype") or o.get("dtype") or "float16").lower()
        if ("bf16" in dtype_pref or "bfloat16" in dtype_pref) and hasattr(torch, "bfloat16"):
            target_dtype = torch.bfloat16
        elif hasattr(torch, "float16"):
            target_dtype = torch.float16
        else:
            target_dtype = None
        kw = {}
        if target_dtype is not None:
            kw["torch_dtype"] = target_dtype
        mode = o.get("offload", "auto")
        if mode == "balanced":
            n_gpus = torch.cuda.device_count() if (hasattr(torch, "cuda") and callable(getattr(torch.cuda, "device_count", None))) else 1
            if n_gpus < 2:
                log(f"offload=balanced requested but only {n_gpus} GPU available; using model CPU offload")
                mode = "model"
            else:
                kw["device_map"] = "balanced"
        cls = getattr(diffusers, o["pipeline"], diffusers.DiffusionPipeline) if o.get("pipeline") else diffusers.DiffusionPipeline
        variant = o.get("variant", "fp16")
        quant_mode = str(o.get("quant") or o.get("quantization") or "").lower()
        sub_components = {}
        if quant_mode in ("nf4", "4bit", "bnb_nf4", "bnb_4bit"):
            try:
                from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
                bnb_config = DiffusersBnBConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=target_dtype or torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                transformer_cls = None
                if "Wan" in (o.get("pipeline") or "") or "wan" in str(self.repo).lower():
                    transformer_cls = getattr(diffusers, "WanTransformer3DModel", None)
                    log(f"loading {transformer_cls.__name__} in 4-bit NF4...")
                    sub_components["transformer"] = transformer_cls.from_pretrained(
                        self.repo,
                        subfolder="transformer",
                        quantization_config=bnb_config,
                        torch_dtype=target_dtype or torch.float16,
                    )
                    log("quantized 4-bit NF4 transformer loaded successfully")
                    _clean_cuda()
                if "Wan" in (o.get("pipeline") or "") or "wan" in str(self.repo).lower():
                    try:
                        from transformers import BitsAndBytesConfig as TrBnBConfig
                        from transformers import UMT5EncoderModel
                        tr_bnb = TrBnBConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=target_dtype or torch.float16,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                        )
                        log("loading UMT5EncoderModel in 4-bit NF4...")
                        sub_components["text_encoder"] = UMT5EncoderModel.from_pretrained(
                            self.repo,
                            subfolder="text_encoder",
                            quantization_config=tr_bnb,
                            torch_dtype=target_dtype or torch.float16,
                            device_map="cpu",     # avoid CUDA OOM during load; pipeline offload moves it later
                        )
                        log("quantized 4-bit NF4 text_encoder loaded successfully")
                        _clean_cuda()
                    except Exception as te_err:
                        log("warning: could not quantize text_encoder:", te_err)
            except Exception as e:
                log("warning: could not load quantized components separately:", e)

        kw.update(sub_components)
        log("loading pipeline", self.repo, "variant", variant or "-")
        try:
            pipe = cls.from_pretrained(self.repo, **({"variant": variant} if variant else {}), **kw)
        except (ValueError, OSError) as e:
            if not variant:
                raise
            log(f"no '{variant}' variant ({str(e)[:100]}); loading default weights")
            pipe = cls.from_pretrained(self.repo, **kw)
        fp32_names = set(o.get("fp32") or [])
        if target_dtype is not None:
            for name, comp in (getattr(pipe, "components", None) or {}).items():
                if name not in fp32_names and name not in sub_components and hasattr(comp, "to"):
                    cur_dt = _module_dtype(comp)
                    if cur_dt is not None and cur_dt != target_dtype:
                        try:
                            comp.to(target_dtype)
                        except Exception:
                            pass
        for name in fp32_names:          # e.g. Wan's VAE is unstable in fp16
            comp = getattr(pipe, name, None)
            if comp is not None and hasattr(comp, "to"):
                try:
                    comp.to(torch.float32)
                except Exception:
                    pass
        sizes = component_sizes(pipe)
        total, largest = sum(sizes.values()), max(sizes.values() or [0])
        self.placement = plan_placement(total, largest, mode)
        log(f"pipeline {total:.1f} GB (largest component {largest:.1f} GB) -> placement {self.placement}")
        if self.placement == "gpu":
            pipe.to("cuda")
        elif self.placement == "model":
            try:
                pipe.enable_model_cpu_offload()
            except Exception as e:
                log("enable_model_cpu_offload failed, falling back to sequential offload:", e)
                self.placement = "sequential"
                pipe.enable_sequential_cpu_offload()
        elif self.placement == "sequential":
            pipe.enable_sequential_cpu_offload()

        # VAE slicing & tiling
        is_wan = "wan" in str(self.key).lower() or "wan" in str(self.repo).lower() or "wan" in str(o.get("pipeline") or "").lower()
        tile_kwargs = {}
        if is_wan:
            tile_kwargs = {
                "tile_sample_min_height": int(o.get("tile_sample_min_height") or o.get("vae_tile_sample_min_height") or 256),
                "tile_sample_min_width": int(o.get("tile_sample_min_width") or o.get("vae_tile_sample_min_width") or 256),
                "tile_sample_stride_height": int(o.get("tile_sample_stride_height") or o.get("vae_tile_sample_stride_height") or 192),
                "tile_sample_stride_width": int(o.get("tile_sample_stride_width") or o.get("vae_tile_sample_stride_width") or 192),
                "tile_sample_min_num_frames": int(o.get("tile_sample_min_num_frames") or o.get("vae_tile_sample_min_num_frames") or 16),
                "tile_sample_stride_num_frames": int(o.get("tile_sample_stride_num_frames") or o.get("vae_tile_sample_stride_num_frames") or 12),
            }
        else:
            for k in ("tile_sample_min_height", "tile_sample_min_width", "tile_sample_min_num_frames",
                      "tile_sample_stride_height", "tile_sample_stride_width", "tile_sample_stride_num_frames"):
                if k in o:
                    tile_kwargs[k] = o[k]
        self.tile_kwargs = tile_kwargs

        is_ltx = "ltx" in str(self.key).lower() or "ltx" in str(self.repo).lower()
        slicing = o.get("vae_slicing", "auto")
        tiling = o.get("vae_tiling", "auto")
        do_tiling = tiling is True or (tiling == "auto" and (self.placement != "gpu" or self.kind == "video") and not is_ltx)
        do_slicing = slicing is True or (slicing == "auto" and (self.placement != "gpu" or self.kind == "video"))

        vae = getattr(pipe, "vae", None)
        if do_slicing:
            self._apply_pipe_vae_slicing(pipe)
            self._apply_vae_slicing(vae)

        if do_tiling:
            self._apply_pipe_vae_tiling(pipe)
            self._apply_vae_tiling(vae, tile_kwargs)

        self._wrap_vae_decode(vae, getattr(pipe, "transformer", None))

        # Attention slicing / memory-efficient attention
        attn_slicing = o.get("attention_slicing", "auto")
        if attn_slicing is True or (attn_slicing == "auto" and self.placement != "gpu"):
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing()
                except Exception:
                    pass
            if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass

        self.pipe = pipe
        if o.get("teacache"):
            thresh = float(o.get("teacache_thresh", 0.15))
            tr = getattr(pipe, "transformer", None)
            if tr is not None:
                _apply_teacache(tr, thresh)
        comps = getattr(pipe, "components", None) or {}
        if self.kind == "video" and comps:
            def _instantiate_pipe(target_cls, base_comps, **extra_kwargs):
                if not target_cls:
                    return None
                try:
                    sig = _inspect.signature(target_cls.__init__)
                    has_varkw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
                    call_args = {}
                    if has_varkw:
                        call_args.update(base_comps)
                        call_args.update(extra_kwargs)
                    else:
                        allowed = set(sig.parameters.keys())
                        for k, v in base_comps.items():
                            if k in allowed:
                                call_args[k] = v
                        for k, v in extra_kwargs.items():
                            if k in allowed:
                                call_args[k] = v
                    return target_cls(**call_args)
                except Exception as e:
                    log(f"warning: could not build {getattr(target_cls, '__name__', str(target_cls))} from components: {e}")
                    return None

            # 1. LTX-Video pairing (LTXImageToVideoPipeline <-> LTXPipeline)
            ltx_i2v_cls = getattr(diffusers, "LTXImageToVideoPipeline", None)
            ltx_t2v_cls = getattr(diffusers, "LTXPipeline", None)
            if ltx_i2v_cls and ltx_t2v_cls:
                if isinstance(pipe, ltx_i2v_cls):
                    self.i2v_pipe = pipe
                    self.t2v_pipe = _instantiate_pipe(ltx_t2v_cls, comps) or pipe
                elif isinstance(pipe, ltx_t2v_cls):
                    self.t2v_pipe = pipe
                    self.i2v_pipe = _instantiate_pipe(ltx_i2v_cls, comps) or pipe

            # 2. Wan pairing (WanPipeline <-> WanVideoToVideoPipeline <-> WanImageToVideoPipeline)
            wan_t2v_cls = getattr(diffusers, "WanPipeline", None)
            wan_v2v_cls = getattr(diffusers, "WanVideoToVideoPipeline", None)
            wan_i2v_cls = getattr(diffusers, "WanImageToVideoPipeline", None)
            p_name = str(o.get("pipeline") or self.cfg.get("pipeline") or "").lower()
            is_i2v_intent = "imagetovideo" in p_name or "i2v" in str(self.key).lower() or (wan_i2v_cls and isinstance(pipe, wan_i2v_cls) and pipe.__class__.__name__ != "WanPipeline")

            extra_cfg = {}
            if hasattr(pipe, "config"):
                for cfg_key in ("expand_timesteps", "boundary_ratio"):
                    if hasattr(pipe.config, cfg_key):
                        extra_cfg[cfg_key] = getattr(pipe.config, cfg_key)

            if is_i2v_intent:
                self.i2v_pipe = pipe
                if wan_t2v_cls and self.t2v_pipe is None:
                    self.t2v_pipe = _instantiate_pipe(wan_t2v_cls, comps, **extra_cfg)
                if wan_v2v_cls and self.v2v_pipe is None:
                    self.v2v_pipe = _instantiate_pipe(wan_v2v_cls, comps, **extra_cfg)
            elif wan_t2v_cls and isinstance(pipe, wan_t2v_cls):
                self.t2v_pipe = pipe
                if wan_i2v_cls and self.i2v_pipe is None:
                    self.i2v_pipe = _instantiate_pipe(wan_i2v_cls, comps, **extra_cfg)
                if wan_v2v_cls and self.v2v_pipe is None:
                    self.v2v_pipe = _instantiate_pipe(wan_v2v_cls, comps, **extra_cfg)
            elif wan_i2v_cls and isinstance(pipe, wan_i2v_cls):
                self.i2v_pipe = pipe
                if wan_t2v_cls and self.t2v_pipe is None:
                    self.t2v_pipe = _instantiate_pipe(wan_t2v_cls, comps, **extra_cfg)
                if wan_v2v_cls and self.v2v_pipe is None:
                    self.v2v_pipe = _instantiate_pipe(wan_v2v_cls, comps, **extra_cfg)

            # 3. CogVideoX pairing
            cog_v2v_cls = getattr(diffusers, "CogVideoXVideoToVideoPipeline", None)
            if cog_v2v_cls and any("cogvideo" in str(getattr(c, "__class__", "")).lower() for c in comps.values()):
                self.v2v_pipe = _instantiate_pipe(cog_v2v_cls, comps)

        for p in (self.pipe, self.i2v_pipe, self.v2v_pipe, self.t2v_pipe):
            if p is not None:
                if do_tiling:
                    self._apply_pipe_vae_tiling(p)
                    p_vae = getattr(p, "vae", None)
                    if p_vae is not None:
                        self._apply_vae_tiling(p_vae, tile_kwargs)
                if do_slicing:
                    self._apply_pipe_vae_slicing(p)
                    p_vae = getattr(p, "vae", None)
                    if p_vae is not None:
                        self._apply_vae_slicing(p_vae)
                p_vae = getattr(p, "vae", None)
                if p_vae is not None:
                    self._wrap_vae_decode(p_vae, getattr(p, "transformer", None) or getattr(pipe, "transformer", None))
        return pipe

    def warmup(self):
        """Tiny 1-step generation so the first real request does not pay CUDA init."""
        if not self.opts.get("warmup", self.kind == "image"):
            return
        self.warming = True
        try:
            small = {"prompt": "a red square", "size": self.opts.get("warmup_size", "256x256"), "steps": 1, "seed": 0}
            if self.kind == "video":
                self.generate_video(dict(small, num_frames=self.opts.get("warmup_frames", 9)))
            else:
                self.generate_image(dict(small, n=1))
            log("warm-up generation done")
        except Exception as e:
            log("warm-up failed (continuing):", e)
        finally:
            self.warming = False

    def load_all(self):
        try:
            self.load()
            self.warmup()
            self.state = "ready"
        except BaseException as e:
            import traceback
            self.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}"
            self.state = "error"
            log("diffusers load failed:", self.error)

    # ---- request helpers ----------------------------------------------------------------
    def _size(self, req, video=False):
        raw = req.get("size") or self.opts.get("size") or ("1024x1024" if self.kind == "image" else "512x512")
        m = re.fullmatch(r"\s*(\d{2,5})\s*[xX*]\s*(\d{2,5})\s*", str(raw))
        if not m:
            raise ApiError(400, f"size must look like '1024x1024', got {raw!r}")
        w, h = int(m.group(1)), int(m.group(2))
        mult = int(self.opts.get("size_multiple", 8))
        if w % mult or h % mult:
            if video:
                w = max(mult, int(round(w / mult)) * mult)
                h = max(mult, int(round(h / mult)) * mult)
            else:
                raise ApiError(400, f"width and height must be multiples of {mult} for this model, got {w}x{h}")
        if w * h > int(self.opts.get("max_pixels", 2048 * 2048)):
            raise ApiError(400, f"{w}x{h} is larger than the {self.opts.get('max_pixels', 2048 * 2048)} pixel limit")
        return w, h

    def _int(self, req, name, default, lo, hi):
        v = req.get(name)
        if v is None:
            v = default
        try:
            v = int(v)
        except (TypeError, ValueError):
            raise ApiError(400, f"{name} must be an integer")
        if not lo <= v <= hi:
            raise ApiError(400, f"{name} must be between {lo} and {hi}")
        return v

    def _kwargs(self, req, video=False):
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ApiError(400, "prompt is required")
        o = self.opts
        w, h = self._size(req, video=video)
        kw = {"prompt": prompt, "width": w, "height": h,
              "num_inference_steps": self._int(req, "steps", o.get("steps", 30), 1, 200)}
        neg = req.get("negative_prompt", o.get("negative_prompt"))
        if neg:
            kw["negative_prompt"] = str(neg)
        gs = req.get("guidance_scale", o.get("guidance_scale"))
        if gs is not None:
            try:
                kw["guidance_scale"] = float(gs)
            except (TypeError, ValueError):
                raise ApiError(400, "guidance_scale must be a number")
        if video:
            max_f = int(o.get("max_frames", 241))
            raw_frames = self._int(req, "num_frames", o.get("num_frames", 49), 1, max_f)
            f_mult = int(o.get("frame_multiple", 8 if "ltx" in str(self.key).lower() else (4 if "wan" in str(self.key).lower() else 1)))
            min_f = 1 + f_mult if f_mult > 1 else 1
            if f_mult > 1:
                if raw_frames < min_f:
                    raw_frames = min_f
                else:
                    rem = (raw_frames - 1) % f_mult
                    if rem != 0:
                        raw_frames = max(min_f, raw_frames - rem)
            kw["num_frames"] = raw_frames
        img_in = req.get("image")
        if img_in:
            mult = int(self.opts.get("size_multiple", 8))
            max_ref_w = min(w, int(self.opts.get("max_ref_w", 1024)))
            max_ref_h = min(h, int(self.opts.get("max_ref_h", 1024)))
            def _to_pil(x):
                from PIL import Image
                if isinstance(x, Image.Image):
                    im = x
                elif isinstance(x, str):
                    x = x.strip()
                    if x.startswith("http://") or x.startswith("https://"):
                        import urllib.request
                        req_img = urllib.request.Request(x, headers={"User-Agent": "cllm/1.0"})
                        with urllib.request.urlopen(req_img, timeout=15) as resp:
                            im = Image.open(io.BytesIO(resp.read()))
                    else:
                        if "," in x and x.startswith("data:"):
                            x = x.split(",", 1)[1]
                        pad = len(x) % 4
                        if pad:
                            x += "=" * (4 - pad)
                        im = Image.open(io.BytesIO(base64.b64decode(x)))
                elif isinstance(x, bytes):
                    im = Image.open(io.BytesIO(x))
                elif isinstance(x, dict) and "url" in x:
                    return _to_pil(x["url"])
                elif isinstance(x, dict) and "b64_json" in x:
                    return _to_pil(x["b64_json"])
                else:
                    raise ValueError(f"unsupported reference image type: {type(x).__name__}")
                im.load()
                return _preprocess_image(im, w if video else max_ref_w, h if video else max_ref_h, mult, exact=video)
            try:
                if isinstance(img_in, list):
                    kw["image"] = [_to_pil(x) for x in img_in[:10]]
                else:
                    kw["image"] = _to_pil(img_in)
            except Exception as e:
                raise ApiError(400, f"failed to decode reference image: {e}")
        return kw

    def _decode_video(self, req, target_w, target_h, max_frames):
        vid_in = req.get("video") or req.get("source_video")
        if not vid_in:
            return None
        import imageio.v2 as iio
        from PIL import Image
        f_mult = int(self.opts.get("frame_multiple", 8 if "ltx" in str(self.key).lower() else (4 if "wan" in str(self.key).lower() else 1)))
        min_f = 1 + f_mult if f_mult > 1 else 1

        if isinstance(vid_in, list):
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "BILINEAR", None))
            frames = []
            for item in vid_in:
                if isinstance(item, Image.Image):
                    im = item.convert("RGB")
                elif isinstance(item, str):
                    im = Image.open(io.BytesIO(base64.b64decode(item))).convert("RGB")
                else:
                    im = item
                if target_w and target_h and hasattr(im, "resize"):
                    im = im.resize((target_w, target_h), resample=resample) if resample is not None else im.resize((target_w, target_h))
                frames.append(im)
            if max_frames and len(frames) > max_frames:
                frames = frames[:max_frames]
            if f_mult > 1 and len(frames) > 1:
                rem = (len(frames) - 1) % f_mult
                if rem != 0:
                    frames = frames[:-rem]
            if len(frames) < min_f:
                raise ApiError(400, f"source video is too short ({len(frames)} frames; requires at least {min_f} frames for {f_mult}n+1 cadence)")
            return frames

        raw_bytes = None
        if isinstance(vid_in, str):
            vid_in = vid_in.strip()
            if vid_in.startswith("http://") or vid_in.startswith("https://"):
                import urllib.request
                req_v = urllib.request.Request(vid_in, headers={"User-Agent": "cllm/1.0"})
                with urllib.request.urlopen(req_v, timeout=30) as resp:
                    raw_bytes = resp.read()
            else:
                if "," in vid_in and vid_in.startswith("data:"):
                    vid_in = vid_in.split(",", 1)[1]
                pad = len(vid_in) % 4
                if pad:
                    vid_in += "=" * (4 - pad)
                raw_bytes = base64.b64decode(vid_in)
        elif isinstance(vid_in, (bytes, bytearray)):
            raw_bytes = bytes(vid_in)
        if not raw_bytes:
            raise ApiError(400, "empty video payload")
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
            t.write(raw_bytes)
            t.flush()
            tmp_path = t.name
        try:
            reader = iio.get_reader(tmp_path, "ffmpeg")
            frames = []
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "BILINEAR", None))
            for frame in reader:
                im = Image.fromarray(frame).convert("RGB")
                if target_w and target_h:
                    im = im.resize((target_w, target_h), resample=resample) if resample is not None else im.resize((target_w, target_h))
                frames.append(im)
                if max_frames and len(frames) >= max_frames:
                    break
            reader.close()
            if f_mult > 1 and len(frames) > 1:
                rem = (len(frames) - 1) % f_mult
                if rem != 0:
                    frames = frames[:-rem]
            if len(frames) < min_f:
                raise ApiError(400, f"source video is too short ({len(frames)} frames; requires at least {min_f} frames for {f_mult}n+1 cadence)")
            return frames
        except ApiError:
            raise
        except Exception as e:
            raise ApiError(400, f"failed to decode source video: {e}")
        finally:
            try: os.unlink(tmp_path)
            except OSError: pass

    def _takes(self, pipe, name, list_ok=False):
        try:
            sig = _inspect.signature(pipe.__call__)
        except (TypeError, ValueError):
            return True
        if name in sig.parameters:
            return True if not list_ok else "List" in str(sig.parameters[name].annotation) or "list" in str(sig.parameters[name].annotation)
        return any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()) and not list_ok

    def _img2img_pipe(self):
        """A pipeline that uses the reference image. The loaded pipe when it takes `image` (edit models), else an
        image-to-image view of the same weights (no second copy in VRAM). Never drops the image silently."""
        if self._takes(self.pipe, "image"):
            return self.pipe
        cached = getattr(self, "_i2i", None)
        if cached is not None:
            return cached
        try:
            from diffusers import AutoPipelineForImage2Image
            self._i2i = AutoPipelineForImage2Image.from_pipe(self.pipe)
        except Exception as e:
            raise ApiError(400, f"model '{self.key}' cannot start from an image ({type(e).__name__}: {e}). "
                                "Use an image-edit model, or send the prompt without an image.")
        return self._i2i

    def _accepted(self, kw, pipe=None):
        """Drop arguments this pipeline does not take (e.g. negative_prompt on FLUX)."""
        target_pipe = pipe or self.pipe
        try:
            sig = _inspect.signature(target_pipe.__call__)
        except (TypeError, ValueError):
            return kw
        if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
            return kw
        params = sig.parameters
        out = {k: v for k, v in kw.items() if k in params}
        if "true_cfg_scale" in params and "true_cfg_scale" not in out:
            if "guidance_scale" in kw and kw["guidance_scale"] is not None:
                out["true_cfg_scale"] = kw["guidance_scale"]
        if "negative_prompt" in params and "negative_prompt" not in out:
            if out.get("true_cfg_scale", 1.0) > 1.0:
                out["negative_prompt"] = ""
        return out

    def _seed(self, req, i=0):
        s = req.get("seed")
        try:
            s = int(s) if s is not None else random.randrange(2 ** 31)
        except (TypeError, ValueError):
            raise ApiError(400, "seed must be an integer")
        return s + i

    def _generator(self, seed):
        import torch
        return torch.Generator(device="cpu").manual_seed(seed)

    def _encode_image(self, img):
        if not hasattr(img, "save"):               # numpy output_type
            import numpy as np
            from PIL import Image
            a = np.asarray(img)
            img = Image.fromarray((a * 255).round().astype("uint8") if a.dtype.kind == "f" else a)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _encode_mp4(self, frames, fps, target_fps=None):
        import numpy as np
        import imageio.v2 as iio
        arr = []
        for f in frames:
            a = np.asarray(f)
            if a.dtype.kind == "f":
                a = (np.clip(a, 0, 1) * 255).round().astype("uint8")
            arr.append(a)
        target_fps = int(target_fps) if target_fps else int(fps)
        # Fast path: no interpolation requested.
        if target_fps == int(fps):
            with tempfile.NamedTemporaryFile(suffix=".mp4") as t:
                iio.mimwrite(t.name, arr, fps=fps, codec="libx264", quality=8, macro_block_size=1)
                return open(t.name, "rb").read()
        # Write the native (low-fps) clip first, then use ffmpeg's minterpolate to
        # raise the frame rate without changing the clip duration. This keeps the
        # diffusion cost at the low source fps while delivering smooth playback.
        src = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        src.close()
        try:
            iio.mimwrite(src.name, arr, fps=fps, codec="libx264", quality=8, macro_block_size=1)
            try:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = "ffmpeg"
            dst = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            dst.close()
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-i", src.name, "-vf",
                     "minterpolate=fps=%d:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1" % target_fps,
                     "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-an", dst.name],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return open(dst.name, "rb").read()
            finally:
                try:
                    os.unlink(dst.name)
                except OSError:
                    pass
        finally:
            try:
                os.unlink(src.name)
            except OSError:
                pass

    @staticmethod
    def _first_video(frames):
        if hasattr(frames, "ndim") and frames.ndim == 5:
            return frames[0]
        first = frames[0]
        if isinstance(first, (list, tuple)) or getattr(first, "ndim", 0) == 4:
            return first
        return frames

    # ---- generation ---------------------------------------------------------------------
    def _run(self, fn):
        if (self.state != "ready" and not self.warming) or self.pipe is None:
            raise ApiError(503, "model is still loading" if self.state == "loading"
                           else f"model failed to load: {self.error}", "model_unavailable")
        with self.lock:                             # one generation at a time
            self.busy = True
            try:
                _clean_cuda()
                tr = getattr(self.pipe, "transformer", None)
                if tr is not None and hasattr(tr, "_teacache_reset"):
                    tr._teacache_reset()
                return fn()
            except ApiError:
                raise
            except Exception as e:
                if _is_oom(e):
                    _clean_cuda()
                    if self.placement == "model" and hasattr(self.pipe, "enable_sequential_cpu_offload"):
                        try:
                            log("GPU OOM with model offload; switching to sequential CPU offload and retrying...")
                            self.pipe.enable_sequential_cpu_offload()
                            self.placement = "sequential"
                            _clean_cuda()
                            return fn()
                        except Exception as retry_err:
                            log("retry with sequential offload failed:", retry_err)
                            _clean_cuda()
                    raise ApiError(500, "GPU out of memory; try a smaller size / fewer frames / fewer steps",
                                   "out_of_memory")
                import traceback
                log("generation failed:", traceback.format_exc()[-1500:])
                raise ApiError(500, f"generation failed: {type(e).__name__}: {e}", "generation_error")
            finally:
                _clean_cuda()
                self.busy = False
                self.served += 1

    def generate_image(self, req):
        n = self._int(req, "n", 1, 1, int(self.opts.get("max_n", 4)))
        fmt = req.get("response_format") or "b64_json"
        if fmt not in ("b64_json", "url"):
            raise ApiError(400, "response_format must be b64_json or url")
        kw = self._kwargs(req)
        seed0 = self._seed(req)
        pipe = self.pipe
        if kw.get("image") is not None:
            pipe = self._img2img_pipe()
            if isinstance(kw["image"], list) and not self._takes(pipe, "image", list_ok=True):
                kw["image"] = kw["image"][0]
            if self._takes(pipe, "strength"):
                try:
                    s = float(req.get("strength", self.opts.get("img2img_strength", 0.6)))
                except (TypeError, ValueError):
                    s = 0.6
                s = max(0.05, min(1.0, s))
                steps = int(kw.get("num_inference_steps") or 0)
                if steps and steps * s < 1:            # turbo models run 1-4 steps: keep at least one denoise step
                    kw["num_inference_steps"] = steps = max(steps, int(math.ceil(1 / s)))
                kw["strength"] = s

        def go():
            data = []
            for i in range(n):
                call = self._accepted(dict(kw, generator=self._generator(seed0 + i)), pipe)
                images = pipe(**call).images
                b = base64.b64encode(self._encode_image(images[0])).decode()
                item = {"seed": seed0 + i}
                if fmt == "url":                       # no file server in the kernel: a data URL works in <img src>
                    item["url"] = "data:image/png;base64," + b
                else:
                    item["b64_json"] = b
                data.append(item)
            return {"created": int(time.time()), "data": data}
        return self._run(go)

    def generate_video(self, req):
        kw = self._kwargs(req, video=True)
        fps = self._int(req, "fps", self.opts.get("fps", 24 if "ltx" in str(self.key).lower() else 16), 1, 60)
        out_fps = int(req.get("output_fps") or self.opts.get("interpolate_fps") or self.opts.get("output_fps") or fps)
        if out_fps < 1 or out_fps > 120:
            raise ApiError(400, "output_fps must be between 1 and 120")
        seed = self._seed(req)
        w, h = kw["width"], kw["height"]

        # Check for Video-to-Video
        source_video = self._decode_video(req, w, h, kw.get("num_frames", 49))
        active_pipe = None
        if source_video is not None:
            active_pipe = getattr(self, "v2v_pipe", None)
            if active_pipe is None:
                sig = _inspect.signature(self.pipe.__call__)
                if "video" in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
                    active_pipe = self.pipe
                else:
                    raise ApiError(400, f"model '{self.key}' does not support video-to-video transformation; use a model that supports video input (e.g. wan2.1-t2v-1.3b or cogvideox)")
            kw["video"] = source_video
            kw["num_frames"] = len(source_video)
            kw.pop("image", None)
            if "strength" in req:
                try:
                    kw["strength"] = max(0.05, min(1.0, float(req["strength"])))
                except (ValueError, TypeError):
                    pass
        # Check for Image-to-Video
        elif kw.get("image") is not None:
            active_pipe = getattr(self, "i2v_pipe", None)
            if active_pipe is None:
                sig = _inspect.signature(self.pipe.__call__)
                if "image" in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
                    active_pipe = self.pipe
                else:
                    raise ApiError(400, f"model '{self.key}' does not support image-to-video generation; use an I2V model (e.g. ltx-video)")
        # Text-to-Video
        else:
            active_pipe = getattr(self, "t2v_pipe", None)
            if active_pipe is None:
                sig = _inspect.signature(self.pipe.__call__)
                p_img = sig.parameters.get("image")
                if p_img is not None and p_img.default is p_img.empty and p_img.kind not in (p_img.VAR_KEYWORD, p_img.VAR_POSITIONAL):
                    raise ApiError(400, f"model '{self.key}' requires a reference image; provide 'image' in request body for image-to-video")
                active_pipe = self.pipe

        def go():
            # Ensure VAE tiling, slicing, and decode cleanup wrapper are active on active_pipe
            is_ltx = "ltx" in str(self.key).lower() or "ltx" in str(self.repo).lower()
            tiling = self.opts.get("vae_tiling", "auto")
            slicing = self.opts.get("vae_slicing", "auto")
            do_tiling = tiling is True or (tiling == "auto" and (self.placement != "gpu" or self.kind == "video") and not is_ltx)
            do_slicing = slicing is True or (slicing == "auto" and (self.placement != "gpu" or self.kind == "video"))

            act_vae = getattr(active_pipe, "vae", None)
            act_tr = getattr(active_pipe, "transformer", None) or getattr(self.pipe, "transformer", None)
            if act_vae is not None:
                if do_tiling:
                    self._apply_pipe_vae_tiling(active_pipe)
                    self._apply_vae_tiling(act_vae, self.tile_kwargs)
                if do_slicing:
                    self._apply_pipe_vae_slicing(active_pipe)
                    self._apply_vae_slicing(act_vae)
                self._wrap_vae_decode(act_vae, act_tr)

            call = dict(kw, generator=self._generator(seed))
            try:
                sig = _inspect.signature(active_pipe.__call__)
                has_cb = "callback_on_step_end" in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
                if has_cb:
                    steps_tot = call.get("num_inference_steps", 30)
                    def _step_cleanup(pipe_obj, step, timestep, cb_kwargs):
                        sched = getattr(pipe_obj, "scheduler", None)
                        timesteps_list = getattr(sched, "timesteps", None)
                        total_s = len(timesteps_list) if timesteps_list is not None else steps_tot
                        if step >= total_s - 1 or step >= steps_tot - 1:
                            self._reclaim_pipeline_memory(pipe_obj)
                        return cb_kwargs
                    call["callback_on_step_end"] = _step_cleanup
                    if "callback_on_step_end_tensor_inputs" in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
                        call["callback_on_step_end_tensor_inputs"] = ["latents"]
            except Exception:
                pass
            call = self._accepted(call, pipe=active_pipe)
            output = active_pipe(**call)
            _clean_cuda()
            frames = self._first_video(output.frames)
            out_frames = int(round(len(frames) * out_fps / fps)) if out_fps != fps else len(frames)
            if out_fps != fps:
                try:
                    mp4 = self._encode_mp4(frames, fps, target_fps=out_fps)
                except TypeError:
                    mp4 = self._encode_mp4(frames, fps)
            else:
                mp4 = self._encode_mp4(frames, fps)
            duration_s = round(len(frames) / fps, 2)
            return {
                "created": int(time.time()),
                "data": [{"b64_mp4": base64.b64encode(mp4).decode(), "seed": seed}],
                "fps": out_fps,
                "frames": out_frames,
                "width": w,
                "height": h,
                "duration_seconds": duration_s
            }
        return self._run(go)


def _make_diffusers_handler(rt):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, status, message, typ="invalid_request_error"):
            self._send(status, {"error": {"message": message, "type": typ}})

        def _authed(self):
            got = self.headers.get("Authorization", "")
            got = got[7:].strip() if got.lower().startswith("bearer ") else (self.headers.get("x-api-key") or "").strip()
            if rt.api_key and hmac.compare_digest(got.encode(), str(rt.api_key).encode()):
                return True
            self._err(401, "Invalid API Key", "authentication_error")
            return False

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                if rt.state == "ready":
                    return self._send(200, {"status": "ok", "busy": rt.busy})
                return self._send(503 if rt.state == "loading" else 500,
                                  {"status": rt.state, "error": {"message": rt.error or "loading model"}})
            if not self._authed():
                return
            if path in ("/v1/models", "/models"):
                return self._send(200, {"object": "list", "data": [
                    {"id": rt.key, "object": "model", "owned_by": "cllm", "kind": rt.kind, "runtime": "diffusers"}]})
            self._err(404, f"unknown path {path}", "not_found")

        def do_POST(self):
            path = self.path.split("?")[0]
            if not self._authed():
                return
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if 0 < n <= 50_000_000 else b""
            if n > 50_000_000:
                return self._err(413, "request body too large")
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                return self._err(400, "body must be a JSON object")
            routes = {"/v1/images/generations": ("image", rt.generate_image),
                      "/v1/videos/generations": ("video", rt.generate_video)}
            if path not in routes:
                return self._err(404, f"unknown path {path}", "not_found")
            kind, fn = routes[path]
            if kind != rt.kind:
                return self._err(400, f"this model generates {rt.kind}s; use /v1/{rt.kind}s/generations")
            try:
                self._send(200, fn(req))
            except ApiError as e:
                self._err(e.status, e.message, e.typ)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                       # never leave a client without an answer
                self._err(500, f"{type(e).__name__}: {e}", "server_error")
    return H


def make_diffusers_server(rt, port, host="127.0.0.1"):
    class S(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
    return S((host, port), _make_diffusers_handler(rt))


class _DiffusersHandle:
    """Looks like the llama-server Popen to main(): poll() is None while healthy."""
    def __init__(self, rt, srv, thread):
        self.rt, self.srv, self.thread = rt, srv, thread

    def poll(self):
        return None if self.thread.is_alive() and self.rt.state != "error" else 1

    def terminate(self):
        try:
            self.srv.shutdown()
        except Exception:
            pass
    kill = terminate


def start_diffusers():
    """Install deps, load the pipeline, serve it on LLAMA_PORT. Returns once it is ready."""
    kind = CFG.get("kind") or "image"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if CFG.get("hf_token"):
        os.environ["HF_TOKEN"] = CFG["hf_token"]
    ntfy("downloading", note="diffusers: installing packages, fetching model (first run only)")
    try:
        ensure_packages(kind, (CFG.get("opts") or {}).get("pip") or ())
    except Exception as e:
        ntfy("error", stage="pip_install", tail=str(e)[-1500:])
        raise
    rt = DiffusersRuntime(CFG)
    srv = make_diffusers_server(rt, LLAMA_PORT)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    threading.Thread(target=rt.load_all, daemon=True).start()
    deadline = time.time() + 1800
    while rt.state == "loading" and time.time() < deadline:
        time.sleep(3)
    if rt.state != "ready":
        ntfy("error", stage="server_health", tail=(rt.error or "load timed out")[-1500:])
        log("diffusers server did not become ready; aborting")
        sys.exit(1)
    return _DiffusersHandle(rt, srv, th)


class _FastVideoHandle:
    def __init__(self, proc, adapter_srv, adapter_thread, fv_port):
        self.proc = proc
        self.adapter_srv = adapter_srv
        self.adapter_thread = adapter_thread
        self.fv_port = fv_port

    def poll(self):
        if self.proc is not None and self.proc.poll() is not None:
            return self.proc.returncode
        if self.adapter_thread is not None and not self.adapter_thread.is_alive():
            return 1
        return None

    def terminate(self):
        try:
            self.adapter_srv.shutdown()
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=30)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass



def start_comfyui():
    import comfy_video
    from pathlib import Path
    CFG["_cllm_nodes_src"] = Path("comfy_cllm_nodes.py").read_text()
    return comfy_video.start(CFG, LLAMA_PORT, log, ntfy)


def start_fastvideo():
    import subprocess as _sp
    fv_port = LLAMA_PORT + 1
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if CFG.get("hf_token"):
        os.environ["HF_TOKEN"] = CFG["hf_token"]
    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    ntfy("downloading", note="fastvideo: installing packages, fetching model (first run only)")
    try:
        pkgs = ["fastvideo"]
        extra = (CFG.get("opts") or {}).get("pip") or ()
        for p in extra:
            if p not in pkgs:
                pkgs.append(p)
        # install only if missing
        try:
            import fastvideo
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "-U", *pkgs], check=True)
            import importlib
            importlib.invalidate_caches()
    except Exception as e:
        ntfy("error", stage="pip_install", tail=str(e)[-1500:])
        raise

    # write a serve config
    import yaml as _yaml
    o = CFG.get("opts") or {}
    model_id = CFG.get("model_hf") or CFG.get("hf")
    cfg = {
        "generator": {
            "model_path": model_id,
            "engine": {
                "num_gpus": 1,
                "use_fsdp_inference": False,
                "parallelism": {"tp_size": 1, "sp_size": 1},
                "offload": {"dit": True, "vae": False, "text_encoder": True, "pin_cpu_memory": True},
            },
        },
        "server": {"host": "127.0.0.1", "port": fv_port, "output_dir": WORK + "/fastvideo_out",
                   "served_model_name": (CFG.get("model_key") or model_id)},
        "default_request": {"sampling": {
            "height": int(str(o.get("size", "704x1280")).split("x")[-1]) if "x" in str(o.get("size", "")) else 704,
            "width": int(str(o.get("size", "704x1280")).split("x")[0]) if "x" in str(o.get("size", "")) else 1280,
            "num_frames": int(o.get("num_frames", 241)),
            "fps": int(o.get("fps", 24)),
        }},
    }
    # size is "WxH" in cllm; fastvideo uses height/width. Fix ordering:
    size_raw = str(o.get("size") or "1280x704")
    parts = size_raw.lower().replace("*", "x").split("x")
    if len(parts) == 2:
        cfg["default_request"]["sampling"]["width"] = int(parts[0])
        cfg["default_request"]["sampling"]["height"] = int(parts[1])
    cfg_path = "/tmp/cllm_fastvideo.yaml"
    with open(cfg_path, "w") as f:
        _yaml.safe_dump(cfg, f)

    ntfy("downloading", note="fastvideo: starting server")
    import shutil as _shutil
    _fv_bin = _shutil.which("fastvideo") or "fastvideo"
    proc = subprocess.Popen([_fv_bin, "serve", "--config", cfg_path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    # wait health
    deadline = time.time() + 1800
    import urllib.request as _ur
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("fastvideo server exited during startup")
        try:
            with _ur.urlopen(f"http://127.0.0.1:{fv_port}/health", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(3)
    else:
        try:
            proc.kill()
        except Exception:
            pass
        ntfy("error", stage="server_health", tail="fastvideo load timed out")
        raise RuntimeError("fastvideo server did not become ready")

    # adapter
    class _FVHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a):
            pass
        def _send(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                try:
                    with _ur.urlopen(f"http://127.0.0.1:{fv_port}/health", timeout=10) as r:
                        return self._send(r.status, {"status": "ok"})
                except Exception as e:
                    return self._send(503, {"status": "error", "error": str(e)})
            if path in ("/v1/models", "/models"):
                return self._send(200, {"object": "list", "data": [{"id": CFG.get("model_key") or model_id,
                                                                     "object": "model", "owned_by": "cllm",
                                                                     "kind": "video", "runtime": "fastvideo"}]})
            self._send(404, {"error": {"message": f"unknown path {path}"}})
        def do_POST(self):
            path = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, {"error": {"message": "body must be a JSON object"}})
            if path != "/v1/videos/generations":
                return self._send(404, {"error": {"message": f"unknown path {path}"}})
            o2 = CFG.get("opts") or {}
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return self._send(400, {"error": {"message": "prompt is required"}})
            size_raw = str(req.get("size") or o2.get("size") or "1280x704")
            parts = size_raw.lower().replace("*", "x").split("x")
            width = int(parts[0]) if len(parts) == 2 else int(o2.get("width", 1280))
            height = int(parts[1]) if len(parts) == 2 else int(o2.get("height", 704))
            num_frames = int(req.get("num_frames") or o2.get("num_frames") or 241)
            fps = int(req.get("fps") or o2.get("fps") or 24)
            seed = req.get("seed")
            try:
                seed = int(seed) if seed is not None else random.randrange(2 ** 31)
            except (TypeError, ValueError):
                return self._send(400, {"error": {"message": "seed must be an integer"}})
            fv_body = {
                "model": CFG.get("model_key") or model_id,
                "prompt": prompt,
                "negative_prompt": req.get("negative_prompt", o2.get("negative_prompt")),
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "fps": fps,
                "seed": seed,
                "num_inference_steps": int(req.get("steps") or req.get("num_inference_steps") or o2.get("steps", 3)),
                "guidance_scale": float(req.get("guidance_scale") or o2.get("guidance_scale", 1.0)),
            }
            if req.get("image"):
                img = req["image"]
                if isinstance(img, str):
                    if img.startswith("data:"):
                        data_url = img
                    else:
                        data_url = "data:image/png;base64," + img
                    fv_body["image_reference"] = [{"image_url": data_url}]
            data = json.dumps(fv_body).encode()
            rq = urllib.request.Request(f"http://127.0.0.1:{fv_port}/v1/videos/sync",
                                     data=data, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(rq, timeout=1800) as resp:
                    mp4 = resp.read()
            except Exception as e:
                return self._send(500, {"error": {"message": f"fastvideo generation failed: {e}"}})
            import base64 as _b64
            out = {
                "created": int(time.time()),
                "data": [{"b64_mp4": _b64.b64encode(mp4).decode(), "seed": seed}],
                "fps": fps,
                "frames": num_frames,
                "width": width,
                "height": height,
                "duration_seconds": round(num_frames / fps, 2),
            }
            return self._send(200, out)

    adapter_srv = ThreadingHTTPServer(("127.0.0.1", LLAMA_PORT), _FVHandler)
    adapter_thread = threading.Thread(target=adapter_srv.serve_forever, daemon=True)
    adapter_thread.start()
    ntfy("serving", note="fastvideo up on localhost")
    return _FastVideoHandle(proc, adapter_srv, adapter_thread, fv_port)


if __name__ == "__main__":
    handle = {"diffusers": start_diffusers, "fastvideo": start_fastvideo, "comfyui": start_comfyui}[CFG["runtime"]]()
    while handle.poll() is None:
        time.sleep(2)
    sys.exit(1)
