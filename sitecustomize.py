"""Live monkey-patch for Inkling-2-Mini + DSpark on NVIDIA H200 (sm_90a).

Stacks two clean, modular, toggleable optimization phases:
1. dspark_fp8_host_wire (ARSTUDIO_ENABLE_DSPARK_FP8_HOST_WIRE=1):
   DSpark drafter-only FP8 quantization (MLP, lm_head, Markov head) + fused
   add-RMSNorm-FP8, SiLU-mul-FP8, Markov gate-FP8, and softcap-argmax kernels.
2. moe_humming_clean_win (ARSTUDIO_ENABLE_MOE_HUMMING_CLEAN_WIN=1):
   Bitwise-exact (max_abs_diff == 0.0) H200 Humming MMA tile schedules for both
   NVFP4 (44/48 passes) and MXFP8 (4/48 passes) Inkling-2 MoE experts, plus
   bitwise-exact sm_90a interleaved SwiGLU for rows >= 256 (M >= 32).
   Leaves stock router/select/moe_align_block_size/combine completely untouched.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
from typing import Any


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


# =============================================================================
# Phase 1: dspark_fp8_host_wire (Incumbent Wave 3 Win)
# =============================================================================
_DSPARK_ENABLED = _env_flag("ARSTUDIO_ENABLE_DSPARK_FP8_HOST_WIRE", "1") and _env_flag(
    "ARSTUDIO_ENABLE_DSPARK_FP8_HOST", "1"
)
_FP8_MLP = _env_flag("ARSTUDIO_DSPARK_FP8_MLP", "1")
_FP8_LM_HEAD = _env_flag("ARSTUDIO_DSPARK_FP8_LM_HEAD", "1")
_FP8_MARKOV = _env_flag("ARSTUDIO_DSPARK_FP8_MARKOV", "1")
_FUSED_ARGMAX = _env_flag("ARSTUDIO_DSPARK_FUSED_ARGMAX", "1")
_FAST_ACCUM = _env_flag("ARSTUDIO_DSPARK_FAST_ACCUM", "1")

_DSPARK_EXT_CACHE: Any = None
_DSPARK_EXT_TRIED = False

# =============================================================================
# Phase 2: moe_humming_clean_win (Wave 4 Clean MoE Humming Win)
# =============================================================================
_MOE_ENABLED = _env_flag("ARSTUDIO_ENABLE_MOE_HUMMING_CLEAN_WIN", "1")
_MOE_SWIGLU = _env_flag("ARSTUDIO_MOE_HUMMING_SWIGLU", "1")
_MOE_MXFP8_TILES = _env_flag("ARSTUDIO_MOE_HUMMING_MXFP8_TILES", "1")

_MOE_EXT_CACHE: Any = None
_MOE_EXT_TRIED = False

_PATCHED_MODULES: set[str] = set()


def _ensure_ws_on_path() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)


def _get_dspark_ext() -> Any:
    global _DSPARK_EXT_CACHE, _DSPARK_EXT_TRIED
    if _DSPARK_EXT_TRIED:
        return _DSPARK_EXT_CACHE
    _DSPARK_EXT_TRIED = True
    _ensure_ws_on_path()
    try:
        import _dspark_fp8_ext  # type: ignore

        _DSPARK_EXT_CACHE = _dspark_fp8_ext
    except Exception as exc:
        print(
            f"[arstudio-live-patch] dspark_fp8_host_wire WARNING: failed to import _dspark_fp8_ext: {exc}",
            file=sys.stderr,
            flush=True,
        )
        _DSPARK_EXT_CACHE = None
    return _DSPARK_EXT_CACHE


def _get_moe_ext() -> Any:
    global _MOE_EXT_CACHE, _MOE_EXT_TRIED
    if _MOE_EXT_TRIED:
        return _MOE_EXT_CACHE
    _MOE_EXT_TRIED = True
    _ensure_ws_on_path()
    try:
        import _moe_humming_ext  # type: ignore

        _MOE_EXT_CACHE = _moe_humming_ext
    except Exception as exc:
        print(
            f"[arstudio-live-patch] moe_humming_clean_win WARNING: failed to import _moe_humming_ext: {exc}",
            file=sys.stderr,
            flush=True,
        )
        _MOE_EXT_CACHE = None
    return _MOE_EXT_CACHE


def _quantize_weight_fp8(
    weight: Any,
    existing_w_t: Any = None,
    existing_scale: Any = None,
) -> tuple[Any, Any]:
    """Quantize a [N, K] bf16 weight to per-tensor E4M3 FP8.

    Returns (w_fp8_t [K, N] column-major, scale [1] fp32).
    If existing tensors are provided, updates them IN PLACE so captured CUDA
    graphs keep pointing at valid addresses.
    """
    import torch

    with torch.no_grad():
        N, K = weight.shape
        chunk = 16384
        amax = torch.zeros((), dtype=torch.float32, device=weight.device)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            amax = torch.maximum(amax, weight[s:e].abs().amax().float())
        scale_val = (amax.clamp(min=1e-12) / 448.0).reshape(1)
        inv_scale = 1.0 / scale_val

        if existing_w_t is not None and existing_scale is not None:
            w_fp8 = existing_w_t.t()
            existing_scale.copy_(scale_val)
            scale_buf = existing_scale
        else:
            w_fp8 = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=weight.device)
            scale_buf = scale_val.contiguous()

        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            w_fp8[s:e].copy_(
                (weight[s:e].float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
        return w_fp8.t(), scale_buf


def _scaled_mm_bf16(
    x_fp8: Any,
    w_fp8_t: Any,
    scale_a: Any,
    scale_b: Any,
    bias: Any = None,
) -> Any:
    import torch

    if bias is not None:
        return torch._scaled_mm(
            x_fp8,
            w_fp8_t,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=_FAST_ACCUM,
        )
    return torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.bfloat16,
        use_fast_accum=_FAST_ACCUM,
    )


def _quant_act_fp8(x: Any, ext: Any) -> tuple[Any, Any]:
    """Dynamic per-tensor FP8 quantization for bf16 2D activation [M, K]."""
    import torch

    if not x.is_contiguous():
        x = x.contiguous()
    if ext is not None and x.dtype == torch.bfloat16 and x.numel() % 8 == 0 and x.numel() <= 1048576:
        return ext.fast_dynamic_fp8_quant(x)
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = (amax / 448.0).reshape(1)
    x_fp8 = (x.float() * (1.0 / scale)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_fp8, scale


def _patch_dspark_module(mod: Any) -> None:
    if not _DSPARK_ENABLED or mod.__name__ in _PATCHED_MODULES:
        return
    ext = _get_dspark_ext()
    if ext is None:
        return

    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size

    Inkling2DraftMLP = mod.Inkling2DraftMLP
    Inkling2DraftLayer = mod.Inkling2DraftLayer
    Inkling2MarkovHead = mod.Inkling2MarkovHead
    Inkling2DSparkModel = mod.Inkling2DSparkModel

    orig_refresh = Inkling2DSparkModel.refresh_derived_weights
    orig_mlp_forward = Inkling2DraftMLP.forward
    orig_layer_forward = Inkling2DraftLayer.forward
    orig_compute_base_logits = Inkling2DSparkModel.compute_base_logits
    orig_markov_step = Inkling2MarkovHead.step
    orig_markov_argmax = Inkling2DSparkModel.markov_argmax

    max_fused_m = int(getattr(ext, "MAX_FUSED_M", 64))

    def _can_fp8_linear(weight: torch.Tensor) -> bool:
        return (
            weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.dim() == 2
            and (weight.shape[0] % 16 == 0)
            and (weight.shape[1] % 16 == 0)
        )

    @torch.no_grad()
    def patched_refresh_derived_weights(self) -> None:
        orig_refresh(self)
        if _FP8_MLP:
            for layer in self.model.layers:
                mlp = layer.mlp
                for attr in ("gate_up_proj", "down_proj"):
                    proj = getattr(mlp, attr)
                    if _can_fp8_linear(proj.weight):
                        wt, sc = _quantize_weight_fp8(
                            proj.weight,
                            getattr(proj, "_fp8_w_t", None),
                            getattr(proj, "_fp8_scale", None),
                        )
                        proj._fp8_w_t = wt
                        proj._fp8_scale = sc

        if _FP8_LM_HEAD and self.lm_head is not None and _can_fp8_linear(self.lm_head.weight):
            wt, sc = _quantize_weight_fp8(
                self.lm_head.weight,
                getattr(self, "_fp8_lm_head_w_t", None),
                getattr(self, "_fp8_lm_head_scale", None),
            )
            self._fp8_lm_head_w_t = wt
            self._fp8_lm_head_scale = sc

        head = self.model.markov_head
        if _FP8_MARKOV and head.fold_weight is not None and _can_fp8_linear(head.fold_weight):
            wt, sc = _quantize_weight_fp8(
                head.fold_weight,
                getattr(head, "_fp8_fold_w_t", None),
                getattr(head, "_fp8_fold_scale", None),
            )
            head._fp8_fold_w_t = wt
            head._fp8_fold_scale = sc

    def patched_mlp_forward(self, x: Any) -> torch.Tensor:
        gu_wt = getattr(self.gate_up_proj, "_fp8_w_t", None)
        if not (_FP8_MLP and gu_wt is not None):
            if isinstance(x, tuple):
                raise RuntimeError("Unexpected FP8 tuple without FP8 gate_up_proj")
            return orig_mlp_forward(self, x)

        if isinstance(x, tuple):
            x_fp8, s_x = x
        else:
            x_fp8, s_x = _quant_act_fp8(x, ext)

        gate_up = _scaled_mm_bf16(x_fp8, gu_wt, s_x, self.gate_up_proj._fp8_scale)
        M = gate_up.shape[0]
        dn_wt = getattr(self.down_proj, "_fp8_w_t", None)
        if (
            dn_wt is not None
            and M >= 64
            and M <= max_fused_m
            and gate_up.stride(1) == 1
            and (gate_up.shape[1] % 16 == 0)
        ):
            act_fp8, s_act = ext.fused_silu_mul_fp8(gate_up)
            return _scaled_mm_bf16(act_fp8, dn_wt, s_act, self.down_proj._fp8_scale)
        return mod.linear(mod.silu_and_mul(gate_up), self.down_proj.weight)

    def patched_layer_forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x = mod.all_reduce_add_rmsnorm(x, residual, self.input_layernorm)
        x = self.self_attn(positions, x, cos_sin_cache)

        M = x.shape[0]
        if (
            _FP8_MLP
            and get_tensor_model_parallel_world_size() == 1
            and M > 0
            and M <= max_fused_m
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and residual.is_contiguous()
            and (x.shape[1] % 8 == 0)
            and getattr(self.mlp.gate_up_proj, "_fp8_w_t", None) is not None
        ):
            mlp_in: Any = ext.fused_add_rmsnorm_fp8(
                x,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
            )
            return self.mlp(mlp_in), residual

        x = mod.all_reduce_add_rmsnorm(x, residual, self.post_attention_layernorm)
        return self.mlp(x), residual

    def patched_compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        wt = getattr(self, "_fp8_lm_head_w_t", None)
        if not (_FP8_LM_HEAD and wt is not None and hidden_states.shape[0] > 0):
            return orig_compute_base_logits(self, hidden_states)
        h_fp8, s_h = _quant_act_fp8(hidden_states, ext)
        return _scaled_mm_bf16(h_fp8, wt, s_h, self._fp8_lm_head_scale)

    def patched_markov_step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wt = getattr(self, "_fp8_fold_w_t", None)
        if not (_FP8_MARKOV and wt is not None and state.shape[0] > 0):
            return orig_markov_step(self, state, prev_tokens, context)
        inputs = torch.cat([state, self.markov_w1(prev_tokens)], dim=-1)
        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)
        new_state, latent_fp8, s_lat = ext.fused_markov_gate_fp8(
            raw.contiguous(), state.contiguous()
        )
        bias_out = _scaled_mm_bf16(
            latent_fp8, wt, s_lat, self._fp8_fold_scale, bias=self.fold_bias
        )
        return new_state, bias_out

    def patched_markov_argmax(
        self, base_logits: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        if (
            _FUSED_ARGMAX
            and get_tensor_model_parallel_world_size() == 1
            and base_logits.is_cuda
            and base_logits.dtype == torch.bfloat16
            and bias.dtype == torch.bfloat16
            and base_logits.stride(1) == 1
            and bias.stride(1) == 1
            and base_logits.shape[0] > 0
        ):
            return ext.fused_add_softcap_argmax(
                base_logits,
                bias,
                float(self.config.final_logit_softcapping),
                int(self.config.vocab_size),
            )
        return orig_markov_argmax(self, base_logits, bias)

    Inkling2DSparkModel.refresh_derived_weights = patched_refresh_derived_weights
    Inkling2DraftMLP.forward = patched_mlp_forward
    Inkling2DraftLayer.forward = patched_layer_forward
    Inkling2DSparkModel.compute_base_logits = patched_compute_base_logits
    Inkling2MarkovHead.step = patched_markov_step
    Inkling2DSparkModel.markov_argmax = patched_markov_argmax

    _PATCHED_MODULES.add(mod.__name__)
    print(
        "[arstudio-live-patch] dspark_fp8_host_wire patched vllm.models.inkling2.nvidia.dspark "
        f"(fp8_mlp={int(_FP8_MLP)}, fp8_lm_head={int(_FP8_LM_HEAD)}, "
        f"fp8_markov={int(_FP8_MARKOV)}, fused_argmax={int(_FUSED_ARGMAX)}, "
        f"fast_accum={int(_FAST_ACCUM)}, max_fused_m={max_fused_m})",
        file=sys.stderr,
        flush=True,
    )


# =============================================================================
# Phase 2 Implementation: H200 Bitwise-Exact Humming NVFP4/MXFP8 Tiles + SwiGLU
# =============================================================================
def _make_mma_cfg(
    bm: int, bn: int, bk: int, wm: int, wn: int, wk: int, stages: int, ctas: int
) -> dict[str, Any]:
    return {
        "block_shape": [bm, bn, bk],
        "warp_shape": [wm, wn, wk],
        "use_stream_k": False,
        "use_f16_accum": False,
        "num_stages": stages,
        "num_ctas_per_sm": ctas,
        "mma_type": "mma",
        "use_tma_a": False,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
    }


def _build_h200_nvfp4_tuning(name: str, orig_tuning: list) -> list:
    """Bitwise-exact (d == 0.0) H200 NVFP4 schedule for Inkling-2 MoE (E=128, H=2304, I=1152).

    Preserves exact K-reduction tree:
      - rows <= 1280: BK=128, WK=64 (2 warp-K slices, matching stock default -> d=0.0000)
      - 1280 < rows <= 2496: BK=128, WK=128 (1 warp-K slice, matching stock BK=64,WK=64 -> d=0.0000)
    Identical block_m between w13 and w2 at every row count so moe_align_block_size runs once.
    """
    if name == "w13":
        overrides = [
            # T=1..2 (rows <= 16): +24.9% at T=1, +32.5% at T=2, d=0.0000
            [0, 16, _make_mma_cfg(8, 64, 128, 8, 32, 64, 4, 4)],
            # T=3..48 (16 < rows <= 384, covers C=1 T=8 & C=4 T=32): +8.2..28.3% at T=8, +12.3..23.2% at T=32
            [16, 384, _make_mma_cfg(8, 64, 128, 8, 32, 64, 5, 6)],
            # T=49..80 (384 < rows <= 640, covers T=64): +12.9% at T=64, d=0.0000
            [384, 640, _make_mma_cfg(16, 128, 128, 16, 32, 64, 4, 4)],
            # T=81..160 (640 < rows <= 1280, covers T=96, C=16 T=128, T=160): +23.6% at T=96, +5.4..7.5% at T=128, +8.7% at T=160
            [640, 1280, _make_mma_cfg(16, 64, 128, 16, 32, 64, 4, 6)],
            # T=161..312 (1280 < rows <= 2496, covers T=256 rows=2048): +2.8%, d=0.0000
            [1280, 2496, _make_mma_cfg(16, 128, 128, 16, 32, 128, 4, 4)],
        ]
    else:
        # w2 (2304 x 1152)
        overrides = [
            # T=1..2 (rows <= 16): +23.5% at T=1, +34.3% at T=2, d=0.0000
            [0, 16, _make_mma_cfg(8, 64, 128, 8, 32, 64, 4, 4)],
            # T=3..48 (16 < rows <= 384, covers C=1 T=8 & C=4 T=32): +12.1..28.8% at T=8, +13.0..23.8% at T=32
            [16, 384, _make_mma_cfg(8, 64, 128, 8, 32, 64, 5, 6)],
            # T=49..160 (384 < rows <= 1280, covers T=64..160): +16.9..27.8% at T=64..96, +6.5..8.5% at T=128
            [384, 1280, _make_mma_cfg(16, 256, 128, 16, 64, 64, 4, 2)],
            # T=161..312 (1280 < rows <= 2496, covers T=256 rows=2048): +5.5%, d=0.0000
            [1280, 2496, _make_mma_cfg(16, 128, 128, 16, 32, 128, 4, 4)],
        ]

    tail = []
    for lower, upper, cfg in orig_tuning:
        if upper <= 2496:
            continue
        new_lower = max(lower, 2496)
        new_cfg = dict(cfg)
        new_cfg["use_stream_k"] = False
        tail.append([new_lower, upper, new_cfg])
    return overrides + tail


def _build_h200_mxfp8_tuning(orig_tuning: list) -> list:
    """Bitwise-exact (d == 0.0) H200 MXFP8 schedule for layers 20..23 (eliminates slow 8x256x64).

    Matches stock K-reduction order:
      - rows <= 8: BK=128, WK=64 (d=0.0000, +22.4% w13 / +23.3% w2)
      - 8 < rows <= 1280: BK=64, WK=64 (d=0.0000, +3..16.6% across T=8..128)
    Identical block_m between w13 and w2 at every row count.
    """
    overrides = [
        # T=1 (rows <= 8): +22.4% w13 / +23.3% w2, d=0.0000
        [0, 8, _make_mma_cfg(8, 64, 128, 8, 32, 64, 4, 6)],
        # T=2..24 (8 < rows <= 192, covers C=1 T=8): +4.8..14.5% w13 / +2.9..14.9% w2, d=0.0000
        [8, 192, _make_mma_cfg(8, 64, 64, 8, 32, 64, 4, 8)],
        # T=25..48 (192 < rows <= 384, covers C=4 T=32): +9.9% w13 / +11.7% w2 skewed, d=0.0000
        [192, 384, _make_mma_cfg(8, 128, 64, 8, 32, 64, 4, 6)],
        # T=49..160 (384 < rows <= 1280, covers T=64 & C=16 T=128): +6.6..10.5% w13 / +6.9..10.9% w2, d=0.0000
        [384, 1280, _make_mma_cfg(16, 128, 64, 16, 32, 64, 4, 4)],
    ]
    tail = []
    for lower, upper, cfg in orig_tuning:
        if upper <= 1280:
            continue
        new_lower = max(lower, 1280)
        new_cfg = dict(cfg)
        new_cfg["use_stream_k"] = False
        tail.append([new_lower, upper, new_cfg])
    return overrides + tail


def _patch_moe_sm90_module(mod: Any) -> None:
    if not _MOE_ENABLED or mod.__name__ in _PATCHED_MODULES:
        return

    import torch

    orig_init = mod.HummingExperts.__init__
    orig_swiglu = mod.swiglu

    def _patched_init(self, weights, shapes, nvfp4, input_schema=None):
        orig_init(self, weights, shapes, nvfp4, input_schema=input_schema)
        if (
            input_schema is None
            and self.num_experts == 128
            and tuple(shapes) == ((2304, 2304), (2304, 1152))
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(self.locks.device)[0] == 9
        ):
            if nvfp4:
                for name in ("w13", "w2"):
                    tuning = _build_h200_nvfp4_tuning(name, self.tunings[name])
                    self.tunings[name] = tuning
                    self.tuning_strs[name] = json.dumps(tuning)
                self._arstudio_h200_tuned = "nvfp4"
            elif _MOE_MXFP8_TILES:
                for name in ("w13", "w2"):
                    tuning = _build_h200_mxfp8_tuning(self.tunings[name])
                    self.tunings[name] = tuning
                    self.tuning_strs[name] = json.dumps(tuning)
                self._arstudio_h200_tuned = "mxfp8"
            else:
                self._arstudio_h200_tuned = None
        else:
            self._arstudio_h200_tuned = None

    def _patched_swiglu(gate_up, weights, src2dst, gate_cap, up_cap):
        if (
            _MOE_SWIGLU
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and gate_up.shape[1] == 2304
            and gate_up.shape[0] >= 256
        ):
            ext = _get_moe_ext()
            if ext is not None:
                out = torch.empty(
                    (gate_up.shape[0], 1152), dtype=torch.bfloat16, device=gate_up.device
                )
                ext.swiglu_interleaved_sm90(
                    gate_up, weights, src2dst, out, float(gate_cap), float(up_cap)
                )
                return out
        return orig_swiglu(gate_up, weights, src2dst, gate_cap, up_cap)

    mod.HummingExperts.__init__ = _patched_init
    mod.swiglu = _patched_swiglu

    _PATCHED_MODULES.add(mod.__name__)
    print(
        "[arstudio-live-patch] moe_humming_clean_win patched vllm.models.inkling2.nvidia.ops.moe_sm90 "
        f"(nvfp4_tiles=1, mxfp8_tiles={int(_MOE_MXFP8_TILES)}, swiglu_sm90_min_rows=256, swiglu={int(_MOE_SWIGLU)})",
        file=sys.stderr,
        flush=True,
    )


# =============================================================================
# Unified MetaPath Import Hook Dispatcher
# =============================================================================
_TARGET_MODS: dict[str, Any] = {}
if _DSPARK_ENABLED:
    _TARGET_MODS["vllm.models.inkling2.nvidia.dspark"] = _patch_dspark_module
if _MOE_ENABLED:
    _TARGET_MODS["vllm.models.inkling2.nvidia.ops.moe_sm90"] = _patch_moe_sm90_module


class _ArStudioLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str) -> None:
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        patcher = _TARGET_MODS.get(self._fullname)
        if patcher is not None:
            patcher(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class _ArStudioMetaPathFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if self._in_find or fullname not in _TARGET_MODS:
            return None
        self._in_find = True
        try:
            spec = importlib.util.find_spec(fullname)
            if spec is not None and spec.loader is not None:
                spec.loader = _ArStudioLoader(spec.loader, fullname)
            return spec
        finally:
            self._in_find = False


def _install_hooks() -> None:
    if not _TARGET_MODS:
        return
    if not any(isinstance(f, _ArStudioMetaPathFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ArStudioMetaPathFinder())
    for name, patcher in _TARGET_MODS.items():
        if name in sys.modules:
            patcher(sys.modules[name])
    if _DSPARK_ENABLED:
        print("[arstudio-live-patch] dspark_fp8_host_wire active", file=sys.stderr, flush=True)
    if _MOE_ENABLED:
        print("[arstudio-live-patch] moe_humming_clean_win active", file=sys.stderr, flush=True)


_install_hooks()


# =============================================================================
# Phase 3: dense_gemm_exact_cherryp (Wave 9 Exact SM90a Dense GEMM + FP8 LM-Head)
# =============================================================================
def _install_dense_gemm_exact_cherryp_hook() -> None:
    if not _env_flag("ARSTUDIO_ENABLE_DENSE_GEMM_EXACT_CHERRYP", "1"):
        return
    _ensure_ws_on_path()
    try:
        import dense_gemm_lmhead_wire  # type: ignore

        dense_gemm_lmhead_wire.register_targets(_TARGET_MODS)
    except Exception as exc:
        print(
            f"[arstudio-live-patch] dense_gemm_exact_cherryp WARNING: failed to load wire: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return
    if not any(isinstance(f, _ArStudioMetaPathFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _ArStudioMetaPathFinder())
    for name, patcher in list(_TARGET_MODS.items()):
        if name in sys.modules:
            patcher(sys.modules[name])
    print(
        "[arstudio-live-patch] dense_gemm_exact_cherryp active",
        file=sys.stderr,
        flush=True,
    )


_install_dense_gemm_exact_cherryp_hook()
