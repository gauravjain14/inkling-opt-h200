# inkling-opt

Drop-in `sm_90a` CUDA kernel & H200 MoE tile optimizations for serving **`thinkingmachines/Inkling-2-Mini`** + **`intuit/Inkling-2-Mini-dspark` (`K=7`)** on **`1× NVIDIA H200`** with stock `vLLM` nightly — **no vLLM fork required**.

Delivers **`+14.5%` overall (`+13.6%` to `+16.2%` per suite)** over stock unmodified `vLLM + DSpark K=7` across all `824` full official MT-Bench / HumanEval / MATH-500 generations (~`813k` tokens) with identical accuracy.

---

## Verified Full-Suite Results (`1× NVIDIA H200`, `C=1` Greedy, `max_tokens=2048`)

Identical server flags, zero profiler overhead, parallel `1× H200` runs ([eval/results/comparison.json](eval/results/comparison.json)):

| Official Suite | Stock vLLM + DSpark `K=7` *(e2e / decode)* | **`inkling-opt`** *(e2e / decode)* | Gain *(e2e / decode)* | Verified Tok/Step |
|---|---:|---:|---:|---:|
| **MT-Bench (Turn 1, `80`)** | `389.6 / 395.2 tok/s` | **`452.1 / 459.0 tok/s`** | **`+16.0% / +16.2%`** | — |
| **MT-Bench (2-Turn, `160`)** | `394.6 / 406.2 tok/s` | **`447.0 / 461.2 tok/s`** | **`+13.3% / +13.6%`** | `3.36 → 3.32` |
| **HumanEval (`164`)** | `469.1 / 477.7 tok/s` | **`532.8 / 543.3 tok/s`** | **`+13.6% / +13.7%`** | `3.92 → 3.89` |
| **MATH-500 (`500`)** | `518.0 / 528.0 tok/s` | **`596.2 / 609.0 tok/s`** | **`+15.1% / +15.4%`** | `4.23 → 4.22` |
| **Combined (`824` gens)** | **`478.7 tok/s`** e2e | **`548.2 tok/s`** e2e | **`+14.5%`** | — |

- **Accuracy:** HumanEval `pass@1` `84.76% → 85.37%` (`139 → 140/164`) · MATH-500 `\boxed{}` `69.6% → 69.6%` (`348/500`).
- **Multi-concurrency (`2k` in / `256` out):** `C=4`: `501.5 → 544.9 tok/s/GPU` (`+8.7%`) · `C=16`: `1,001.2 → 1,035.6 tok/s/GPU` (`+3.4%`).

---

## Repo Layout

```text
inkling-opt/
├── build.sh                         # Parallel nvcc (-arch=sm_90a) build for 3 CUDA extensions (~45s)
├── serve.sh                         # Drop-in vLLM server launcher with PYTHONPATH hook
├── sitecustomize.py                 # MetaPath import hooks (auto-loaded by Python on startup)
├── dense_gemm_lmhead_wire.py        # Phase 3 hooks: kv_bmm, controller_down BMM, exact-argmax FP8 lm_head
├── kernels/
│   ├── dspark_fp8_kernels.cu        # Phase 1: DSpark drafter FP8 fused ops (add-RMSNorm, SiLU-mul, Markov, softcap-argmax)
│   ├── moe_humming_kernels.cu       # Phase 2: Bitwise-exact sm_90a interleaved SwiGLU (rows >= 256)
│   └── sm90_dense_gemm_kernels.cu   # Phase 3: L1-coherent __ldcg BMM + exact-argmax FP8 lm_head + GPU overflow fallback
└── eval/
    ├── full_suite_eval.py           # Reproducible 2x Modal H200 full official MT-Bench/HumanEval/MATH-500 verifier
    └── results/comparison.json      # Raw full-suite comparison metrics
```

---

## Quickstart (NVIDIA H200, CUDA 12.8+, `vLLM 0.35.0rc1.dev17+g16463f0f3`)

```bash
# 1. Compile the 3 sm_90a CUDA extensions (~45s)
bash build.sh

# 2. Launch vLLM with drop-in hooks active
bash serve.sh
```

Or inject into any existing `vllm serve` invocation by prepending this repo to `PYTHONPATH`:

```bash
PYTHONPATH="/path/to/inkling-opt:${PYTHONPATH:-}" vllm serve thinkingmachines/Inkling-2-Mini \
  --trust-remote-code --tensor-parallel-size 1 --max-model-len 16384 \
  --speculative-config '{"method":"dspark","model":"intuit/Inkling-2-Mini-dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
```

On startup, stderr confirms all 3 phases hooked cleanly:
```text
[arstudio-live-patch] dspark_fp8_host_wire patched vllm.models.inkling2.nvidia.dspark (...)
[arstudio-live-patch] moe_humming_clean_win patched vllm.models.inkling2.nvidia.ops.moe_sm90 (...)
[arstudio-live-patch] dense_gemm_exact_cherryp patched vllm.models.inkling2.nvidia.{attention,model,loop} (...)
```

---

## Feature Toggles (All Default to Enabled Unless Noted)

| Env Var | Default | Controls |
|---|---|---|
| `ARSTUDIO_ENABLE_DSPARK_FP8_HOST_WIRE` | `1` | Phase 1: DSpark drafter-only FP8 + fused ops |
| `ARSTUDIO_ENABLE_MOE_HUMMING_CLEAN_WIN` | `1` | Phase 2: Bitwise-exact H200 NVFP4/MXFP8 MoE tiles + `sm_90a` SwiGLU |
| `ARSTUDIO_ENABLE_DENSE_GEMM_EXACT_CHERRYP` | `1` | Phase 3: Exact `kv_bmm`, L1-coherent `controller_down`, exact-argmax FP8 target `lm_head` |
| `ARSTUDIO_DENSE_KV_BMM` | `1` | Bitwise-exact `q_cublas + kv_bmm` (`M <= 128`) |
| `ARSTUDIO_DENSE_LOOP_GATE_BMM` | `1` | `__ldcg` direct-LDG-to-MMA `controller_down` BMM |
| `ARSTUDIO_DENSE_LM_HEAD_EXACT_FP8` | `1` | Pure-greedy exact-argmax FP8 target `lm_head` w/ exact GPU fallback (`M <= 64`) |
| `ARSTUDIO_DENSE_LINEAR_MMA` | `0` | Disabled (regressed `wo_ud` vs cuBLAS) |
| `ARSTUDIO_DENSE_FUSED_QKV_MMA` | `0` | Disabled (replaced by bitwise-exact `kv_bmm`) |

## Reproducing the Full Official Benchmark on Modal (`2× H200`)

```bash
modal run eval/full_suite_eval.py
```

---

## Pending

- **Python / vLLM host loop (`~1.63 ms/step`):** Move the decode + DSpark verification step loop into a C++/CUDA-graph driver outside vLLM’s Python scheduler (`CompilationMode.NONE` / `update_decode_metadata=False` currently caps `C=1` SOL).
- **Per-layer micro-kernel fusion (`~1,250` launches/step):** Fuse the remaining unfused per-layer ops (`_rel_attention`, `_attn_prologue` + `convMix`, `_blend_rms_norm`, `_k_group` + `moe_align`).
- **Higher-concurrency tuning (`C >= 16`):** Current gain tapers from `+14.5%` (`C=1`) to `+8.7%` (`C=4`) and `+3.4%` (`C=16`); batch-size-specific dense GEMM and MoE tile paths for `M >= 128` are still unoptimized.
- **Packaging / upstreaming:** Convert the `sitecustomize.py` import hooks into a `pip`-installable extension or direct PR against `vllm/models/inkling2/nvidia/` (currently tested against `vLLM 0.35.0rc1.dev17+g16463f0f3`).
