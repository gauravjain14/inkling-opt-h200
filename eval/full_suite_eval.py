"""Full Official Suite Apples-to-Apples H200 Verification:
Stock Official vLLM + DSpark K=7  vs  AutoResearch Swarm (W09_B1).

Runs ALL 3 complete official upstream datasets at C=1 greedy, max_tokens=2048
matching Intuit's published 1x H200 protocol (`intuit/Inkling-2-Mini-dspark`):
  - MT-Bench  : All 80 official LMSYS questions (2 turns = 160 generations)
  - HumanEval : All 164 official OpenAI HumanEval problems (+ real pass@1 unit tests)
  - MATH-500  : All 500 official HuggingFaceH4/MATH-500 problems (+ boxed accuracy)

Runs both engines in parallel on 2x NVIDIA H200 (2/5 GPUs) with identical server
flags, identical prompts, zero profiler overhead, per-suite Prometheus accept_len
deltas, and full 824-generation exact parity comparison.
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "arstudio-full-suite-eval"
HF_CACHE_VOL_NAME = "arstudio-hf-cache"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)

# Exact same image definition as modal_eval.py so Modal hits 100% layer cache.
ENGINE_RESEARCH_IMAGE = (
    modal.Image.debian_slim(python_version="3.12.9")
    .apt_install("git", "curl", "wget", "build-essential", "cmake", "ninja-build", "pkg-config", "rustc", "cargo")
    .run_commands(
        "wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb && dpkg -i cuda-keyring_1.1-1_all.deb && rm -f cuda-keyring_1.1-1_all.deb",
        "apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 libcurand-dev-12-8 libcublas-dev-12-8 cuda-libraries-dev-12-8 && ln -sf /usr/local/cuda-12.8 /usr/local/cuda && test -f /usr/local/cuda/include/curand.h",
    )
    .pip_install("uv", "httpx", "numpy", "pybind11", "huggingface_hub>=0.28")
    .run_commands(
        "uv pip install --system --pre vllm --extra-index-url https://wheels.vllm.ai/nightly",
        "uv pip install --system 'transformers==5.24.0' 'peft>=0.15.0' 'accelerate>=1.2.0' safetensors sentencepiece einops",
        "uv pip install --system kernels openai-harmony flashinfer-cubin || uv pip install --system kernels openai-harmony || true",
        "/usr/local/cuda/bin/nvcc --version && rustc --version && g++ --version && python3 -c \"import vllm.entrypoints.openai.api_server; print('ENGINE_RESEARCH_IMAGE READY')\"",
    )
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HF_HOME": "/hf-cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "VLLM_USAGE_SOURCE": "production-docker-image",
    })
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DRAFTER_ID = "intuit/Inkling-2-Mini-dspark"

MTBENCH_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "arstudio-full-suite-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _load_official_datasets(cache_dir: Path) -> dict[str, list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official LMSYS MT-Bench (80 questions, 2 turns each)
    mt_path = cache_dir / "mt_bench_question.jsonl"
    if not mt_path.is_file() or mt_path.stat().st_size < 1000:
        mt_path.write_bytes(_download_bytes(MTBENCH_URL))
    mt_rows: list[dict[str, Any]] = []
    with open(mt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                mt_rows.append(json.loads(line))

    # 2. Official OpenAI HumanEval (164 problems)
    he_path = cache_dir / "HumanEval.jsonl.gz"
    if not he_path.is_file() or he_path.stat().st_size < 1000:
        he_path.write_bytes(_download_bytes(HUMANEVAL_URL))
    he_rows: list[dict[str, Any]] = []
    with gzip.open(he_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                he_rows.append(json.loads(line))

    # 3. Official HuggingFaceH4/MATH-500 (500 problems)
    math_path = cache_dir / "math500_test.jsonl"
    if not math_path.is_file() or math_path.stat().st_size < 1000:
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
        math_path.write_bytes(Path(dl).read_bytes())
    math_rows: list[dict[str, Any]] = []
    with open(math_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                math_rows.append(json.loads(line))

    print(
        f"[datasets] Loaded official suites: MT-Bench={len(mt_rows)} (x2 turns), "
        f"HumanEval={len(he_rows)}, MATH-500={len(math_rows)}",
        flush=True,
    )
    return {"mtbench": mt_rows, "humaneval": he_rows, "math500": math_rows}


def _scrape_spec_counters(port: int) -> dict[str, float]:
    """Read raw Prometheus spec-decode & generation counters for exact per-suite deltas."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    gauges: dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        try:
            val = float(parts[1])
        except ValueError:
            continue
        base = parts[0].split("{", 1)[0]
        gauges[base] = gauges.get(base, 0.0) + val

    return {
        "draft_tokens": sum(v for k, v in gauges.items() if k.endswith("spec_decode_num_draft_tokens_total")),
        "accepted_tokens": sum(v for k, v in gauges.items() if k.endswith("spec_decode_num_accepted_tokens_total")),
        "drafts": sum(v for k, v in gauges.items() if k.endswith("spec_decode_num_drafts_total")),
        "gen_tokens": sum(v for k, v in gauges.items() if k.endswith("generation_tokens_total")),
        "prompt_tokens": sum(v for k, v in gauges.items() if k.endswith("prompt_tokens_total")),
    }


def _counter_delta_spec(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    d_draft_tok = max(0.0, after.get("draft_tokens", 0.0) - before.get("draft_tokens", 0.0))
    d_acc_tok = max(0.0, after.get("accepted_tokens", 0.0) - before.get("accepted_tokens", 0.0))
    d_drafts = max(0.0, after.get("drafts", 0.0) - before.get("drafts", 0.0))
    return {
        "drafts": round(d_drafts, 1),
        "draft_tokens": round(d_draft_tok, 1),
        "accepted_tokens": round(d_acc_tok, 1),
        "mean_accepted_len": round(1.0 + (d_acc_tok / d_drafts), 3) if d_drafts > 0 else 1.0,
        "accept_rate_pct": round((d_acc_tok / d_draft_tok) * 100.0, 2) if d_draft_tok > 0 else 0.0,
    }


def _wait_for_server(port: int, proc: subprocess.Popen, timeout_s: int = 600) -> tuple[bool, str]:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, f"Server exited prematurely with code {proc.returncode}"
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True, "ready"
        except Exception:
            pass
        time.sleep(1.5)
    return False, f"Timed out after {timeout_s}s waiting for server"


def _strip_thought(text: str) -> str:
    # Remove any <thought>...</thought> or <think>...</think> blocks when grading final answers
    cleaned = re.sub(r"<(?:thought|think)>.*?</(?:thought|think)>", "", text, flags=re.S | re.I)
    return cleaned.strip() if cleaned.strip() else text


def _extract_python_code(text: str) -> str:
    clean = _strip_thought(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", clean, flags=re.S | re.I)
    if blocks:
        return blocks[-1]
    return clean


def _grade_humaneval(row: dict[str, Any], raw_text: str) -> bool:
    code = _extract_python_code(raw_text)
    entry = row["entry_point"]
    prompt = row["prompt"]
    test = row["test"]
    # Support both full-function code blocks and body-only completions
    if f"def {entry}" in code:
        # Prepend imports from prompt if needed
        candidate = prompt + "\n\n" + code
    else:
        candidate = prompt + code
    script = f"{candidate}\n\n{test}\n\ncheck({entry})\n"
    try:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
        return proc.returncode == 0
    except Exception:
        return False


def _extract_last_boxed(text: str) -> str | None:
    clean = _strip_thought(text)
    idx = clean.rfind("\\boxed{")
    if idx == -1:
        idx = clean.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth = 1
    i = start
    while i < len(clean) and depth > 0:
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return clean[start : i - 1].strip()
    return None


def _norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def _grade_math500(gold: str, raw_text: str) -> bool:
    pred = _extract_last_boxed(raw_text)
    if pred is None:
        return False
    return _norm_math(pred) == _norm_math(str(gold))


def _summarize_rows(rows: list[dict[str, Any]], spec_delta: dict[str, float]) -> dict[str, Any]:
    import numpy as np

    ok = [r for r in rows if r.get("ok")]
    tot_out = sum(int(r["output_tokens"]) for r in ok)
    tot_gen_tokens = sum(max(int(r["output_tokens"]) - 1, 0) for r in ok)
    tot_decode_s = sum(float(r["decode_s"]) for r in ok)
    tot_e2e_s = sum(float(r["e2e_s"]) for r in ok)
    tpots = [float(r["tpot_ms"]) for r in ok if r.get("tpot_ms", 0) > 0]
    ttfts = [float(r["ttft_ms"]) for r in ok if r.get("ttft_ms", 0) > 0]
    req_tps = [float(r["tok_s"]) for r in ok if r.get("tok_s", 0) > 0]
    e2e_tps = [float(r["e2e_tok_s"]) for r in ok if r.get("e2e_tok_s", 0) > 0]

    out: dict[str, Any] = {
        "n_ok": len(ok),
        "n_total": len(rows),
        "total_output_tokens": tot_out,
        "avg_output_tokens": round(tot_out / max(len(ok), 1), 1),
        "wall_e2e_s": round(tot_e2e_s, 2),
        # Aggregate decode tok/s (total generated tokens / total decode time)
        "agg_decode_tok_s": round(tot_gen_tokens / max(tot_decode_s, 1e-4), 2),
        # Aggregate end-to-end tok/s (total output tokens / total wall time incl. TTFT)
        "agg_e2e_tok_s": round(tot_out / max(tot_e2e_s, 1e-4), 2),
        # Mean per-request decode & e2e tok/s
        "mean_req_decode_tok_s": round(float(np.mean(req_tps)), 2) if req_tps else 0.0,
        "mean_req_e2e_tok_s": round(float(np.mean(e2e_tps)), 2) if e2e_tps else 0.0,
        "median_req_decode_tok_s": round(float(np.median(req_tps)), 2) if req_tps else 0.0,
        "tpot_p50_ms": round(float(np.median(tpots)), 3) if tpots else 0.0,
        "tpot_mean_ms": round(float(np.mean(tpots)), 3) if tpots else 0.0,
        "ttft_p50_ms": round(float(np.median(ttfts)), 2) if ttfts else 0.0,
        **spec_delta,
    }
    graded = [r for r in ok if "correct" in r]
    if graded:
        n_pass = sum(1 for r in graded if r["correct"])
        out["accuracy_pct"] = round((n_pass / len(graded)) * 100.0, 2)
        out["accuracy_passed"] = n_pass
        out["accuracy_total"] = len(graded)
    return out


async def _send_chat_messages(
    client: Any,
    port: int,
    req_id: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": "target-model",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_t: float | None = None
    chunks: list[str] = []
    chunk_count = 0
    comp_tok = 0
    prompt_tok = 0
    finish_reason = ""
    try:
        async with client.stream(
            "POST",
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json=payload,
            timeout=300.0,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return {"id": req_id, "ok": False, "error": f"HTTP {resp.status_code}: {body[:200]}"}
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    comp_tok = int(usage.get("completion_tokens") or comp_tok)
                    prompt_tok = int(usage.get("prompt_tokens") or prompt_tok)
                choices = obj.get("choices") or []
                if choices:
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish_reason = str(fr)
                    delta = choices[0].get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if txt:
                        if first_t is None:
                            first_t = time.perf_counter()
                        chunks.append(txt)
                        chunk_count += 1
    except Exception as exc:
        return {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    t_end = time.perf_counter()
    out_tok = comp_tok if comp_tok > 0 else chunk_count
    if first_t is None or out_tok <= 0:
        return {"id": req_id, "ok": False, "error": "empty stream"}
    ttft_ms = (first_t - t0) * 1000.0
    decode_s = max(t_end - first_t, 1e-5)
    e2e_s = max(t_end - t0, 1e-5)
    tpot_ms = (decode_s * 1000.0) / max(out_tok - 1, 1)
    full_text = "".join(chunks)
    return {
        "id": req_id,
        "ok": True,
        "prompt_tokens": prompt_tok,
        "output_tokens": out_tok,
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2),
        "decode_s": round(decode_s, 5),
        "e2e_s": round(e2e_s, 5),
        "tpot_ms": round(tpot_ms, 4),
        "tok_s": round(1000.0 / max(tpot_ms, 1e-4), 2),
        "e2e_tok_s": round(out_tok / e2e_s, 2),
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "text_head": full_text[:160],
        "text": full_text,
    }


@app.function(
    image=ENGINE_RESEARCH_IMAGE,
    gpu="H200",
    timeout=7200,
    volumes={"/hf-cache": hf_cache},
    memory=131072,
)
def run_full_suite_on_h200(spec: dict[str, Any]) -> dict[str, Any]:
    import httpx

    label = str(spec["label"])
    max_tokens = int(spec.get("max_tokens", 2048))
    workspace_files: dict[str, str] = spec.get("workspace_files") or {}
    use_reasoning_none = bool(spec.get("reasoning_none", False))

    gpu_lines = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip().splitlines()
    gpu_name = gpu_lines[0] if gpu_lines else "NVIDIA H200"
    print(f"[{label}] Starting full-suite official eval on {gpu_name} (max_tokens={max_tokens})", flush=True)

    # 1. Load official upstream datasets into container-local /tmp (no cross-container volume write race)
    datasets = _load_official_datasets(Path("/tmp/benchmarks_official"))

    # 2. Optional build step for candidate workspace
    ws_dir = Path("/tmp/arstudio_full_suite_ws")
    ws_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in workspace_files.items():
        if ".." in Path(rel).parts or rel.startswith("/"):
            continue
        fp = ws_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        if rel.endswith(".sh"):
            os.chmod(fp, 0o755)

    build_s = 0.0
    if (ws_dir / "build.sh").is_file():
        tb = time.time()
        print(f"[{label}] Running build.sh...", flush=True)
        bp = subprocess.run(["bash", str(ws_dir / "build.sh")], cwd=str(ws_dir), capture_output=True, text=True, timeout=300)
        build_s = round(time.time() - tb, 1)
        if bp.returncode != 0:
            return {"ok": False, "label": label, "gpu": gpu_name, "error": f"build.sh failed: {(bp.stdout + bp.stderr)[-3000:]}"}
        print(f"[{label}] build.sh succeeded in {build_s}s", flush=True)

    # 3. Launch official vLLM + DSpark K=7 server (exact Intuit 1x H200 flags, zero profiler overhead)
    port = 8350
    log_path = f"/tmp/vllm_{label}.log"
    env = dict(os.environ)
    if workspace_files:
        env["PYTHONPATH"] = f"{ws_dir}:{env.get('PYTHONPATH', '')}"
        env["ARSTUDIO_WS_DIR"] = str(ws_dir)

    cmd = [
        "python3", "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL_ID,
        "--served-model-name", "target-model",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--trust-remote-code",
        "--tensor-parallel-size", "1",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.90",
        "--speculative-config",
        json.dumps({
            "method": "dspark",
            "model": DRAFTER_ID,
            "num_speculative_tokens": 7,
            "draft_sample_method": "greedy",
        }),
    ]
    if use_reasoning_none:
        cmd += ["--default-chat-template-kwargs", json.dumps({"reasoning_effort": "none"})]

    t_start = time.time()
    print(f"[{label}] Launching vLLM server: {' '.join(cmd)}", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ws_dir), stdout=lf, stderr=subprocess.STDOUT, env=env)
        ready, msg = _wait_for_server(port, proc, timeout_s=600)
        startup_s = round(time.time() - t_start, 1)
        if not ready:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            tail = open(log_path, errors="replace").read()[-5000:]
            return {"ok": False, "label": label, "gpu": gpu_name, "error": msg, "log_tail": tail}
        print(f"[{label}] Server ready in {startup_s}s!", flush=True)

        async def run_all() -> dict[str, Any]:
            limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
            async with httpx.AsyncClient(limits=limits) as client:
                # Warmup (3 untimed requests to ensure CUDA graphs & kernels are hot)
                for wi in range(3):
                    await _send_chat_messages(
                        client,
                        port,
                        f"warm_{wi}",
                        [{"role": "user", "content": "Write a 5-line Python quicksort."}],
                        128,
                    )
                print(f"[{label}] Warmup complete. Starting full official suites...", flush=True)

                # --- SUITE 1: Official MT-Bench (80 questions x 2 turns = 160 generations) ---
                c_mt_t1_start = _scrape_spec_counters(port)
                mt_t1_rows: list[dict[str, Any]] = []
                mt_all_rows: list[dict[str, Any]] = []
                t_mt = time.time()
                for idx, q in enumerate(datasets["mtbench"], 1):
                    qid = q["question_id"]
                    turns = q["turns"]
                    msgs: list[dict[str, str]] = [{"role": "user", "content": turns[0]}]
                    r1 = await _send_chat_messages(client, port, f"mt_{qid}_t1", msgs, max_tokens)
                    r1_text = r1.pop("text", "")
                    mt_t1_rows.append(r1)
                    mt_all_rows.append(r1)
                    if len(turns) > 1 and r1.get("ok"):
                        msgs.append({"role": "assistant", "content": _strip_thought(r1_text)})
                        msgs.append({"role": "user", "content": turns[1]})
                        r2 = await _send_chat_messages(client, port, f"mt_{qid}_t2", msgs, max_tokens)
                        r2.pop("text", None)
                        mt_all_rows.append(r2)
                    if idx % 20 == 0 or idx == len(datasets["mtbench"]):
                        cur_s = _summarize_rows(mt_all_rows, _counter_delta_spec(c_mt_t1_start, _scrape_spec_counters(port)))
                        print(
                            f"[{label}] MT-Bench {idx}/{len(datasets['mtbench'])} | "
                            f"agg_dec={cur_s['agg_decode_tok_s']:.1f} agg_e2e={cur_s['agg_e2e_tok_s']:.1f} "
                            f"mean_req={cur_s['mean_req_decode_tok_s']:.1f} accept={cur_s['mean_accepted_len']:.2f} "
                            f"({time.time() - t_mt:.0f}s)",
                            flush=True,
                        )
                c_mt_end = _scrape_spec_counters(port)
                mt_spec = _counter_delta_spec(c_mt_t1_start, c_mt_end)
                mt_all_summary = _summarize_rows(mt_all_rows, mt_spec)
                mt_t1_summary = _summarize_rows(mt_t1_rows, mt_spec)

                # --- SUITE 2: Official HumanEval (164 problems + unit tests) ---
                c_he_start = _scrape_spec_counters(port)
                he_rows: list[dict[str, Any]] = []
                t_he = time.time()
                for idx, row in enumerate(datasets["humaneval"], 1):
                    tid = row["task_id"]
                    prompt = (
                        "Complete the following Python function. Provide the complete implementation "
                        "inside a ```python``` code block.\n\n" + row["prompt"]
                    )
                    r = await _send_chat_messages(client, port, tid, [{"role": "user", "content": prompt}], max_tokens)
                    txt = r.pop("text", "")
                    if r.get("ok"):
                        r["correct"] = _grade_humaneval(row, txt)
                    he_rows.append(r)
                    if idx % 40 == 0 or idx == len(datasets["humaneval"]):
                        cur_s = _summarize_rows(he_rows, _counter_delta_spec(c_he_start, _scrape_spec_counters(port)))
                        print(
                            f"[{label}] HumanEval {idx}/{len(datasets['humaneval'])} | "
                            f"agg_dec={cur_s['agg_decode_tok_s']:.1f} agg_e2e={cur_s['agg_e2e_tok_s']:.1f} "
                            f"accept={cur_s['mean_accepted_len']:.2f} pass@1={cur_s.get('accuracy_pct', 0):.1f}% "
                            f"({time.time() - t_he:.0f}s)",
                            flush=True,
                        )
                c_he_end = _scrape_spec_counters(port)
                he_summary = _summarize_rows(he_rows, _counter_delta_spec(c_he_start, c_he_end))

                # --- SUITE 3: Official MATH-500 (500 problems + exact boxed accuracy) ---
                c_math_start = _scrape_spec_counters(port)
                math_rows: list[dict[str, Any]] = []
                t_math = time.time()
                for idx, row in enumerate(datasets["math500"], 1):
                    uid = str(row.get("unique_id") or f"math_{idx:03d}")
                    prompt = row["problem"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
                    r = await _send_chat_messages(client, port, uid, [{"role": "user", "content": prompt}], max_tokens)
                    txt = r.pop("text", "")
                    if r.get("ok"):
                        r["correct"] = _grade_math500(row["answer"], txt)
                    math_rows.append(r)
                    if idx % 50 == 0 or idx == len(datasets["math500"]):
                        cur_s = _summarize_rows(math_rows, _counter_delta_spec(c_math_start, _scrape_spec_counters(port)))
                        print(
                            f"[{label}] MATH-500 {idx}/{len(datasets['math500'])} | "
                            f"agg_dec={cur_s['agg_decode_tok_s']:.1f} agg_e2e={cur_s['agg_e2e_tok_s']:.1f} "
                            f"accept={cur_s['mean_accepted_len']:.2f} acc={cur_s.get('accuracy_pct', 0):.1f}% "
                            f"({time.time() - t_math:.0f}s)",
                            flush=True,
                        )
                c_math_end = _scrape_spec_counters(port)
                math_summary = _summarize_rows(math_rows, _counter_delta_spec(c_math_start, c_math_end))

                return {
                    "mtbench_t1": mt_t1_summary,
                    "mtbench_all": mt_all_summary,
                    "humaneval": he_summary,
                    "math500": math_summary,
                    "rows": {
                        "mtbench": mt_all_rows,
                        "humaneval": he_rows,
                        "math500": math_rows,
                    },
                }

        try:
            bench = asyncio.run(run_all())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    full_log = open(log_path, errors="replace").read()
    live_markers = re.findall(r"\[arstudio-(?:live-patch|kernel-inject|native-engine)\][^\n]*", full_log)
    result = {
        "ok": True,
        "label": label,
        "gpu": gpu_name,
        "model_id": MODEL_ID,
        "drafter_id": DRAFTER_ID,
        "max_tokens": max_tokens,
        "reasoning_none": use_reasoning_none,
        "build_s": build_s,
        "startup_s": startup_s,
        "total_wall_s": round(time.time() - t_start, 1),
        "live_patch_logs": live_markers,
        "suites": {
            "mtbench_t1": bench["mtbench_t1"],
            "mtbench_all": bench["mtbench_all"],
            "humaneval": bench["humaneval"],
            "math500": bench["math500"],
        },
        "rows": bench["rows"],
    }

    # Save backup inside /hf-cache volume too
    out_vol = Path("/hf-cache/full_suite_results")
    out_vol.mkdir(parents=True, exist_ok=True)
    (out_vol / f"{label}.json").write_text(json.dumps(result), encoding="utf-8")
    hf_cache.commit()
    print(f"[{label}] COMPLETE in {result['total_wall_s']}s!", flush=True)
    return result


def _load_workspace_files(repo_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    include_paths = [
        "build.sh",
        "sitecustomize.py",
        "dense_gemm_lmhead_wire.py",
        "kernels/dspark_fp8_kernels.cu",
        "kernels/moe_humming_kernels.cu",
        "kernels/sm90_dense_gemm_kernels.cu",
    ]
    for rel in include_paths:
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required runtime/build file: {p}")
        files[rel] = p.read_text(encoding="utf-8")
    return files


def _compute_parity(stock_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> dict[str, Any]:
    s_map = {r["id"]: r for r in stock_rows if r.get("ok")}
    c_map = {r["id"]: r for r in cand_rows if r.get("ok")}
    shared = sorted(set(s_map) & set(c_map))
    exact = sum(1 for k in shared if s_map[k]["text_sha256"] == c_map[k]["text_sha256"])
    head64 = sum(1 for k in shared if s_map[k]["text_head"][:64] == c_map[k]["text_head"][:64])
    return {
        "compared": len(shared),
        "exact_full_match": exact,
        "exact_full_match_pct": round((exact / max(len(shared), 1)) * 100.0, 2),
        "prefix64_match": head64,
        "prefix64_match_pct": round((head64 / max(len(shared), 1)) * 100.0, 2),
    }


@app.local_entrypoint()
def main(
    repo_dir: str = "",
    max_tokens: int = 2048,
    reasoning_none: bool = False,
):
    rdir = Path(repo_dir).resolve() if repo_dir else Path(__file__).resolve().parent.parent
    out_dir = rdir / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_files = _load_workspace_files(rdir)
    print(f"[local] Launching 2x H200 in parallel (max_tokens={max_tokens}, reasoning_none={reasoning_none})")
    print(f"[local] inkling-opt workspace files: {sorted(cand_files.keys())}")

    stock_spec = {
        "label": "official_stock_vllm_dspark",
        "max_tokens": max_tokens,
        "reasoning_none": reasoning_none,
        "workspace_files": {},
    }
    w09_spec = {
        "label": "w09_b1_swarm",
        "max_tokens": max_tokens,
        "reasoning_none": reasoning_none,
        "workspace_files": cand_files,
    }

    f_stock = run_full_suite_on_h200.spawn(stock_spec)
    f_w09 = run_full_suite_on_h200.spawn(w09_spec)

    stock_res = f_stock.get()
    w09_res = f_w09.get()

    (out_dir / "official_stock_vllm_dspark.json").write_text(json.dumps(stock_res, indent=2), encoding="utf-8")
    (out_dir / "w09_b1_swarm.json").write_text(json.dumps(w09_res, indent=2), encoding="utf-8")

    comparison: dict[str, Any] = {
        "stock_ok": stock_res.get("ok"),
        "w09_ok": w09_res.get("ok"),
        "max_tokens": max_tokens,
        "reasoning_none": reasoning_none,
        "stock_gpu": stock_res.get("gpu"),
        "w09_gpu": w09_res.get("gpu"),
        "w09_live_patch_logs": w09_res.get("live_patch_logs", []),
        "suites": {},
        "parity": {},
    }
    if stock_res.get("ok") and w09_res.get("ok"):
        for sk in ("mtbench_t1", "mtbench_all", "humaneval", "math500"):
            s = stock_res["suites"][sk]
            w = w09_res["suites"][sk]
            comparison["suites"][sk] = {
                "stock": s,
                "w09_b1": w,
                "gain_agg_decode_pct": round(((w["agg_decode_tok_s"] - s["agg_decode_tok_s"]) / max(s["agg_decode_tok_s"], 1e-4)) * 100.0, 2),
                "gain_agg_e2e_pct": round(((w["agg_e2e_tok_s"] - s["agg_e2e_tok_s"]) / max(s["agg_e2e_tok_s"], 1e-4)) * 100.0, 2),
                "gain_mean_req_pct": round(((w["mean_req_decode_tok_s"] - s["mean_req_decode_tok_s"]) / max(s["mean_req_decode_tok_s"], 1e-4)) * 100.0, 2),
            }
        for rk in ("mtbench", "humaneval", "math500"):
            comparison["parity"][rk] = _compute_parity(stock_res["rows"][rk], w09_res["rows"][rk])

    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("\n================ FULL OFFICIAL SUITE COMPARISON ================")
    print(json.dumps(comparison, indent=2))
