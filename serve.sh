#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
MODEL_ID="${MODEL_ID:-thinkingmachines/Inkling-2-Mini}"
DRAFTER_ID="${DRAFTER_ID:-intuit/Inkling-2-Mini-dspark}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"

if [[ ! -f "$REPO_DIR/_dspark_fp8_ext.so" || ! -f "$REPO_DIR/_moe_humming_ext.so" || ! -f "$REPO_DIR/_sm90_dense_gemm_ext.so" ]]; then
  echo "[serve.sh] Compiled .so extensions not found; running build.sh..."
  bash "$REPO_DIR/build.sh"
fi

export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"${DRAFTER_ID}\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"greedy\"}" \
  "$@"
