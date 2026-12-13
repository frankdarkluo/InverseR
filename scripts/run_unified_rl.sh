#!/usr/bin/env bash
# Unified 2-GPU RL launcher (1 vLLM rollout server GPU + 1 trainer GPU) for:
#   MODE=binary_outcome -> Standard Binary 0/1 Outcome GRPO / RLVR (`train-ffpo-v2-grpo --reward-mode binary_outcome`)
#   MODE=outcome        -> Dense-Shaped Outcome GRPO (`train-unified-grpo --t5-reward outcome --base-reward outcome`)
#   MODE=scalar         -> Scalar FAPO (`train-unified-grpo --t5-reward capo --base-reward capo`)
#   MODE=ffpo           -> FFPO v1 (`train-ffpo-grpo --ffpo-lambda ${FFPO_LAMBDA:-0.5}`)
#   MODE=shared         -> Shared-Advantage ablation (`train-ffpo-grpo --ffpo-lambda ${FFPO_LAMBDA:-0.5} --shared-advantage`)
#   MODE=ffpo_v2        -> FFPO v2 `<events>`-only credit + group length norm (`train-ffpo-v2-grpo --reward-mode ffpo_v2`)
# Usage:
#   MODE=ffpo ADAPTER=<sft_adapter_dir> OUT=<run_dir> SERVER_GPU=0 TRAIN_GPU=1 [PORT=18091 STEPS=480 FFPO_LAMBDA=0.5] bash scripts/run_unified_rl.sh
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
base=${BASE_MODEL:-Qwen/Qwen3.5-9B}
py=${PY:-envs/main/bin/python}
mode=${MODE:-ffpo}
adapter=${ADAPTER:?}
out=${OUT:?}
port=${PORT:-18091}
mkdir -p artifacts/unified-rl "${TMPDIR:-/tmp}"
logs=artifacts/unified-rl/$(basename "$out")
if [[ -f "$root/.env" ]]; then
    set -a; source "$root/.env"; set +a
fi
unset WANDB_MODE || true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_HOME=${HF_HOME:-$root/cache/huggingface} XDG_CACHE_HOME=${XDG_CACHE_HOME:-$root/cache}
export PYTHONPATH=$root/src TMPDIR=${TMPDIR:-/tmp} VLLM_USE_FLASHINFER_SAMPLER=0

CUDA_VISIBLE_DEVICES=${SERVER_GPU:?} "$py" -m trl.scripts.vllm_serve --model "$base" \
  --host 127.0.0.1 --port "$port" --tensor_parallel_size 1 --gpu_memory_utilization 0.85 --dtype bfloat16 \
  --max_model_len 16384 --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 8}' \
  > "$logs-server.log" 2>&1 &
server=$!
trap 'kill -TERM $server 2>/dev/null || true' EXIT

for ((w=0; w<900; w+=5)); do
    curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    kill -0 "$server"
    sleep 5
done

if [[ "$mode" == "scalar" ]]; then
    cmd=(train-unified-grpo --t5-reward capo --base-reward capo)
elif [[ "$mode" == "outcome" ]]; then
    cmd=(train-unified-grpo --t5-reward outcome --base-reward outcome)
elif [[ "$mode" == "ffpo" ]]; then
    cmd=(train-ffpo-grpo --t5-reward capo --base-reward capo --ffpo-lambda "${FFPO_LAMBDA:-0.5}")
elif [[ "$mode" == "shared" ]]; then
    cmd=(train-ffpo-grpo --t5-reward capo --base-reward capo --ffpo-lambda "${FFPO_LAMBDA:-0.5}" --shared-advantage)
elif [[ "$mode" == "binary_outcome" ]]; then
    cmd=(train-ffpo-v2-grpo --reward-mode binary_outcome)
elif [[ "$mode" == "ffpo_v2" ]]; then
    cmd=(train-ffpo-v2-grpo --reward-mode ffpo_v2 --ffpo-lambda "${FFPO_LAMBDA:-0.5}" --pred-span "${PRED_SPAN:-events}")
else
    echo "Unknown MODE=$mode (expected binary_outcome|outcome|scalar|ffpo|shared|ffpo_v2)" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES=${TRAIN_GPU:?} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$py" -m inverser \
  "${cmd[@]}" --model-path "$base" --adapter "$adapter" --output "$out" \
  --steps "${STEPS:-480}" --seed "${SEED:-42}" ${COUNT:+--count "$COUNT"} ${ROWS:+--rows "$ROWS"} \
  --kl-beta "${KL_BETA:-0.04}" --vllm-server-url "http://127.0.0.1:$port" \
  > "$logs-train.log" 2>&1
