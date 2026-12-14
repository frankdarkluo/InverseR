#!/usr/bin/env bash
# Curling RL launcher supporting BOTH:
#   - 2-GPU split (`SERVER_GPU=0 TRAIN_GPU=1` -> vLLM uses 0.82 GPU mem)
#   - 1-GPU co-located on a single 80GB A100 (`SERVER_GPU=0 TRAIN_GPU=0` -> vLLM uses 0.42 GPU mem)
# Modes (`REWARD_MODE`): binary_outcome | dense_outcome | scalar_fapo | ffpo_v2
# Usage:
#   REWARD_MODE=ffpo_v2 BENCH=curling/data/bench T5_ROWS=data/research/curling-t5-rl/rows.jsonl \
#   ADAPTER=data/research/curling-sft-v2-recover-1ep-seed42/checkpoint-1979 \
#   OUT=data/research/curling-ffpo-v2-lam0.5-seed42 SERVER_GPU=0 TRAIN_GPU=0 bash curling/scripts/run_curling_rl.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
py=${PY:-envs/main/bin/python}
base=${BASE_MODEL:-Qwen/Qwen3.5-9B}
bench=${BENCH:?}
adapter=${ADAPTER:?}
out=${OUT:?}
mode=${REWARD_MODE:-ffpo_v2}
port=${PORT:-18111}
s_gpu=${SERVER_GPU:-0}
t_gpu=${TRAIN_GPU:-0}
if [[ "$s_gpu" == "$t_gpu" ]]; then
    vllm_mem=${VLLM_MEM:-0.42}
else
    vllm_mem=${VLLM_MEM:-0.82}
fi

mkdir -p artifacts/curling-rl "${TMPDIR:-/tmp}"
logs=artifacts/curling-rl/$(basename "$out")
if [[ -f "$root/.env" ]]; then
    set -a; source "$root/.env"; set +a
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_HOME=${HF_HOME:-$root/cache/huggingface} XDG_CACHE_HOME=${XDG_CACHE_HOME:-$root/cache}
export PYTHONPATH=$root/src TMPDIR=${TMPDIR:-/tmp} VLLM_USE_FLASHINFER_SAMPLER=0

CUDA_VISIBLE_DEVICES="$s_gpu" "$py" -m trl.scripts.vllm_serve --model "$base" \
  --host 127.0.0.1 --port "$port" --tensor_parallel_size 1 --gpu_memory_utilization "$vllm_mem" \
  --dtype bfloat16 --max_model_len 16384 --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 2}' \
  > "$logs-server.log" 2>&1 &
server=$!
trap 'kill -TERM $server 2>/dev/null || true' EXIT

for ((w=0; w<900; w+=5)); do
    curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    kill -0 "$server"
    sleep 5
done

CUDA_VISIBLE_DEVICES="$t_gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$py" \
  curling/scripts/curling_grpo.py \
  --bench "$bench" ${T5_ROWS:+--t5-rows "$T5_ROWS"} \
  --model-path "$base" --adapter "$adapter" --output "$out" \
  --reward-mode "$mode" --ffpo-lambda "${FFPO_LAMBDA:-0.5}" --pred-span "${PRED_SPAN:-events}" \
  --rollout-cost "${ROLLOUT_COST:-0.0}" --steps "${STEPS:-480}" --seed "${SEED:-42}" \
  --kl-beta "${KL_BETA:-0.04}" --vllm-server-url "http://127.0.0.1:$port" \
  > "$logs-train.log" 2>&1
