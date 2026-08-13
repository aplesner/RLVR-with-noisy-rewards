#!/bin/bash
# 2-GPU smoke test: proves the wiring end to end in ~15 minutes.
#
# Run this before booking a full node. It uses a small model, 8 rollouts, short
# responses, no eval and no W&B -- the only question it answers is "does the
# reward reach the trainer and move". For qwen3-0.6B on a single GPU, swap the
# model script and set both --actor-num-gpus-per-node and --num-gpus-per-node to 1.
#
# Prerequisites:
#   python -m examples.mbpp_rlvr.prepare_mbpp_data --output-dir /root/mbpp
#   hf download Qwen/Qwen3-1.7B --local-dir /root/Qwen3-1.7B
#   python tools/convert_hf_to_torch_dist.py ${MODEL_ARGS[@]} \
#       --hf-checkpoint /root/Qwen3-1.7B --save /root/Qwen3-1.7B_torch_dist
#
# Append --debug-rollout-only to inspect rewards without running the trainer.
# This launcher never kills host-wide Python/SGLang processes. Set RESET_RAY=0
# to preserve an existing Ray cluster.

set -euo pipefail
RESET_RAY="${RESET_RAY:-1}"

if [[ "${RESET_RAY}" == "1" ]]; then
   ray stop --force || true
fi
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/../../scripts/models/qwen3-1.7B.sh"
EXTRA_ARGS=("$@")

CKPT_ARGS=(
   --hf-checkpoint /root/Qwen3-1.7B
   --ref-load /root/Qwen3-1.7B_torch_dist
)

ROLLOUT_ARGS=(
   --prompt-data /root/mbpp/mbpp-train.jsonl
   --input-key question
   --label-key unit_tests
   --apply-chat-template
   --rollout-shuffle

   --num-rollout 8
   --rollout-batch-size 8
   --n-samples-per-prompt 4
   --rollout-max-response-len 1024
   --rollout-temperature 1

   --global-batch-size 32
   --balance-data
)

CUSTOM_ARGS=(
   --custom-rm-path examples.mbpp_rlvr.rewards.reward_func
   --custom-config-path "${SCRIPT_DIR}/configs/unittests.yaml"
   --rollout-sample-hook-path examples.mbpp_rlvr.rewards.tag_phase
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 4608
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
if [[ "${RESET_RAY}" == "1" ]]; then
   ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 2 \
      --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
fi

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/:${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"MBPP_WASM_PYTHON_PATH\": \"${MBPP_WASM_PYTHON_PATH:-}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${REPO_ROOT}/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 2 \
   --num-gpus-per-node 2 \
   --colocate \
   --rollout-num-gpus-per-engine 1 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${MISC_ARGS[@]} \
   "${EXTRA_ARGS[@]}"
