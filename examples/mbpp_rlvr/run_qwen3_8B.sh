#!/bin/bash
# MBPP RLVR with Qwen3-8B on 8 GPUs (GRPO, colocated).
#
#   bash examples/mbpp_rlvr/run_qwen3_8B.sh                              # executed unit tests
#   bash examples/mbpp_rlvr/run_qwen3_8B.sh configs/noisy_unittests.yaml # label noise
#   bash examples/mbpp_rlvr/run_qwen3_8B.sh configs/unittests_laaj.yaml  # LLM-as-a-judge
#
# Prerequisites (see README.md):
#   python -m examples.mbpp_rlvr.prepare_mbpp_data --output-dir /root/mbpp
#   hf download Qwen/Qwen3-8B --local-dir /root/Qwen3-8B
#   python tools/convert_hf_to_torch_dist.py ${MODEL_ARGS[@]} \
#       --hf-checkpoint /root/Qwen3-8B --save /root/Qwen3-8B_torch_dist
#
# This launcher never kills host-wide Python/SGLang processes. Set RESET_RAY=0
# to preserve an existing Ray cluster; otherwise only `ray stop --force` is run.

set -euo pipefail
RESET_RAY="${RESET_RAY:-1}"

if [[ "${RESET_RAY}" == "1" ]]; then
   ray stop --force || true
fi

# will prevent ray from buffering stdout/stderr
export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/../../scripts/models/qwen3-8B.sh"

MBPP_CONFIG="${1:-${SCRIPT_DIR}/configs/unittests.yaml}"
if (( $# )); then
   shift
fi
EXTRA_ARGS=("$@")
case "${MBPP_CONFIG}" in
    /*) ;;
    configs/*) MBPP_CONFIG="${SCRIPT_DIR}/${MBPP_CONFIG}" ;;
esac
EVAL_CONFIG="${SCRIPT_DIR}/configs/eval_mbpp.yaml"
if grep -qE '^[[:space:]]*variant:[[:space:]]*laaj' "${MBPP_CONFIG}"; then
   EVAL_CONFIG="${SCRIPT_DIR}/configs/eval_mbpp_laaj.yaml"
fi

CKPT_ARGS=(
   --hf-checkpoint /root/Qwen3-8B
   --ref-load /root/Qwen3-8B_torch_dist
   --save "${OUTPUT_DIR:-/root/mbpp_rlvr_qwen3_8B}"
   --save-interval 20
)

# The RL/task hyperparameters below match the reported runs. GPU topology is a
# portable current-slime adaptation; see README.md ("Reproduction fidelity").
ROLLOUT_ARGS=(
   --prompt-data /root/mbpp/mbpp-train.jsonl
   --input-key question
   --label-key unit_tests
   --apply-chat-template
   --rollout-shuffle

   --num-rollout 261
   --rollout-batch-size 48
   --n-samples-per-prompt 16
   --rollout-max-response-len 4096
   --rollout-temperature 1

   --global-batch-size 96
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 20
   --eval-config "${EVAL_CONFIG}"
)

# slime reaches the reward by two different call shapes and --custom-rm-path is
# a single string, so the entry point has to match the mode. The two group_*
# noise modes score a whole group at once, which needs --group-rm; and slime
# asserts `not args.group_rm` in its eval path, so eval comes off for those.
RM_FUNC=examples.mbpp_rlvr.rewards.reward_func
GROUP_ARGS=()
if grep -qE '^[[:space:]]*type:[[:space:]]*group_' "${MBPP_CONFIG}"; then
   echo "NOTE: group-level noise detected in ${MBPP_CONFIG}."
   echo "      Using --group-rm with group_reward_func, and disabling eval"
   echo "      (slime: 'Group RM is not supported for eval rollout')."
   RM_FUNC=examples.mbpp_rlvr.rewards.group_reward_func
   GROUP_ARGS=(--group-rm)
   EVAL_ARGS=()
fi

CUSTOM_ARGS=(
   --custom-rm-path "${RM_FUNC}"
   --custom-config-path "${MBPP_CONFIG}"
   # Gives the reward an `evaluation` flag, which slime does not pass to rewards.
   --rollout-sample-hook-path examples.mbpp_rlvr.rewards.tag_phase
   # No-ops unless the LAAJ variant recorded judge-quality metrics.
   --custom-rollout-log-function-path examples.mbpp_rlvr.rewards.log_rollout_data
   --custom-eval-rollout-log-function-path examples.mbpp_rlvr.rewards.log_eval_rollout_data
   "${GROUP_ARGS[@]}"
)

PERF_ARGS=(
   --tensor-model-parallel-size 1
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 8196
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

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project slime-mbpp-rlvr
   # --wandb-group qwen3-8B
   # W&B credentials should come from the environment, not CLI arguments.
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.7
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
if [[ "${RESET_RAY}" == "1" ]]; then
   ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 \
      --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
fi

# REPO_ROOT on PYTHONPATH is what makes `examples.mbpp_rlvr.*` importable in the
# Ray workers. Judge keys are deliberately absent from this JSON and argv.
# Export them before `ray start`; Ray's processes inherit the head-node
# environment. Never enable the subprocess backend in a process holding keys.
RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/:${REPO_ROOT}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"MBPP_WASM_PYTHON_PATH\": \"${MBPP_WASM_PYTHON_PATH:-}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${REPO_ROOT}/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${CUSTOM_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${SGLANG_ARGS[@]} \
   ${MISC_ARGS[@]} \
   "${EXTRA_ARGS[@]}"
