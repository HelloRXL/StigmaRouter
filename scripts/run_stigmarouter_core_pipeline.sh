#!/usr/bin/env bash
# Run the public StigmaRouter workflow end to end.
#
# Pipeline:
#   1) train/export default classifier predictions
#   2) build the Stigma Experience Manual on train via SRW
#   3) run frozen SRW on val/test with the maintained Manual
#   4) build SRW-vs-default route targets
#   5) train CAR and run validation-selected policy sweep
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
REPO_DIR=""
OUTPUT_ROOT="out/stigmarouter_core_pipeline"
API_BASE="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
API_KEY="${OPENAI_API_KEY:-1}"
MODEL="${OPENAI_MODEL:-mhstigma-vllm}"
SMALL_MODEL="${MHSTIGMA_SMALL_MODEL_PATH:-roberta-base}"
EMBEDDING_MODEL="${MHSTIGMA_PLAYBOOK_EMBEDDING_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
TOP_K=40
SEED=42
TRAIN_RANGE="0-2483"
VAL_RANGE="0-827"
TEST_RANGE="0-828"
DRY_RUN=0

usage() {
  cat >&2 <<EOF
Usage:
  bash scripts/run_stigmarouter_core_pipeline.sh --repo-dir PATH [options]

Required:
  --repo-dir PATH              Local MHStigma corpus directory.

Options:
  --output-root PATH           Output root. Default: ${OUTPUT_ROOT}
  --api-base URL               OpenAI-compatible API base. Default: ${API_BASE}
  --api-key KEY                API key. Default: OPENAI_API_KEY or 1
  --model NAME                 SRW LLM model id. Default: OPENAI_MODEL or mhstigma-vllm
  --small-model PATH_OR_ID     Default classifier backbone. Default: roberta-base
  --embedding-model PATH_OR_ID Stigma Experience Manual embedding model.
  --top-k N                    Retrieved Manual entries per SRW call. Default: 40
  --train-range RANGE          Train sample indices. Default: 0-2483
  --val-range RANGE            Validation sample indices. Default: 0-827
  --test-range RANGE           Test sample indices. Default: 0-828
  --seed N                     Random seed. Default: 42
  --dry-run                    Print commands without running them.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --api-base) API_BASE="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --small-model) SMALL_MODEL="$2"; shift 2 ;;
    --embedding-model) EMBEDDING_MODEL="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --train-range) TRAIN_RANGE="$2"; shift 2 ;;
    --val-range) VAL_RANGE="$2"; shift 2 ;;
    --test-range) TEST_RANGE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${REPO_DIR}" ]]; then
  echo "--repo-dir is required." >&2
  usage
  exit 2
fi

if [[ "${DRY_RUN}" != "1" && ! -d "${REPO_DIR}" ]]; then
  echo "Missing corpus directory: ${REPO_DIR}" >&2
  exit 1
fi

DEFAULT_PRED_DIR="${OUTPUT_ROOT}/default_predictions"
MODEL_OUT_DIR="${OUTPUT_ROOT}/model"
SRW_TRAIN_DIR="${OUTPUT_ROOT}/srw/train"
SRW_VAL_DIR="${OUTPUT_ROOT}/srw/val"
SRW_TEST_DIR="${OUTPUT_ROOT}/srw/test"
ROUTE_TARGET_DIR="${OUTPUT_ROOT}/route_targets"
ROUTED_PRED_DIR="${OUTPUT_ROOT}/routed_predictions"
POLICY_SWEEP_DIR="${OUTPUT_ROOT}/policy_sweep"
MANUAL_PATH="${SRW_TRAIN_DIR}/clean_playbook.txt"
PYTHONPATH_VALUE="${PROJECT_ROOT}/src:${PROJECT_ROOT}"

run_command() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" == "1" ]]; then
    return
  fi
  "$@"
}

run_python() {
  run_command env "PYTHONPATH=${PYTHONPATH_VALUE}" "${PYTHON_BIN}" "$@"
}

small_args=(
  --mhstigma_repo_dir "${REPO_DIR}"
  --out_dir "${MODEL_OUT_DIR}"
  --mhstigma_exact_out_dir
  --mhstigma_small_model_name_or_path "${SMALL_MODEL}"
  --mhstigma_split_mode paper
  --mhstigma_input_mode conversations
  --mhstigma_data_fraction 1.0
  --seed "${SEED}"
)

srw_args=(
  --repo-dir "${REPO_DIR}"
  --api-base "${API_BASE}"
  --api-key "${API_KEY}"
  --model "${MODEL}"
  --max-tokens 1024
  --timeout 300
  --retry-attempts 10
  --playbook-top-k "${TOP_K}"
  --playbook-retrieval-mode minilm_embedding
  --playbook-embedding-model "${EMBEDDING_MODEL}"
  --codebook-mode official
  --stance-resolver-mode always
  --temperature 0.0
  --seed "${SEED}"
  --quiet-agents
)

run_python "${PROJECT_ROOT}/scripts/export_mhstigma_small_split_predictions.py" \
  --output "${DEFAULT_PRED_DIR}" \
  --splits train,val,test \
  "${small_args[@]}" \
  --mhstigma_train_small

run_python "${PROJECT_ROOT}/scripts/run_stigmarouter_srw_debug.py" \
  "${srw_args[@]}" \
  --split train \
  --sample-indices "${TRAIN_RANGE}" \
  --output "${SRW_TRAIN_DIR}" \
  --write-clean-playbook

run_python "${PROJECT_ROOT}/scripts/run_stigmarouter_srw_debug.py" \
  "${srw_args[@]}" \
  --split val \
  --sample-indices "${VAL_RANGE}" \
  --playbook-path "${MANUAL_PATH}" \
  --freeze-playbook \
  --resume-completed \
  --output "${SRW_VAL_DIR}"

run_python "${PROJECT_ROOT}/scripts/run_stigmarouter_srw_debug.py" \
  "${srw_args[@]}" \
  --split test \
  --sample-indices "${TEST_RANGE}" \
  --playbook-path "${MANUAL_PATH}" \
  --freeze-playbook \
  --resume-completed \
  --output "${SRW_TEST_DIR}"

for split in train val test; do
  run_python "${PROJECT_ROOT}/scripts/build_stigmarouter_route_targets.py" \
    --small-predictions "${DEFAULT_PRED_DIR}/small_predictions_${split}.jsonl" \
    --srw-predictions "${OUTPUT_ROOT}/srw/${split}/predictions.jsonl" \
    --output "${ROUTE_TARGET_DIR}/route_targets_${split}.jsonl" \
    --split "${split}" \
    --route-target-policy safe_non_to_stigma
done

run_python "${PROJECT_ROOT}/scripts/train_stigmarouter_cached_router.py" \
  --cached-route-targets-train "${ROUTE_TARGET_DIR}/route_targets_train.jsonl" \
  --cached-route-targets-val "${ROUTE_TARGET_DIR}/route_targets_val.jsonl" \
  --cached-route-target-policy safe_non_to_stigma \
  "${small_args[@]}" \
  --mhstigma_joint_num_train_epochs 3 \
  --mhstigma_route_head_type confidence_linear_hfused \
  --mhstigma_route_candidate_max_prob 0.95 \
  --mhstigma_route_loss_type asymmetric_focal \
  --mhstigma_route_focal_gamma_neg 2.0 \
  --mhstigma_route_harm_negative_loss_weight 4.0

run_python "${PROJECT_ROOT}/scripts/export_mhstigma_small_split_predictions.py" \
  --output "${ROUTED_PRED_DIR}" \
  --splits val,test \
  "${small_args[@]}"

run_python "${PROJECT_ROOT}/scripts/sweep_mhstigma_offline_route_policy.py" \
  --small-predictions-val "${ROUTED_PRED_DIR}/small_predictions_val.jsonl" \
  --route-rows-val "${ROUTE_TARGET_DIR}/route_targets_val.jsonl" \
  --small-predictions-test "${ROUTED_PRED_DIR}/small_predictions_test.jsonl" \
  --route-rows-test "${ROUTE_TARGET_DIR}/route_targets_test.jsonl" \
  --output-dir "${POLICY_SWEEP_DIR}"

echo "StigmaRouter core pipeline outputs: ${OUTPUT_ROOT}"
