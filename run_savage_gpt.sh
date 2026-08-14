#!/usr/bin/env bash
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

gpt_model="${GPT_MODEL:-gpt-5.6-terra}"
reasoning_effort="${GPT_REASONING_EFFORT:-medium}"
gpt_runs="${GPT_RUNS:-3}"
budget="${BUDGET:-4}"
sample_rows="${GPT_SAMPLE_ROWS:-1}"
max_input_chars="${GPT_MAX_INPUT_CHARS:-2000000}"
seed="${SEED:-42}"
force="${FORCE:-0}"

log_root="${script_dir}/results/savage_separated/logs/gpt"
history_root="${script_dir}/plots/savage_separated/gpt"
mkdir -p "${log_root}" "${history_root}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is not set." >&2
  echo 'Set it first with: export OPENAI_API_KEY="your-api-key"' >&2
  exit 2
fi

failures=0
completed=0
skipped=0

shopt -s nullglob
dataset_dirs=(
  "${repo_root}"/data/arrhytmia_{lr,rf,nn}_0p*
  "${repo_root}"/data/google_{lr,rf,nn}_0p*
)

if (( ${#dataset_dirs[@]} == 0 )); then
  echo "No separated SAVAGE dataset directories were found under ${repo_root}/data." >&2
  exit 2
fi

for dataset_dir in "${dataset_dirs[@]}"; do
  dataset="$(basename "${dataset_dir}")"

  case "${dataset}" in
    *_lr_*) model_tag="lr" ;;
    *_rf_*) model_tag="rf" ;;
    *_nn_*) model_tag="nn" ;;
    *)
      echo "Skipping unrecognized dataset name: ${dataset}" >&2
      continue
      ;;
  esac

  report="${script_dir}/results/${dataset}_gpt_summary_${model_tag}.txt"
  log="${log_root}/${dataset}.log"

  if [[ "${force}" != "1" && -s "${report}" ]]; then
    echo "Skipping completed GPT run: ${dataset} (${report})"
    skipped=$((skipped + 1))
    continue
  fi

  echo "Running GPT: dataset=${dataset}, model=${gpt_model}, runs=${gpt_runs}, budget=${budget}"

  command=(
    "${python_bin}" experiments/runner.py
    --dataset "${dataset}"
    --method gpt
    --budget "${budget}"
    --gpt-runs "${gpt_runs}"
    --gpt-sample-rows "${sample_rows}"
    --gpt-max-input-chars "${max_input_chars}"
    --gpt-sample-once
  )

  if [[ "${GPT_PRINT_API:-0}" == "1" ]]; then
    command+=(--gpt-print-api)
  fi

  if ! (
    cd "${script_dir}" &&
    "${command[@]}"
  ) >"${log}" 2>&1; then
    echo "FAILED: ${dataset}; see ${log}" >&2
    failures=$((failures + 1))
    continue
  fi

  if [[ ! -s "${report}" ]]; then
    echo "FAILED: ${dataset} exited successfully but did not create ${report}" >&2
    failures=$((failures + 1))
    continue
  fi

  completed=$((completed + 1))
done

echo "GPT SAVAGE sweep finished: completed=${completed}, skipped=${skipped}, failed=${failures}."

if (( failures > 0 )); then
  exit 1
fi
