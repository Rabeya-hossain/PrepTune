#!/usr/bin/env bash
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
materialization_budget="${MATERIALIZATION_BUDGET:-140}"
log_root="${script_dir}/results/savage_separated/logs/guided_ucb"

mkdir -p "${log_root}"

failures=0
shopt -s nullglob
dataset_dirs=(
  "${repo_root}"/data/madelon_{lr,rf,nn}_0p*
  "${repo_root}"/data/arrhytmia_{lr,rf,nn}_0p*
  "${repo_root}"/data/google_{lr,rf,nn}_0p*
)

for dataset_dir in "${dataset_dirs[@]}"; do
  dataset="$(basename "${dataset_dir}")"
  log="${log_root}/${dataset}.log"

  echo "Running Guided UCB: dataset=${dataset}, materialization_budget=${materialization_budget}"
  if ! (
    cd "${script_dir}" &&
    "${python_bin}" experiments/runner.py \
      --dataset "${dataset}" \
      --method guided_ucb \
      --materialization-budget "${materialization_budget}"
  ) >"${log}" 2>&1; then
    echo "FAILED: ${dataset}; see ${log}" >&2
    failures=$((failures + 1))
  fi
done

if (( failures > 0 )); then
  echo "Completed with ${failures} failed run(s)." >&2
  exit 1
fi

echo "All Guided UCB SAVAGE runs completed successfully."
