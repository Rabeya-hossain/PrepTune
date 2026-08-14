#!/usr/bin/env bash
set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
bo_runs="${BO_RUNS:-5}"
budget="${BUDGET:-6}"
log_root="${script_dir}/results/savage_separated/logs/vanilla_bo"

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

  echo "Running Vanilla BO: dataset=${dataset}, runs=${bo_runs}, budget=${budget}"
  if ! (
    cd "${script_dir}" &&
    "${python_bin}" experiments/runner.py \
      --dataset "${dataset}" \
      --method vanilla_bo \
      --bo-runs "${bo_runs}" \
      --budget "${budget}"
  ) >"${log}" 2>&1; then
    echo "FAILED: ${dataset}; see ${log}" >&2
    failures=$((failures + 1))
  fi
done

if (( failures > 0 )); then
  echo "Completed with ${failures} failed run(s)." >&2
  exit 1
fi

echo "All Vanilla BO SAVAGE runs completed successfully."
