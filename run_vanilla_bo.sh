#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python}"
bo_runs="${BO_RUNS:-10}"
budget="${BUDGET:-6}"

datasets=(
  google
  wine_red
  vehicle
  philippine
  miniboone
)

# cd "${repo_root}/HPO_feb"

for dataset in "${datasets[@]}"; do
  echo "Running vanilla_bo on ${dataset} (all configured models, runs=${bo_runs}, budget=${budget})"
  "${python_bin}" experiments/runner.py \
    --dataset "${dataset}" \
    --method vanilla_bo \
    --bo-runs "${bo_runs}" \
    --budget "${budget}"
done

