#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-python}"

datasets=(
 
  madelon
)



for ds in "${datasets[@]}"; do
  echo "Running guided_ucb_fullspace ablation on ${ds} "
  "$python_bin" experiments/runner.py \
    --dataset "$ds" \
    --method "guided_ucb_fullspace" 
done

