#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

datasets=(
  madelon
  mammography
  arrhytmia
  philippine
  yeast
  ilpd
  pc1
  secom
)

if [ "$#" -gt 0 ]; then
  materialization_budgets=("$@")
else
  materialization_budgets=(80 100 120 140 160)
fi

for materialization_budget in "${materialization_budgets[@]}"; do
  for ds in "${datasets[@]}"; do
    echo "Running guided_ucb on ${ds} with materialization budget ${materialization_budget}"
    python experiments/runner.py \
      --dataset "$ds" \
      --method "guided_ucb" \
      --materialization-budget "$materialization_budget"
  done
done
