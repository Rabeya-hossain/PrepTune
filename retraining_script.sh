#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python_bin="${PYTHON_BIN:-python}"
gpt_runs="${GPT_RUNS:-5}"
gpt_reasoning_effort="${GPT_REASONING_EFFORT:-low}"

datasets=(
diabetes130
  
)

if [ "$#" -gt 0 ]; then
  retraining_budgets=("$@")
else
  retraining_budgets=( 20 )
fi

for retraining_budget in "${retraining_budgets[@]}"; do
  bo_initial_sample=$(( (retraining_budget + 2) / 3 ))
  for ds in "${datasets[@]}"; do
    # echo "Running guided_ucb on ${ds} with retraining budget ${retraining_budget}"
    # "$python_bin" experiments/runner.py \
    #   --dataset "$ds" \
    #   --method "guided_ucb" \
    #   --retraining-budget "$retraining_budget" \
    #   --retraining-experiment

    echo "Running vanilla_bo on ${ds} with retraining budget ${retraining_budget}"
    "$python_bin" experiments/runner.py \
      --dataset "$ds" \
      --method "vanilla_bo" \
      --retraining-budget "$retraining_budget" \
      --bo-initial-sample "$bo_initial_sample" \
      --bo-runs 5 \
      --retraining-experiment

    # echo "Running GPT on ${ds} with retraining budget ${retraining_budget}"
    # "$python_bin" experiments/runner.py \
    #   --dataset "$ds" \
    #   --method "gpt" \
    #   --gpt-runs "$gpt_runs" \
    #   --gpt-compact \
    #   --gpt-reasoning-effort "$gpt_reasoning_effort" \
    #   --gpt-sample-once \
    #   --gpt-sample-rows 1 \
    #   --retraining-budget "$retraining_budget" \
    #   --retraining-experiment
  done
done
