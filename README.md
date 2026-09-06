# PrepTune for Data-Preparation HPO

This directory contains only the implementation required for the two proposed
methods:

- `preptune`: parameter-space reduction followed by guided search.
- `parameter_space_reduction_ablation`: the same search over the complete
  parameter space, without the reduction step.

## Setup

Run commands from the parent directory (the directory that contains both
`HPO_feb/` and `data/`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r HPO_feb/requirements.txt
```

PyTorch is required only for configs using the `nn` model. The classifier that
guides parameter selection is always a Random Forest.

Each dataset is represented by `data/<name>/info.json` and its CSV file. The
configuration defines the dataset path, model(s), metric(s), split, budgets, and
pipeline search space.

## Run

```bash
# Guided UCB with sensitivity filtering
python HPO_feb/experiments/runner.py --dataset vehicle --method preptune

# Guided UCB over the full search space
python HPO_feb/experiments/runner.py --dataset vehicle --method parameter_space_reduction_ablation
```

`--dataset` accepts either a dataset name or a path to an `info.json` file and
may be repeated. Results are written to `results/` by default. Use
`python HPO_feb/experiments/runner.py --help` for all search and budget options.

`run_savage_preptune.sh` is retained as the batch launcher for the existing
SAVAGE-separated dataset configurations.

## Source layout

- `experiments/runner.py`: command-line entry point for both methods.
- `experiments/sensitivity.py`: parameter-space reduction used by PrepTune.
- `search/ucb.py`: PrepTune search.
- `search/eval.py` and `search/models.py`: pipeline and model evaluation.
- `data/`, `pipeline/`, and `TFs/`: dataset loading and preprocessing operators.
- `metrics/emd.py`: sliced-Wasserstein/EMD distance calculation.
