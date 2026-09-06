# PrepTune Paper Code

This submission contains PrepTune, a data-preparation hyperparameter
optimization method, and its parameter-space-reduction ablation.

## Methods

- `preptune`: reduces the parameter space using sensitivity information, then
  performs the PrepTune search.
- `parameter_space_reduction_ablation`: runs the same search on the complete
  parameter space, without the reduction step.

PrepTune uses a fixed 300-tree Random Forest to guide parameter selection.

## Directory structure

```text
preptune_paper_code/
├── data/
│   ├── arrhytmia/
│   ├── christine/
│   ├── diabetes130/
│   ├── google/
│   ├── madelon/
│   ├── philippine/
│   ├── vehicle/
│   └── wine_red/
└── preptune/
    ├── TFs/
    ├── data/
    ├── experiments/
    ├── metrics/
    ├── pipeline/
    ├── search/
    ├── README.md
    └── requirements.txt
```

Every bundled dataset directory contains only `data.csv` and `info.json`.
The JSON file defines the dataset path, models, metrics, split settings,
budgets, and preprocessing parameter space.

## Installation

Run the following commands from the directory containing
`preptune_paper_code/`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r preptune_paper_code/preptune/requirements.txt
```

PyTorch must also be installed when running a dataset configuration that uses
the `nn` model.

## Running PrepTune

```bash
python preptune_paper_code/preptune/experiments/runner.py \
  --dataset madelon \
  --method preptune
```

## Running the ablation

```bash
python preptune_paper_code/preptune/experiments/runner.py \
  --dataset madelon \
  --method parameter_space_reduction_ablation
```

The `--dataset` argument accepts a bundled dataset name or a path to an
`info.json` file. Repeat the argument to run multiple datasets:

```bash
python preptune_paper_code/preptune/experiments/runner.py \
  --dataset madelon \
  --dataset vehicle \
  --method preptune
```

## Options

```text
--dataset NAME_OR_CONFIG            Required; repeatable
--method METHOD                     preptune (default) or
                                    parameter_space_reduction_ablation
--budget INTEGER                    Model-evaluation budget
--materialization-budget INTEGER    Pipeline-materialization budget
--emd-threshold FLOAT               Parameter-space-reduction threshold
--initial-clusters INTEGER          Initial cluster count (must currently be 2)
--initial-per-cluster INTEGER       Initial representatives per cluster
--refine-clusters INTEGER           Refinement cluster count (must currently be 2)
--refine-per-cluster INTEGER        Refinement representatives per cluster
--seed INTEGER                      Random seed (default: 42)
--output-dir PATH                   Override the default result directory
```

Run the following command for the authoritative CLI help:

```bash
python preptune_paper_code/preptune/experiments/runner.py --help
```

By default, reports are saved under
`preptune_paper_code/preptune/results/`, regardless of the directory from which
the command is launched. A relative path passed explicitly through
`--output-dir` is resolved from the launch directory.

## Implementation layout

- `experiments/runner.py`: CLI and experiment orchestration.
- `experiments/dataset_config.py`: dataset configuration and search-space
  construction.
- `experiments/sensitivity.py`: PrepTune parameter-space reduction.
- `search/ucb.py`: PrepTune search and Random Forest guidance.
- `search/eval.py`: preprocessing-pipeline evaluation.
- `search/models.py`: supported prediction models and evaluation metrics.
- `metrics/emd.py`: sliced-Wasserstein/EMD distance calculation.
- `pipeline/` and `TFs/`: preprocessing pipeline and transformations.
- `data/loaders.py`: CSV loading, encoding, and dataset splitting.
