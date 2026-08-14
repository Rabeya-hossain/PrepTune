 # DataPrepUcb (HPO_feb)

HPO over data-preprocessing pipelines. Our method is a **guided UCB cluster search**
(`search/ucb.py::guided_ucb_cluster_search`) that uses EMD/Sinkhorn distances between
transformed training sets to guide the search. The baseline is **RF-BO**
(`search/bayes.py::bayes_rf_search`, run via `--method vanilla_bo`).

This file tells you how to take a new dataset, configure it, benchmark guided UCB vs BO,
decide if it is a "winner", and keep or delete it accordingly.


the diffprep datasets are wall-robot,pbcseq,Uscensus, run or walk, abalone, ada_prior, avila, connect 4 , google,house prices, jungle chess, micro, mozilla,obesity, pol,page block,shuttle, and eeg.
---

## Where things live

- **Repo layout:** this package is `HPO_feb/`. The `data/` folder lives at the *parent*
  of this package: `../data/` (i.e. `<HPO_root>/data/<name>/`). The runner resolves
  dataset and config paths against that parent automatically, so you do **not** copy data
  into `HPO_feb/`.
- **Run everything from the `HPO_feb/` directory** (this folder). Reports are written to
  `HPO_feb/results/` and per-eval histor
  ies to `HPO_feb/plots/`, matching the existing
  files there.
- **Main entry point:** `experiments/runner.py`.
- **Config loader / search-space builder:** `experiments/dataset_config.py`.

## Dataset format

- CSV at `../data/<name>/data.csv`.
- The loader (`data/loaders.py::load_and_prepare`) always treats the **last column** as
  the target and all preceding columns as features. So the target must be the last
  column. (The `"label"` field in `info.json` is documentation only — it is not used to
  select the column.) Labels are label-encoded; rows with a missing target are dropped.
- Categorical columns are imputed + encoded automatically (`cat_imputation`,
  `cat_encoding` in the config).

## Config format — `../data/<name>/info.json`

One JSON object per dataset. Example (`data/arrhytmia/info.json`):

```json
{
  "name": "arrhytmia",
  "dataset": "data/arrhytmia/data.csv",
  "label": "y",
  "model": "logreg",
  "metric": ["acc", "f1", "auc"],
  "split": { "test_size": 0.2, "val_size": 0.2, "cat_imputation": "mode" },
  "pipeline": [
    { "name": "imputation",        "space": ["mean", "mode", "median", 5, 7, 9] },
    { "name": "feature_selection", "space": { "start": 5, "stop": 279, "step": 10 } },
    { "name": "scaler",            "space": ["standard", "minmax", "robust", "maxabs"] }
  ]
}
```

Field notes:
- `dataset` — path **relative to the HPO root**, i.e. `data/<name>/data.csv`.
- `model` — one of: `logreg`, `rf`, `mlp2_relu100`, `torch_nn2_relu100`, `categoricalNB`.
  Default `logreg`.
- `metric` — string or list. Aliases normalize: `acc`→accuracy, `f1`→f1, `auc`→auc.
  When it is a list, each metric is searched and reported separately. The **acc** metric
  is the primary metric used for the winner decision (see below).
- `split.test_size` / `split.val_size` default to 0.2; `cat_imputation` ∈
  `mode|dummy|nan|missing`; optional `cat_encoding` ∈ `onehot|label` (default `onehot`).
- `pipeline` — ordered list of operators; the cartesian product of all operator values
  forms the search space. Each item is `{ "name": <op>, "space": <spec> }` where `space`
  is either a list of values, a range `{ "start", "stop", "step", "inclusive"? }`, or a
  dict of named sub-params (each itself a list/range) that gets expanded combinatorially.
- Available operators (`pipeline/registry.py`): `identity`, `imputation`, `scaler`,
  `kbins`, `discretizer`, `quantile`, `feature_selection`, `zscore`, `outlier_cleaner`
  (aka `cleaning_outliers`), `pca`, `smote`, `polynomialfeatures`, `randomtreesembedding`,
  `variancethreshold`. but any operator can be added

---

## End-to-end workflow for a dataset `<name>`

Do this for each dataset you are asked to process. **All commands run from `HPO_feb/`.**

### 1. Confirm/author the config
- Ensure `../data/<name>/data.csv` exists with the target as the last column.
- Write `../data/<name>/info.json` following the format above. If a config already exists,
  reuse it; otherwise create one (pick a sensible model, metric list, and a small
  parameter-sweep pipeline).

### 2. Run guided UCB (our method)
```bash
python experiments/runner.py --dataset <name> --method guided_ucb
```
→ writes `results/<name>_guideducb_summary.txt`. For each metric this reports a
**`Best test score (<metric>)`** line.

### 3. Run BO baseline over 10 runs
```bash
python experiments/runner.py --dataset <name> --method bo --bo-runs 10
```
→ writes `results/<name>_bo_summary.txt`. For each metric this reports an
**`Average test score (<metric>)`** line (averaged over the 10 seeded runs).

Keep `--seed`, `--budget`, and split settings identical across both methods (defaults are
fine: `--budget 6`). Only `--bo-runs 10` is specific to the BO step.

### 4. Decide the winner
Parse both summary files. For the **primary metric** (accuracy)


- `ucb_test`  = guided UCB `Best test score`
- `bo_test`   = BO `Average test score` over the 10 runs

**The dataset is a WINNER if `ucb_test > bo_test`.**

If the config lists multiple metrics, report the comparison for every metric, but base the
keep/delete decision on the primary metric unless the user says otherwise.

### 5. Keep or delete
- **Winner →** keep it. Leave `../data/<name>/` and both summary files in place. Report the
  per-metric numbers and the margin `ucb_test - bo_test`.
- **Not a winner →** delete the dataset: remove the directory `../data/<name>/`
  (the `data.csv` and `info.json`). Tell the user it was dropped and show the numbers that
  led to that decision. Do not delete other datasets.
- you should look for other datasets that are already not present in the data folder. first try to understnad what will work better for the ucb method then find those datases 

### 6. Report
Summarize: dataset, model, metric(s), `ucb_test` vs `bo_test` per metric, the winner
verdict, and whether the dataset was kept or deleted.

---

## Already-tried datasets — DO NOT re-process these (analysis 2026-06-04)

This is a ledger of every dataset already benchmarked so we stop re-running the same ones.
Variants suffixed `_kbx` / `_kbXL` / `_fsx` / `_kb` / `_z` are re-binned/re-spaced copies of
the same base dataset, not new datasets.

### The real bar: beat BOTH `BO` AND `ctxpipe` AND Diffprep on accuracy

Where the baselines actually live (use these, not `results_summary.csv` which only has 9 rows):
- **ctxpipe** (real, logreg/3linear): `../baselines/ctxpipe/exp/ctxpipe-3linear/result/logisticregressionresult.txt`
  — TSV, col2=dataset, col4=test acc (`-1` = failed). Covers ~47 datasets.
- **diffprep_fix**: `../baselines/DiffPrep/result/diffprep_fix/<ds>/run_summary.json` →
  `performance.best_test_acc`. Covers ~32 datasets.
- **guided_ucb**: `HPO_feb/results/<ds>_guideducb*_summary*.txt` → `Best test score (accuracy)`.

**Confirmed winners — guided_ucb > BOTH diffprep_fix AND ctxpipe (accuracy), 2026-06-04.**
IMPORTANT diffprep parse note: read `best_test_acc` from `result.json` OR `run_summary.json`
in each diffprep dir (most dirs only have `result.json`) — 11 winners, not 9:

| dataset | decisive param | ucb | diffprep | ctx | min margin |
|---------|----------------|----:|---------:|----:|-----------:|
| **madelon**      | feature_selection=15/500 + ZS4.5      | 0.823 | 0.598 | 0.548 | +0.225 |
| **vehicle**      | ZS outlier=10.0 + standard scaler     | 0.829 | 0.722 | 0.747 | +0.082 |
| **arrhytmia**    | feature_selection=255 + standard      | 0.813 | 0.722 | 0.736 | +0.077 |
| **google**       | scaler=nqt + feature_selection=38     | 0.649 | 0.629 | 0.590 | +0.019 |
| **microaggregation2** | polynomialfeatures=2 (degree)    | 0.618 | 0.599 | 0.605 | +0.013 |
| **house_prices** | robust/minmax scaler (vs standard)    | 0.938 | 0.921 | 0.812 | +0.017 |
| **scene_z**      | feature_selection=73 (smallest)       | 0.929 | 0.923 | 0.882 | +0.006 |
| **pc1**          | kbins n_bins + ZS outlier sweep       | 0.941 | 0.937 | 0.932 | +0.005 |
| **us_crime**     | ZS=4.0 + feature_selection=25 + robust| 0.945 | 0.942 | 0.920 | +0.003 |
| **texture**      | standard scaler                        | 0.993 | 0.991 | 0.975 | +0.002 |
| **pc4**          | kbins n_bins=12 + ZS                   | 0.911 | 0.911 | 0.877 | +0.000 |

Comfortable over BOTH: madelon, vehicle, arrhytmia (top 3), then google, microaggregation2,
house_prices. Clear over ctxpipe but near-tie on diffprep_fix: scene_z, pc1, us_crime, texture, pc4.
All winners share the profile: **a single swept value (feature_selection count, kbins n_bins,
outlier ZS threshold, or polynomialfeatures degree) creates a sharp accuracy peak** that
ctxpipe's fixed RandomTreesEmbedding/PCA vocab and DiffPrep's differentiable params miss.
Every dataset with both baselines already has a guided_ucb run — no free candidates remain;
new winners require either a new dataset+both-baselines or re-tuning a near-tie's sweep grid.

**Clear LOSERS to the bar (beaten by ctx and/or diffprep):** ilpd, mammography, philippine,
secom, yeast, christine, eeg, adabig, kc2, mozilla4, satimage, wallrobot, winequality, hillvalley
(loses ctx), bioresponse (loses diffprep), diabetes (loses diffprep). Note these REAL ctxpipe
numbers are much stronger than the emulated-ctxpipe estimates in older memory notes.

### What profile beats the bar (where to look next)

Both winners are **high-dimensional (d ≈ 280–500), continuous-heavy** sets where aggressive
**feature_selection / PCA + scaling** produces large accuracy swings that ctxpipe's fixed
learned vocab and DiffPrep's differentiable params miss. `../ctx_gap_results.txt` confirms the
transforms that open gaps over ctxpipe: `std+poly2`, `std+kbestN`, `std+pca95`, `power`,
`robust`, `quantile`. So target NEW datasets that are: many features (≥150, ideally ≥300),
mostly numeric, logreg/accuracy, balanced-ish — and put feature_selection, pca, and
polynomialfeatures in the pipeline. Low-dimensional sets (d<25) mostly lose to ctxpipe.

### Full list already tried (guided_ucb best test acc vs BO avg test acc, accuracy metric)

Strong UCB-over-BO margins (>0.02) — promising candidates to run the diffprep/ctx bar on next:
`christine +0.37`, `madelon +0.15`, `adabig +0.05`, `philippine +0.044`, `ilpd +0.044`,
`arrhytmia +0.036`, `google +0.038`, `theorem +0.018..+0.035`, `mozilla4_kbx +0.029`,
`vehicle_kbx +0.031`, `yeast +0.025`, `pc4 +0.012`, `pc1 +0.020`, `us_crime +0.017`, `fri +0.018`.

Everything already benchmarked (do not redo): Satellite, ada_prior, adabig, arcene, arrhytmia,
banknote, bcancer, bioresponse, christine, climate_crashes, diabetes, eeg, eye_movements, fri,
gina, google, har, hillvalley, house_prices, ilpd, isolet, jasmine, jungle_chess, kc1, kc2,
kddcup, madelon, magic, mammography, mfeat_factors, microaggregation2, mozilla4, nomao, oil,
olivetti, optdigits, pc1, pc2, pc4, philippine, satimage, scene_z, secom, semeion, spambase,
spectrometer, speech, texture, theorem, us_crime, vehicle, wallrobot, waveform, winequality,
yeast (+ their `_kbx/_kbXL/_fsx/_kb/_z` re-binned variants).

Clear UCB losers vs BO (data-prep doesn't help here — skip the family): arcene, hillvalley,
semeion, spambase, secom, speech, gina, isolet, magic, waveform, eye_movements, jasmine,
kc1, microaggregation2.

---

## Hard constraints

- **Never touch git.** Do not run `git add`, `git commit`, `git push`, or any other
  state-changing git command. Do not stage or commit data, configs, results, or plots.
- Only delete the `../data/<name>/` directory of a dataset that loses — never delete code,
  shared folders, or other datasets' data.
- Run from `HPO_feb/`; do not move the `data/` folder into this package.
- Keep budgets/seeds consistent between the guided UCB and BO runs so the comparison is fair. -->





<!-- You are an autonomous data-pipeline optimizer. You are being evaluated as a
baseline against other HPO methods (Bayesian optimization, TPOT, etc.), so
follow this protocol exactly. Your goal is to find the pipeline parameter configuration
that maximizes {{METRIC}} on the dataset below, within the budgets given.

## Inputs

All information you need is in this repository:

1. Data: `data/{{DATASET_NAME}}/data.csv`
   The target column is named by the `label` field in info.json.
   The datasets that needs to be evaluated is madelon, arrhytmia, google, wine_red, christine.

2. Task specification: `data/{{DATASET_NAME}}/info.json`
   - `label`  : name of the target column
   - `model`  : the model to train (use it with default hyperparameters)
   - `metric` : the score to optimize ({{METRIC}})
   - `split`  : how to split the data (`test_size`, `val_size`,
                `cat_imputation` for categorical handling)
   - `pipeline`: the ordered list of operators and their parameter search
                 spaces. This defines the ENTIRE search space. Use only these
                 operators, in this order, and only parameter values from each
                 operator's `space`. A numeric space {start, stop, step} is a
                 grid; a list space is a categorical choice.

3. Operators: implemented in `HPO_feb/TFs/` and resolved by name via
   `TF_REGISTRY` in `HPO_feb/pipeline/registry.py`. To materialize a
   transformed dataset you MUST instantiate the operator classes from this
   registry and apply them to the data. Do not re-implement, approximate, or
   substitute your own versions of any transformation.

## Rules

- Treat this dataset as entirely new. Do not use any prior or memorized
  knowledge of what this dataset is, and do not use the internet. Every
  decision must come only from (a) directly inspecting the data here and
  (b) scores you observe from configurations you run this session. If you
  recognize the dataset, ignore that recognition — no "known-good" settings.
- The operators are black boxes. You may import and apply them through the
  registry, but you must NOT read their source code to infer what they do
  internally. Discover their effects empirically: run configurations, observe
  the resulting scores and the transformed data's shape/statistics.
- You may inspect the raw data freely (read it, compute statistics, plot).
- Fixed evaluation protocol, identical for every configuration:
  * Split the data ONCE into train/validation/test using the `split` settings
    from info.json with random seed {{SEED}}, and reuse that split for all
    evaluations.
  * Fit every operator on the training split only; apply the fitted operator
    to the validation/test splits.
  * Train the model named in info.json with default hyperparameters and score
    {{METRIC}} on the validation split. Validation score drives your search.
  * The test score is computed only once, at the end, for the single best
    configuration.

## Budgets (track both yourself; never exceed either)

- MATERIALIZATION_BUDGET = {{M}}
  Each distinct pipeline configuration you apply to the data counts as one
  materialization. Reusing an already-materialized transformed dataset is free.
- RETRAINING_BUDGET = {{R}}
  Each train+evaluate of the model counts as one retraining, whether it runs
  on a new or a reused materialized dataset.

After every evaluation, log: the configuration, its validation {{METRIC}},
and the running totals (materializations_used / {{M}},
retrainings_used / {{R}}).


## Final report

When you stop, report:
1. The best configuration found, as JSON mapping each operator name to its
   chosen parameter values.
2. Its validation {{METRIC}} and its test {{METRIC}}.
3. Budget usage: materializations_used and retrainings_used.
4. Total wall-clock time spent.
5. A brief search trace: each configuration tried, in order, with its
   validation score. -->
