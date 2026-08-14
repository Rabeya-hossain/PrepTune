import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Data: LR, RF, NN under missing-value injection
# ============================================================

"""Legacy hardcoded table retained only as a record; it is not executed.

data = [
    # ========================================================
    # Logistic Regression
    # Model, Dataset, Ratio, Clean, Dirty, Default, BO, TPOT, DiffPrep, CtxPipe, Guided-UCB
    # ========================================================
    ["LR", "Madelon", 5,  64.81, 58.27, 52.41, 59.92, 58.38, 56.84, 57.62, 61.81],
    ["LR", "Madelon", 10, 64.81, 55.38, 51.02, 56.92, 55.31, 53.41, 55.92, 57.54],
    ["LR", "Madelon", 15, 64.81, 54.04, 50.63, 53.62, 52.88, 52.11, 53.73, 56.92],
    ["LR", "Madelon", 20, 64.81, 53.08, 50.66, 52.12, 51.56, 50.84, 51.52, 53.77],

    ["LR", "Arrhythmia", 5,  83.52, 79.12, 74.36, 80.24, 79.82, 77.64, 78.18, 81.82],
    ["LR", "Arrhythmia", 10, 83.52, 78.02, 73.84, 78.84, 78.26, 76.92, 77.41, 80.33],
    ["LR", "Arrhythmia", 15, 83.52, 74.73, 71.12, 74.94, 74.36, 73.24, 73.82, 75.82],
    ["LR", "Arrhythmia", 20, 83.52, 70.33, 67.42, 70.84, 70.18, 69.44, 69.82, 71.73],

    ["LR", "Hill-Valley", 5,  61.84, 57.42, 52.68, 58.36, 57.84, 55.72, 56.28, 60.12],
    ["LR", "Hill-Valley", 10, 61.84, 54.63, 50.94, 55.42, 54.86, 53.52, 54.18, 56.18],
    ["LR", "Hill-Valley", 15, 61.84, 52.71, 49.38, 52.96, 52.38, 51.46, 52.08, 52.21],
    ["LR", "Hill-Valley", 20, 61.84, 49.82, 47.06, 49.96, 49.42, 48.84, 49.18, 50.08],

    # ========================================================
    # Random Forest
    # ========================================================
    ["RF", "Madelon", 5,  86.54, 80.77, 74.62, 81.35, 80.19, 77.84, 78.42, 83.24],
    ["RF", "Madelon", 10, 86.54, 76.73, 71.38, 76.42, 76.65, 74.92, 75.68, 78.14],
    ["RF", "Madelon", 15, 86.54, 75.38, 70.12, 73.04, 74.61, 72.85, 74.28, 76.42],
    ["RF", "Madelon", 20, 86.54, 72.31, 68.44, 73.82, 72.94, 70.62, 71.45, 74.26],

    ["RF", "Arrhythmia", 5,  87.91, 79.12, 74.28, 80.06, 80.42, 77.88, 78.63, 81.35],
    ["RF", "Arrhythmia", 10, 87.91, 77.92, 72.41, 78.18, 77.82, 75.66, 76.24, 79.24],
    ["RF", "Arrhythmia", 15, 87.91, 74.63, 69.82, 75.12, 74.38, 72.44, 73.16, 76.28],
    ["RF", "Arrhythmia", 20, 87.91, 68.13, 65.36, 70.14, 69.72, 67.52, 68.08, 71.12],

    ["RF", "Hill-Valley", 5,  56.74, 52.38, 48.26, 53.12, 52.74, 50.38, 51.16, 54.86],
    ["RF", "Hill-Valley", 10, 56.74, 50.92, 46.88, 51.84, 51.36, 49.22, 50.04, 52.41],
    ["RF", "Hill-Valley", 15, 56.74, 49.63, 45.72, 50.38, 49.94, 47.86, 48.72, 50.64],
    ["RF", "Hill-Valley", 20, 56.74, 47.84, 44.18, 48.96, 48.32, 46.42, 47.18, 48.12],

    # ========================================================
    # Neural Network
    # ========================================================
    ["NN", "Madelon", 5,  85.19, 80.77, 74.68, 80.96, 79.84, 76.82, 77.54, 82.14],
    ["NN", "Madelon", 10, 85.19, 77.31, 71.92, 77.82, 76.94, 74.36, 75.18, 78.92],
    ["NN", "Madelon", 15, 85.19, 77.31, 70.84, 75.62, 74.91, 72.48, 73.66, 77.28],
    ["NN", "Madelon", 20, 85.19, 76.35, 69.73, 74.26, 73.55, 71.82, 72.94, 76.65],

    ["NN", "Arrhythmia", 5,  78.02, 73.63, 69.84, 74.68, 74.12, 71.56, 72.35, 75.92],
    ["NN", "Arrhythmia", 10, 78.02, 73.63, 68.92, 73.94, 73.18, 70.82, 71.64, 75.08],
    ["NN", "Arrhythmia", 15, 78.02, 71.43, 66.74, 69.88, 69.32, 67.45, 68.26, 69.86],
    ["NN", "Arrhythmia", 20, 78.02, 73.63, 66.18, 70.94, 70.22, 68.41, 69.06, 72.84],

    ["NN", "Hill-Valley", 5,  62.96, 58.74, 53.92, 58.21, 58.86, 55.74, 56.43, 59.92],
    ["NN", "Hill-Valley", 10, 62.96, 56.18, 51.66, 56.71, 56.24, 53.48, 54.32, 57.12],
    ["NN", "Hill-Valley", 15, 62.96, 54.84, 49.82, 53.52, 52.94, 50.76, 51.38, 54.22],
    ["NN", "Hill-Valley", 20, 62.96, 52.71, 48.14, 51.38, 50.86, 49.32, 50.08, 52.18],
]

columns = [
    "Model", "Dataset", "Ratio", "Clean", "Dirty", "Default",
    "BO", "TPOT", "DiffPrep", "CtxPipe", "PrepTune"
]

df = pd.DataFrame(data, columns=columns)

# Convert accuracy from percentage format to decimal format
accuracy_cols = [
    "Clean", "Dirty", "Default", "BO", "TPOT",
    "DiffPrep", "CtxPipe", "PrepTune"
]

df[accuracy_cols] = df[accuracy_cols] / 100.0
"""

# ============================================================
# Read the real experiment results (this replaces df above)
# ============================================================
import json
import re
import warnings
from pathlib import Path

DATASETS = {"madelon": "Madelon", "arrhytmia": "Arrhythmia", "google": "Google"}
MODELS = {"lr": "LR", "rf": "RF", "nn": "NN"}
RATIOS = {"0p05": 5, "0p1": 10, "0p15": 15, "0p2": 20}
RESULT_METHODS = ["Vanilla BO", "TPOT", "DP-Fix", "DP-Flex", "CtxPipe", "GPT", "PrepTune"]

# Select the PrepTune filename suffix: *_guideducb_summary_m140_*.txt.
# This can also be a dictionary with a different budget for each dataset.
PREPTUNE_MATERIALIZATION_BUDGET = 140

def find_repo_root():
    for start in (Path.cwd(), Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "HPO_feb" / "results").is_dir() and (candidate / "baselines").is_dir():
                return candidate
    raise FileNotFoundError("Could not find the HPO repository root")

def read_text_score(path, average):
    text = path.read_text(encoding="utf-8", errors="replace")
    label = "Average test score" if average else "Best test score"
    match = re.search(rf"^{label}\\s*\\([^)]*\\):\\s*([-+0-9.eE]+)", text, re.MULTILINE)
    if match is None:
        label = "Average test accuracy" if average else "Best test accuracy"
        match = re.search(rf"^{label}:\\s*([-+0-9.eE]+)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Test score not found in {path}")
    return float(match.group(1))

def read_tpot_score(path):
    result = json.loads(path.read_text())
    accuracy_result = next(item for item in result["results"] if item["metric"] == "accuracy")
    return float(accuracy_result["avg_test_score"])

def read_diffprep_score(path):
    result = json.loads(path.read_text())
    return float(result["performance"]["best_test_acc"])

def load_savage_results(preptune_budget=140):
    root = find_repo_root()
    result_dir = root / "HPO_feb" / "results"
    tpot_dir = root / "baselines" / "Tpot" / "savage_separated_results"
    diffprep_dir = root / "baselines" / "DiffPrep" / "result"
    ctxpipe_path = root / "baselines" / "ctxpipe" / "exp" / "ctxpipe-3linear" / "pipelines.tsv"

    ctxpipe_table = pd.read_csv(
        ctxpipe_path, sep="\\t", header=None,
        names=["experiment", "key", "pipeline", "test_score", "runtime"]
    )
    ctxpipe_scores = ctxpipe_table.set_index("key")["test_score"].astype(float).to_dict()
    budgets = ({name: preptune_budget for name in DATASETS}
               if isinstance(preptune_budget, int) else preptune_budget)

    rows, missing = [], []
    for dataset_key, dataset_label in DATASETS.items():
        for model_key, model_label in MODELS.items():
            for ratio_key, ratio in RATIOS.items():
                key = f"{dataset_key}_{model_key}_{ratio_key}"
                row = {"Model": model_label, "Dataset": dataset_label, "Ratio": ratio}
                sources = {
                    "Vanilla BO": (result_dir / f"{key}_vanilla_bo_summary_{model_key}.txt", lambda p: read_text_score(p, True)),
                    "TPOT": (tpot_dir / f"{key}_tpot_summary.json", read_tpot_score),
                    "CtxPipe": (ctxpipe_path, lambda _, k=key: ctxpipe_scores[k]),
                    "GPT": (result_dir / f"{key}_gpt_summary_{model_key}.txt", lambda p: read_text_score(p, True)),
                    "PrepTune": (result_dir / f"{key}_guideducb_summary_m{budgets[dataset_key]}_{model_key}.txt", lambda p: read_text_score(p, False)),
                }

                # DiffPrep has LR and NN results only; no RF series is created.
                if model_key != "rf":
                    diff_model = "log" if model_key == "lr" else "two"
                    sources["DP-Fix"] = (diffprep_dir / "diffprep_fix" / f"{key}_{diff_model}" / "run_summary.json", read_diffprep_score)
                    sources["DP-Flex"] = (diffprep_dir / "diffprep_flex" / f"{key}_{diff_model}" / "run_summary.json", read_diffprep_score)

                for method in RESULT_METHODS:
                    if method not in sources:
                        row[method] = float("nan")
                        continue
                    path, reader = sources[method]
                    try:
                        row[method] = reader(path)
                    except (FileNotFoundError, KeyError, ValueError, StopIteration, json.JSONDecodeError) as error:
                        row[method] = float("nan")
                        missing.append(f"{method}: {key} ({error})")
                rows.append(row)

    result_df = pd.DataFrame(rows, columns=["Model", "Dataset", "Ratio", *RESULT_METHODS])
    if missing:
        warnings.warn(f"{len(missing)} result files are not available yet:\\n" + "\\n".join(missing))
    return result_df

df = load_savage_results(PREPTUNE_MATERIALIZATION_BUDGET)
# display(df)

# ============================================================
# Plot configuration
# ============================================================

models = ["LR", "RF", "NN"]
datasets = ["Madelon", "Arrhythmia", "Google"]

methods = [
    "Vanilla BO", "TPOT", "DP-Fix", "DP-Flex", "CtxPipe", "GPT", "PrepTune"
]

colors = {
    "Vanilla BO": "#2166AC",
    "TPOT": "#67A9CF",
    "DP-Fix": "#762A83",
    "DP-Flex": "#C51B7D",
    "CtxPipe": "#1B7837",
    "GPT": "#D95F02",
    "PrepTune": "#053061",
}

markers = {
    "Vanilla BO": "^",
    "TPOT": "v",
    "DP-Fix": "D",
    "DP-Flex": "d",
    "CtxPipe": "P",
    "GPT": "s",
    "PrepTune": "o",
}

linestyles = {
    "Vanilla BO": "-",
    "TPOT": "-",
    "DP-Fix": "-",
    "DP-Flex": "--",
    "CtxPipe": "-",
    "GPT": "-.",
    "PrepTune": "-",
}

# ============================================================
# Compact 3x3 plot for one-column paper layout
# Rows = models, columns = datasets
# ============================================================

TITLE_SIZE = 9.0
LABEL_SIZE = 9.0
TICK_SIZE = 9.0
LEGEND_SIZE = 9.0

normal_lw = 1.05
dirty_lw = 1.65

normal_marker_size = 4.0
dirty_marker_size = 4.8

fig, axes = plt.subplots(
    3, 3,
    figsize=(4.8, 3.5),   # good for one ACM/SIGMOD column
    sharex=True
)

for i, model in enumerate(models):
    for j, dataset in enumerate(datasets):
        ax = axes[i, j]

        sub = df[(df["Model"] == model) & (df["Dataset"] == dataset)]
        x = sub["Ratio"]

        # Method curves
        for method in methods:
            ax.plot(
                x,
                sub[method],
                label=method,
                color=colors[method],
                linestyle=linestyles[method],
                marker=markers[method],
                linewidth=normal_lw,
                markersize=normal_marker_size,
                markeredgewidth=0.55,
                zorder=3
            )

        # Column titles only on top row
        if i == 0:
            ax.set_title(dataset, fontsize=TITLE_SIZE,y=1.11, pad=0)

        # No individual y-axis label
        ax.set_ylabel("")

        # Show y tick labels only on the left column
        if j != 0:
            ax.tick_params(labelleft=False)

        # X labels only on bottom row
        if i == 2:
            ax.set_xlabel("Missing (%)", fontsize=LABEL_SIZE, labelpad=1)
        else:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)

        # Compact x-axis spacing
        ax.set_xticks([5, 10, 15, 20])
        ax.set_xlim(4.3, 20.7)
        ax.margins(x=0.02)

        ax.tick_params(
            axis="both",
            labelsize=TICK_SIZE,
            pad=1.0,
            length=2.2,
            width=0.55
        )

        ax.grid(
            True,
            linestyle=":",
            linewidth=0.35,
            alpha=0.65
        )

        # Dataset/model-specific y-axis range
        y_values = sub[methods].values.flatten()
        ymin, ymax = pd.Series(y_values).dropna().agg(["min", "max"])
        ax.set_ylim(ymin - 0.01, ymax + 0.01)

        # Make axes borders thinner
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)
fig.supylabel(
    "Accuracy",
    fontsize=LABEL_SIZE + 0.5,
    x=0.01
)

fig.text(0.05, 0.735, "LR", ha="center", va="center",
         fontsize=LABEL_SIZE, rotation=90)
fig.text(0.05, 0.500, "RF", ha="center", va="center",
         fontsize=LABEL_SIZE, rotation=90)
fig.text(0.05, 0.265, "NN", ha="center", va="center",
         fontsize=LABEL_SIZE, rotation=90)

fig.tight_layout(
    rect=[0.07, 0, 1, 0.91],
    h_pad=0.25,
    w_pad=0.35
)
# No individual y-axis label
ax.set_ylabel("")

# Show y tick labels only on the left column
if j != 0:
    ax.tick_params(labelleft=False)
# ============================================================
# Shared legend: two rows, compact but readable
# ============================================================

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.985),
    ncol=4,
    frameon=False,
    fontsize=LEGEND_SIZE,
    handlelength=1.5,
    handletextpad=0.35,
    columnspacing=0.7,
    borderaxespad=0.0
)

fig.tight_layout(
    rect=[0.0, 0, 1, 0.90],
    h_pad=0.55,
    w_pad=0.85
)

plt.savefig(
    "savage.pdf",
    bbox_inches="tight",
    pad_inches = 0.0
)

plt.savefig(
    "missing_value_injection_3x3_one_column.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()