import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt


# ============================================================
# 1. Read budgets and results automatically
# Zero-evaluation points are excluded
# ============================================================

RESULTS_DIR = Path(__file__).resolve().parent / "results"

dataset_names = {
    "madelon": "Madelon",
    "arrhytmia": "Arrhythmia",
    "christine": "Christine",
    "google": "Google",
    "philippine": "Philippine",
    "vehicle": "Vehicle",
    "wine_red": "Wine-Red",
    "diabetes130": "Diabetes130",
}
models = ("lr", "rf", "nn")

materialization_pattern = re.compile(
    r"^(?P<dataset>.+)_guideducb_summary_m(?P<m_budget>\d+)"
    r"_(?P<model>lr|rf|nn)\.txt$"
)
retraining_pattern = re.compile(
    r"^(?P<dataset>.+)_guideducb_summary_m(?P<m_budget>\d+)"
    r"_r(?P<r_budget>\d+)_(?P<model>lr|rf|nn)\.txt$"
)


def read_accuracy_result(path):
    text = path.read_text(encoding="utf-8")
    accuracy_section = re.search(
        r"(?ms)^Metric \d+: accuracy\s*$"
        r"(?P<section>.*?)(?=^Metric \d+:|\Z)",
        text,
    )
    if accuracy_section is None:
        raise ValueError(f"No accuracy metric section found in {path}")

    section = accuracy_section.group("section")
    evaluations = re.search(r"(?m)^Evaluations:\s*(\d+)\s*$", section)
    test_accuracy = re.search(
        r"(?m)^Best test score \(accuracy\):\s*"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
        section,
    )
    if evaluations is None or test_accuracy is None:
        raise ValueError(f"Missing evaluations or test accuracy in {path}")
    if int(evaluations.group(1)) == 0:
        return None
    return float(test_accuracy.group(1))


def load_results():
    materialization_rows = {}
    retraining_rows = {}

    for path in sorted(RESULTS_DIR.glob("*_guideducb_summary_m*.txt")):
        match = retraining_pattern.fullmatch(path.name)
        if match:
            dataset = match.group("dataset")
            if dataset not in dataset_names:
                continue
            key = (
                match.group("model"),
                dataset,
                int(match.group("r_budget")),
            )
            retraining_rows[key] = read_accuracy_result(path)
            continue

        match = materialization_pattern.fullmatch(path.name)
        if match:
            dataset = match.group("dataset")
            if dataset not in dataset_names:
                continue
            key = (
                match.group("model"),
                dataset,
                int(match.group("m_budget")),
            )
            materialization_rows[key] = read_accuracy_result(path)

    materialization_budgets = sorted(
        {budget for _, _, budget in materialization_rows}
    )
    retraining_budgets = sorted(
        {budget for _, _, budget in retraining_rows}
    )
    if not materialization_budgets:
        raise FileNotFoundError(
            f"No materialization-budget result files found in {RESULTS_DIR}"
        )
    if not retraining_budgets:
        raise FileNotFoundError(
            f"No retraining-budget result files found in {RESULTS_DIR}"
        )

    def build_curves(rows, budgets, study_name):
        curves = {model: {} for model in models}
        missing = []
        for model in models:
            for dataset, display_name in dataset_names.items():
                values = []
                for budget in budgets:
                    value = rows.get((model, dataset, budget))
                    if value is None:
                        missing.append(f"{study_name}: {dataset}/{model}/{budget}")
                    values.append(value)
                curves[model][display_name] = values
        if missing:
            warnings.warn(
                "Missing or zero-evaluation result points:\n  "
                + "\n  ".join(missing),
                stacklevel=2,
            )
        return curves

    return (
        materialization_budgets,
        retraining_budgets,
        build_curves(
            materialization_rows,
            materialization_budgets,
            "materialization",
        ),
        build_curves(retraining_rows, retraining_budgets, "retraining"),
    )


(
    materialization_budgets,
    retraining_budgets,
    materialization_results,
    retraining_results,
) = load_results()

lr_materialization = materialization_results["lr"]
lr_retraining = retraining_results["lr"]
rf_materialization = materialization_results["rf"]
rf_retraining = retraining_results["rf"]
nn_materialization = materialization_results["nn"]
nn_retraining = retraining_results["nn"]


# ============================================================
# 5. Consistent styles for datasets
# ============================================================

dataset_order = [
    "Madelon",
    "Arrhythmia",
    "Christine",
    "Google",
    "Philippine",
    "Vehicle",
    "Wine-Red",
    "Diabetes130",
]

colors = {
    "Madelon": "#4C72B0",
    "Arrhythmia": "#DD8452",
    "Christine": "#55A868",
    "Google": "#C44E52",
    "Philippine": "#8172B2",
    "Vehicle": "#937860",
    "Wine-Red": "#DA8BC3",
    "Diabetes130": "#7F7F7F",
}

markers = {
    "Madelon": "o",
    "Arrhythmia": "s",
    "Christine": "^",
    "Google": "D",
    "Wine-Red": "v",
    "Philippine": "P",
    "Vehicle": "X",
    "Diabetes130": "*",
}


# ============================================================
# 6. Plotting helper
# ============================================================

def plot_budget_curves(ax, budgets, results):
    for dataset in dataset_order:
        ax.plot(
            budgets,
            results[dataset],
            color=colors[dataset],
            marker=markers[dataset],
            linewidth=1.15,
            markersize=3.1,
            markeredgewidth=0.5,
            label=dataset,
            zorder=3
        )

    ax.set_ylim(0.5,0.9)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticks(budgets)

    ax.tick_params(
        axis="both",
        labelsize=9.0,
        pad=1.5
    )

    ax.grid(
        axis="both",
        linestyle="--",
        linewidth=0.4,
        alpha=0.5,
        zorder=0
    )


# ============================================================
# 7. Create 2 x 3 combined figure
# ============================================================

fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(5.45, 3.30),
    sharey=True
)

# Top row: materialization budget
plot_budget_curves(
    axes[0, 0],
    materialization_budgets,
    lr_materialization
)

plot_budget_curves(
    axes[0, 1],
    materialization_budgets,
    rf_materialization
)

plot_budget_curves(
    axes[0, 2],
    materialization_budgets,
    nn_materialization
)
# Tilt x-tick labels of the top row
for ax in axes[0, :]:
    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

# Bottom row: retraining budget
plot_budget_curves(
    axes[1, 0],
    retraining_budgets,
    lr_retraining
)

plot_budget_curves(
    axes[1, 1],
    retraining_budgets,
    rf_retraining
)

plot_budget_curves(
    axes[1, 2],
    retraining_budgets,
    nn_retraining
)


# ============================================================
# 8. Column titles: model names shown only once
# ============================================================

model_titles = [
    "Logistic Regression",
    "Random Forest",
    "Neural Network",
]

for col, title in enumerate(model_titles):
    axes[0, col].set_title(
        title,
        fontsize=9.0,
        # fontweight="bold",
        pad=4
    )


# ============================================================
# 9. Panel labels
# ============================================================

panel_labels = [
    "(a)", "(b)", "(c)",
    "(d)", "(e)", "(f)"
]


# ============================================================
# Column titles: model names
# ============================================================

model_titles = [
    "Logistic Regression",
    "Random Forest",
    "Neural Network",
]

for col, title in enumerate(model_titles):
    axes[0, col].set_title(
        title,
        fontsize=9.0,
        # fontweight="bold",
        pad=4
    )


# ============================================================
# Show y-axis labels only in the first column
# ============================================================

for row in range(2):
    for col in range(1, 3):
        axes[row, col].tick_params(labelleft=False)


# ============================================================
# Shared y-axis label
# ============================================================

fig.supylabel(
    "Accuracy",
    fontsize=9.0,
    # fontweight="bold",
    x=0.018
)


# ============================================================
# Compact layout
# Do not call tight_layout() afterward.
# ============================================================

fig.subplots_adjust(
    left=0.09,
    right=0.99,
    top=0.91,
    bottom=0.19,     # was 0.27 -> reduces empty space above legend
    wspace=0.08,
    hspace=0.70      # was 0.82 -> brings row 1 and row 2 closer
)

fig.canvas.draw()


# ============================================================
# Panel labels below the plots
# ============================================================

top_panel_labels = ["(a)", "(b)", "(c)"]
bottom_panel_labels = ["(d)", "(e)", "(f)"]

top_row_bottom = min(
    axes[0, col].get_position().y0
    for col in range(3)
)

bottom_row_bottom = min(
    axes[1, col].get_position().y0
    for col in range(3)
)

# Panel labels closer to plots
top_panel_label_offset = 0.105
bottom_panel_label_offset = 0.070
top_xlabel_offset = 0.14
bottom_xlabel_offset = 0.10

for col, label in enumerate(top_panel_labels):
    box = axes[0, col].get_position()
    center_x = (box.x0 + box.x1) / 2

    fig.text(
        center_x,
        top_row_bottom - top_panel_label_offset,
        label,
        ha="center",
        va="top",
        fontsize=9.0,
        # fontweight="bold"
    )

for col, label in enumerate(bottom_panel_labels):
    box = axes[1, col].get_position()
    center_x = (box.x0 + box.x1) / 2

    fig.text(
        center_x,
        bottom_row_bottom - bottom_panel_label_offset,
        label,
        ha="center",
        va="top",
        fontsize=9.0,
        # fontweight="bold"
    )


# ============================================================
# One shared x-axis label for each row
# ============================================================

fig.text(
    0.54,
    top_row_bottom - top_xlabel_offset,
    "Materialization Budget",
    ha="center",
    va="top",
    fontsize=9.0,
    # fontweight="bold"
)

fig.text(
    0.54,
    bottom_row_bottom - bottom_xlabel_offset,
    "Retraining Budget",
    ha="center",
    va="top",
    fontsize=9.0,
    # fontweight="bold"
)


# ============================================================
# One compact common legend
# ============================================================

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.07),   # closer to bottom
    ncol=4,
    frameon=False,
    fontsize=9.0,
    handlelength=1.25,
    handletextpad=0.30,
    columnspacing=0.65,
    borderaxespad=0.0
)


# ============================================================
# Save
# ============================================================

fig.savefig(
    "parameter_study.pdf",
    bbox_inches="tight",
    pad_inches = 0.0
)

fig.savefig(
    "combined_parameter_study.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
