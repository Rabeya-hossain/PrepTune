from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import FuncFormatter, LogLocator


# The notebook works when started from either the repository root or HPO_feb/.
RESULTS_DIR = next(
    path for path in (Path("collected_results"), Path("../collected_results"))
    if path.is_dir()
)
OUTPUT_DIR = Path(".")

MODEL_LABELS = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "nn": "Neural Network",
}
METHOD_LABELS = {
    "DiffPrep Fix": "DP-Fix",
    "DiffPrep Flex": "DP-Flex",
    "ctxpipe": "CtxPipe",
    "Vanilla BO": "BO",
    "Guided UCB": "PrepTune",
}
METHOD_COLORS = {
    "DiffPrep Fix": "#C44E52",
    "DiffPrep Flex": "#DD8452",
    "ctxpipe": "#8172B2",
    "TPOT": "#55A868",
    "Vanilla BO": "#4C72B0",
    "GPT": "#CCB974",
    "Guided UCB": "#64B5CD",
}
EXCLUDED_METHODS = {"Guided UCB Fullspace"}
DATASET_LABELS = {
    "madelon": "MDL",
    "arrhytmia": "ARR",
    "christine": "CHR",
    "google": "GGL",
    "wine_red": "WNR",
    "vehicle": "VCL",
    "philippine": "PLN",
    "diabetes130": "D130",
}
FONT_SIZE = 19


def load_runtime_tables(results_dir):
    """Return {model: runtime table} for every discovered runtime CSV."""
    tables = {}
    for csv_path in sorted(results_dir.glob("*_runtime.csv")):
        model = csv_path.stem.removesuffix("_runtime")
        table = pd.read_csv(csv_path, na_values=["NA", "N/A", ""])

        if "dataset" not in table.columns:
            raise ValueError(f"{csv_path} must contain a 'dataset' column")
        if table["dataset"].duplicated().any():
            duplicates = table.loc[table["dataset"].duplicated(), "dataset"].tolist()
            raise ValueError(f"Duplicate datasets in {csv_path}: {duplicates}")

        table = table.set_index("dataset")
        table.index.name = "Dataset"
        table = table.drop(
            columns=[method for method in EXCLUDED_METHODS if method in table.columns]
        )
        table = table.apply(pd.to_numeric, errors="coerce")
        table = table.dropna(axis="columns", how="all")
        if table.empty:
            raise ValueError(f"No numeric runtime values found in {csv_path}")
        if (table <= 0).any().any():
            raise ValueError(f"Log-scale runtimes must be positive in {csv_path}")

        tables[model] = table

    if not tables:
        raise FileNotFoundError(f"No *_runtime.csv files found in {results_dir.resolve()}")
    return tables


def plot_runtime_table(table, model, output_dir=OUTPUT_DIR):
    """Plot one model's runtime table and save PDF and PNG versions."""
    datasets = table.index.tolist()
    methods = table.columns.tolist()
    x = np.arange(len(datasets))
    group_width = 0.82
    bar_width = group_width / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * bar_width

    fig_width = max(10.5, 1.35 * len(datasets))
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))

    fallback_colors = plt.colormaps["tab10"].colors
    for i, method in enumerate(methods):
        ax.bar(
            x + offsets[i],
            table[method].to_numpy(),
            width=bar_width,
            color=METHOD_COLORS.get(method, fallback_colors[i % len(fallback_colors)]),
            edgecolor="black",
            linewidth=0.45,
            label=METHOD_LABELS.get(method, method),
            zorder=3,
        )

    finite_values = table.to_numpy()[np.isfinite(table.to_numpy())]
    lower = 10 ** math.floor(math.log10(finite_values.min()))
    upper = finite_values.max() * 1.25
    if lower >= upper:
        upper = lower * 10

    ax.set_yscale("log")
    ax.set_ylim(lower * 0.8, upper)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [DATASET_LABELS.get(str(dataset).lower(), str(dataset)) for dataset in datasets],
        fontsize=FONT_SIZE,
    )
    ax.set_xlim(-0.6, len(datasets) - 0.4)
    ax.set_xlabel("Dataset", fontsize=FONT_SIZE, labelpad=8)
    ax.set_ylabel("Running Time (s, log scale)", fontsize=FONT_SIZE, labelpad=8)
    ax.tick_params(axis="y", labelsize=FONT_SIZE)
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.7, alpha=0.65, zorder=0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(methods),
        frameon=False,
        fontsize=FONT_SIZE,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"runtime_comparison_{model}.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / f"runtime_comparison_{model}.png",
        dpi=300,
        bbox_inches="tight",
    )
    return fig, ax


runtime_tables = load_runtime_tables(RESULTS_DIR)

for model, runtime_table in runtime_tables.items():
    print(f"{MODEL_LABELS.get(model, model.upper())} runtime (seconds)")
    display(runtime_table)
    plot_runtime_table(runtime_table, model)
    plt.show()
