from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib
import numpy as np

from HPO_feb.metrics.emd import max_feature_emd
from HPO_feb.search.eval import SearchEvaluator

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _dataset_tag(path: str) -> str:
    p = Path(path)
    return p.parent.name if p.parent.name else p.stem


def _safe_name(text: str) -> str:
    out = []
    for ch in str(text):
        if ch.isalnum() or ch in {"_", "-", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "op"


def _extract_operator_values(search_space: Sequence[Sequence]) -> List[List]:
    n_ops = len(search_space[0])
    values_by_idx: List[List] = [[] for _ in range(n_ops)]
    seen = [set() for _ in range(n_ops)]

    for point in search_space:
        if len(point) != n_ops:
            raise ValueError("All points in search_space must have the same number of operators.")
        for i, (_, param) in enumerate(point):
            key = repr(param)
            if key in seen[i]:
                continue
            seen[i].add(key)
            values_by_idx[i].append(param)
    return values_by_idx


def _build_variant_point(base_point: Sequence, op_idx: int, new_param):
    point = []
    for i, (op_name, param) in enumerate(base_point):
        point.append((op_name, new_param if i == op_idx else param))
    return point


def _build_two_variant_point(base_point: Sequence, op_i: int, val_i, op_j: int, val_j):
    point = []
    for idx, (op_name, param) in enumerate(base_point):
        if idx == op_i:
            point.append((op_name, val_i))
        elif idx == op_j:
            point.append((op_name, val_j))
        else:
            point.append((op_name, param))
    return point


def _limit_values(values: Sequence, max_values: int | None):
    values = list(values)
    if max_values is None or max_values <= 0 or len(values) <= max_values:
        return values
    idx = np.linspace(0, len(values) - 1, int(max_values), dtype=int)
    return [values[i] for i in idx]


def _is_all_numeric(values: Sequence) -> bool:
    for v in values:
        if isinstance(v, bool):
            return False
        if not isinstance(v, (int, float, np.integer, np.floating)):
            return False
    return True


def _select_valid_base_point(
    search_space: Sequence[Sequence],
    evaluator: SearchEvaluator,
    random_state: int,
):
    rng = np.random.default_rng(random_state)
    order = np.arange(len(search_space))
    rng.shuffle(order)
    failure_examples = []

    for idx in order.tolist():
        point = list(search_space[int(idx)])
        try:
            ctx = evaluator.transform(point)
        except Exception as exc:
            if len(failure_examples) < 5:
                failure_examples.append(
                    {
                        "index": int(idx),
                        "point": point,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
            continue
        if ctx is not None:
            return int(idx), point, np.asarray(ctx["Xtr"])

        if len(failure_examples) < 5:
            failure_examples.append(
                {
                    "index": int(idx),
                    "point": point,
                    "reason": "transform returned None",
                }
            )

    raise ValueError(
        "No valid base point found in search_space for this dataset/model. "
        f"Example failures: {failure_examples}"
    )


def filter_search_space_by_adjacent_sensitivity(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
    cat_encoding="onehot",
    metric="accuracy",
    emd_threshold: float = 0.1,
    random_extra_min: int = 2,
    random_extra_max: int = 3,
) -> Dict[str, Any]:
    search_space = list(search_space)
    if not search_space:
        raise ValueError("search_space is empty.")

    rng = np.random.default_rng(random_state)
    evaluator = SearchEvaluator.from_dataset(
        dataset,
        model_spec,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cat_imputation=cat_imputation,
        cat_encoding=cat_encoding,
        metric=metric,
    )
    metric_name = str(evaluator.metric)

    try:
        base_idx, base_point, _ = _select_valid_base_point(search_space, evaluator, random_state)
    except ValueError as exc:
        return {
            "dataset": str(dataset),
            "metric_name": metric_name,
            "base_point_index": None,
            "base_point": None,
            "original_size": len(search_space),
            "filtered_size": len(search_space),
            "used_original_space": True,
            "selected_by_operator": [],
            "search_space": list(search_space),
            "filter_skipped_reason": str(exc),
        }
    values_by_idx = _extract_operator_values(search_space)

    selected_by_operator: List[Dict[str, Any]] = []
    selected_keys_by_idx: List[set] = []

    for op_idx, values in enumerate(values_by_idx):
        op_name = str(base_point[op_idx][0])

        points = []
        transformed = []
        for param in values:
            p = _build_variant_point(base_point, op_idx, param)
            ctx = evaluator.transform(p)
            Xtr = None if ctx is None else np.asarray(ctx["Xtr"])
            points.append((param, p))
            transformed.append(Xtr)

        numeric_values = [p[0] for p in points]
        is_numeric = _is_all_numeric(numeric_values)
        if is_numeric:
            order = np.argsort(np.asarray([float(v) for v in numeric_values]))
            ordered_idx = [int(i) for i in order]
        else:
            ordered_idx = list(range(len(points)))

        adjacent_meta = []
        raw_emd_values = []
        for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:]):
            left_X = transformed[left_i]
            right_X = transformed[right_i]
            if left_X is None or right_X is None:
                emd = math.nan
            else:
                emd = float(max_feature_emd(left_X, right_X))

            adjacent_meta.append((left_i, right_i, emd))
            if not math.isnan(emd):
                raw_emd_values.append(emd)
        print("raw emd values of the operator: ", op_name, raw_emd_values)

        selected_from_pairs = set()
        if raw_emd_values:
            emd_min = float(min(raw_emd_values))
            emd_max = float(max(raw_emd_values))

            for left_i, right_i, emd in adjacent_meta:
                if math.isnan(emd):
                    continue
                if emd_max > emd_min:
                    norm_emd = (emd - emd_min) / (emd_max - emd_min)
                else:
                    norm_emd = 0.0
                if norm_emd > float(emd_threshold):
                    selected_from_pairs.add(repr(points[left_i][0]))
                    selected_from_pairs.add(repr(points[right_i][0]))

        all_keys_in_order = [repr(points[i][0]) for i in ordered_idx]
        remaining_keys = [k for k in all_keys_in_order if k not in selected_from_pairs]

        low = max(int(random_extra_min), 0)
        high = max(int(random_extra_max), low)
        n_extra_target = int(rng.integers(low, high + 1))
        n_extra = min(n_extra_target, len(remaining_keys))
        extra_keys = set()
        if n_extra > 0:
            extra_idx = rng.choice(len(remaining_keys), size=n_extra, replace=False)
            extra_keys = {remaining_keys[int(i)] for i in np.atleast_1d(extra_idx)}

        final_keys = set(selected_from_pairs) | set(extra_keys)
        if not final_keys:
            fallback_take = min(max(1, low), len(all_keys_in_order))
            pick_idx = rng.choice(len(all_keys_in_order), size=fallback_take, replace=False)
            final_keys = {all_keys_in_order[int(i)] for i in np.atleast_1d(pick_idx)}

        selected_keys_by_idx.append(final_keys)
        selected_values = [points[i][0] for i in ordered_idx if repr(points[i][0]) in final_keys]
        selected_by_operator.append(
            {
                "operator_index": op_idx,
                "operator": op_name,
                "selected_values": selected_values,
                "selected_count": len(selected_values),
                "num_total_values": len(values),
                "selected_from_adjacent_pairs": len(selected_from_pairs),
                "random_extra_selected": len(extra_keys),
            }
        )

    filtered_search_space = []
    for point in search_space:
        keep = True
        for op_idx, (_, param) in enumerate(point):
            if repr(param) not in selected_keys_by_idx[op_idx]:
                keep = False
                break
        if keep:
            filtered_search_space.append(point)

    used_original_space = False
    if not filtered_search_space:
        filtered_search_space = list(search_space)
        used_original_space = True

    return {
        "dataset": str(dataset),
        "metric_name": metric_name,
        "base_point_index": int(base_idx),
        "base_point": base_point,
        "original_size": len(search_space),
        "filtered_size": len(filtered_search_space),
        "used_original_space": used_original_space,
        "selected_by_operator": selected_by_operator,
        "search_space": filtered_search_space,
        "filter_skipped_reason": None,
    }


def run_operator_sensitivity(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
    cat_encoding="onehot",
    output_dir="plots/sensitivity",
    distance_mode="base",
    metric="accuracy",
):
    search_space = list(search_space)
    if not search_space:
        raise ValueError("search_space is empty.")

    evaluator = SearchEvaluator.from_dataset(
        dataset,
        model_spec,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cat_imputation=cat_imputation,
        cat_encoding=cat_encoding,
        metric=metric,
    )
    metric_name = str(evaluator.metric)

    base_idx, base_point, base_Xtr = _select_valid_base_point(
        search_space, evaluator, random_state
    )

    tag = _dataset_tag(str(dataset))
    out_dir = Path(output_dir) / f"sensitivity_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "base_point.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "base_point_index": base_idx,
                "base_point": [(op, repr(param)) for op, param in base_point],
                "base_point_valid": True,
            },
            indent=2,
        )
    )

    distance_mode = str(distance_mode).strip().lower()
    if distance_mode not in {"base", "adjacent"}:
        raise ValueError("distance_mode must be one of: base, adjacent")

    values_by_idx = _extract_operator_values(search_space)
    all_rows = []
    summary_rows = []

    for op_idx, values in enumerate(values_by_idx):
        op_name = str(base_point[op_idx][0])
        points = []
        transformed = []
        valid_values = []
        metric_rows = []

        for param in values:
            p = _build_variant_point(base_point, op_idx, param)
            ctx = evaluator.transform(p)
            Xtr = None if ctx is None else np.asarray(ctx["Xtr"])
            metrics = evaluator.evaluate(p)
            points.append((param, p))
            transformed.append(Xtr)
            metric_rows.append(metrics)
            if Xtr is not None:
                valid_values.append(param)

        emd_to_base = []
        for Xi in transformed:
            if Xi is None:
                emd_to_base.append(math.nan)
                continue

            if base_Xtr is None:
                emd_to_base.append(math.nan)
            else:
                emd_to_base.append(float(max_feature_emd(base_Xtr, Xi)))

        numeric_values = [p[0] for p in points]
        is_numeric = _is_all_numeric(numeric_values)
        if is_numeric:
            order = np.argsort(np.asarray([float(v) for v in numeric_values]))
            ordered_idx = [int(i) for i in order]
        else:
            ordered_idx = list(range(len(points)))

        if distance_mode == "base":
            op_csv = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}.csv"
            with op_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "dataset",
                        "operator_index",
                        "operator",
                        "param_value",
                        "param_repr",
                        "valid",
                        "emd_to_base_point",
                        "metric_name",
                        "val_score",
                        "test_score",
                        "train_score",
                    ]
                )
                for i in ordered_idx:
                    param, _ = points[i]
                    Xi = transformed[i]
                    metrics = metric_rows[i]
                    row = [
                        str(dataset),
                        op_idx,
                        op_name,
                        str(param),
                        repr(param),
                        Xi is not None,
                        emd_to_base[i],
                        str(metrics.get("metric_name", metric_name)),
                        float(metrics.get("val_score", 0.0)),
                        float(metrics.get("test_score", 0.0)),
                        float(metrics.get("train_score", 0.0)),
                    ]
                    writer.writerow(row)
                    all_rows.append(row)

            x_labels = [str(points[i][0]) for i in ordered_idx]
            y_vals = [emd_to_base[i] for i in ordered_idx]

            if is_numeric:
                x_plot = [float(points[i][0]) for i in ordered_idx]
                plt.figure(figsize=(8, 4))
                plt.plot(x_plot, y_vals, marker="o")
                plt.xlabel("Parameter value")
            else:
                x_plot = list(range(len(ordered_idx)))
                plt.figure(figsize=(10, 4))
                plt.plot(x_plot, y_vals, marker="o")
                plt.xticks(x_plot, x_labels, rotation=45, ha="right")
                plt.xlabel("Parameter value")

            plt.ylabel("EMD to base point")
            plt.title(f"{tag} | {op_name} (index={op_idx})")
            plt.tight_layout()
            plot_path = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
            valid_emd_values = [v for v in y_vals if not math.isnan(v)]
            summary_max_emd = float(max(valid_emd_values)) if valid_emd_values else 0.0
            summary_mean_emd = float(np.mean(valid_emd_values)) if valid_emd_values else 0.0
        else:
            adjacent_rows = []
            for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:]):
                left_param, _ = points[left_i]
                right_param, _ = points[right_i]
                left_X = transformed[left_i]
                right_X = transformed[right_i]
                if left_X is None or right_X is None:
                    emd_adj = math.nan
                else:
                    emd_adj = float(max_feature_emd(left_X, right_X))
                adjacent_rows.append(
                    [
                        str(dataset),
                        op_idx,
                        op_name,
                        str(left_param),
                        repr(left_param),
                        str(right_param),
                        repr(right_param),
                        left_X is not None and right_X is not None,
                        emd_adj,
                    ]
                )

            op_csv = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}_adjacent.csv"
            with op_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "dataset",
                        "operator_index",
                        "operator",
                        "left_param_value",
                        "left_param_repr",
                        "right_param_value",
                        "right_param_repr",
                        "valid_pair",
                        "emd_adjacent",
                    ]
                )
                writer.writerows(adjacent_rows)
                all_rows.extend(adjacent_rows)

            if is_numeric:
                x_plot = []
                y_vals = []
                for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:]):
                    x_plot.append((float(points[left_i][0]) + float(points[right_i][0])) / 2.0)
                    left_X = transformed[left_i]
                    right_X = transformed[right_i]
                    if left_X is None or right_X is None:
                        y_vals.append(math.nan)
                    else:
                        y_vals.append(float(max_feature_emd(left_X, right_X)))
                plt.figure(figsize=(8, 4))
                plt.plot(x_plot, y_vals, marker="o")
                plt.xlabel("Adjacent parameter midpoint")
            else:
                x_labels = [
                    f"{points[left_i][0]}->{points[right_i][0]}"
                    for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:])
                ]
                x_plot = list(range(len(x_labels)))
                y_vals = [row[-1] for row in adjacent_rows]
                plt.figure(figsize=(10, 4))
                plt.plot(x_plot, y_vals, marker="o")
                plt.xticks(x_plot, x_labels, rotation=45, ha="right")
                plt.xlabel("Adjacent parameter pair")

            plt.ylabel("EMD between adjacent points")
            plt.title(f"{tag} | {op_name} adjacent EMD (index={op_idx})")
            plt.tight_layout()
            plot_path = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}_adjacent.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
            valid_emd_values = [v for v in y_vals if not math.isnan(v)]
            summary_max_emd = float(max(valid_emd_values)) if valid_emd_values else 0.0
            summary_mean_emd = float(np.mean(valid_emd_values)) if valid_emd_values else 0.0

        val_scores = [float(m.get("val_score", 0.0)) for m in metric_rows]
        test_scores = [float(m.get("test_score", 0.0)) for m in metric_rows]
        train_scores = [float(m.get("train_score", 0.0)) for m in metric_rows]

        if is_numeric:
            x_metric = [float(points[i][0]) for i in ordered_idx]
            val_metric_plot = [val_scores[i] for i in ordered_idx]
            test_metric_plot = [test_scores[i] for i in ordered_idx]
            train_metric_plot = [train_scores[i] for i in ordered_idx]
            plt.figure(figsize=(8, 4))
            plt.plot(x_metric, val_metric_plot, marker="o", label="val_score")
            plt.plot(x_metric, test_metric_plot, marker="o", label="test_score")
            plt.plot(x_metric, train_metric_plot, marker="o", label="train_score")
            plt.xlabel("Parameter value")
        else:
            x_labels_metric = [str(points[i][0]) for i in ordered_idx]
            x_metric = list(range(len(ordered_idx)))
            val_metric_plot = [val_scores[i] for i in ordered_idx]
            test_metric_plot = [test_scores[i] for i in ordered_idx]
            train_metric_plot = [train_scores[i] for i in ordered_idx]
            plt.figure(figsize=(10, 4))
            plt.plot(x_metric, val_metric_plot, marker="o", label="val_score")
            plt.plot(x_metric, test_metric_plot, marker="o", label="test_score")
            plt.plot(x_metric, train_metric_plot, marker="o", label="train_score")
            plt.xticks(x_metric, x_labels_metric, rotation=45, ha="right")
            plt.xlabel("Parameter value")

        plt.ylabel(f"Score ({metric_name})")
        plt.title(f"{tag} | {op_name} Score ({metric_name}, index={op_idx})")
        plt.legend()
        plt.tight_layout()
        metric_plot_path = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}_metric.png"
        plt.savefig(metric_plot_path, dpi=150)
        plt.close()

        valid_scores = [
            float(m.get("val_score", 0.0))
            for x, m in zip(transformed, metric_rows)
            if x is not None
        ]
        summary_rows.append(
            {
                "dataset": str(dataset),
                "operator_index": op_idx,
                "operator": op_name,
                "distance_mode": distance_mode,
                "num_values": len(values),
                "num_valid_values": len(valid_values),
                "max_emd": summary_max_emd,
                "mean_emd": summary_mean_emd,
                "metric_name": metric_name,
                "best_val_score": float(max(valid_scores)) if valid_scores else 0.0,
                "mean_val_score": float(np.mean(valid_scores)) if valid_scores else 0.0,
                "csv_path": str(op_csv),
                "plot_path": str(plot_path),
                "metric_plot_path": str(metric_plot_path),
            }
        )

    all_csv = out_dir / "all_operator_sensitivity.csv"
    with all_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        if distance_mode == "base":
            writer.writerow(
                [
                    "dataset",
                    "operator_index",
                    "operator",
                    "param_value",
                    "param_repr",
                    "valid",
                    "emd_to_base_point",
                    "metric_name",
                    "val_score",
                    "test_score",
                    "train_score",
                ]
            )
        else:
            writer.writerow(
                [
                    "dataset",
                    "operator_index",
                    "operator",
                    "left_param_value",
                    "left_param_repr",
                    "right_param_value",
                    "right_param_repr",
                    "valid_pair",
                    "emd_adjacent",
                ]
            )
        writer.writerows(all_rows)

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "operator_index",
                "operator",
                "distance_mode",
                "num_values",
                "num_valid_values",
                "max_emd",
                "mean_emd",
                "metric_name",
                "best_val_score",
                "mean_val_score",
                "csv_path",
                "plot_path",
                "metric_plot_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Sensitivity summary saved: {summary_csv}")
    return {
        "dataset": str(dataset),
        "tag": tag,
        "base_point_index": base_idx,
        "base_point": base_point,
        "summary_csv": str(summary_csv),
        "all_csv": str(all_csv),
        "rows": summary_rows,
    }


def run_two_operator_sensitivity(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    op_pairs: Sequence[Tuple[int, int]] | None = None,
    max_values_per_operator: int | None = None,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    cat_imputation="mode",
    cat_encoding="onehot",
    output_dir="plots/sensitivity",
    metric="accuracy",
):
    search_space = list(search_space)
    if not search_space:
        raise ValueError("search_space is empty.")

    evaluator = SearchEvaluator.from_dataset(
        dataset,
        model_spec,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cat_imputation=cat_imputation,
        cat_encoding=cat_encoding,
        metric=metric,
    )
    metric_name = str(evaluator.metric)

    base_idx, base_point, base_Xtr = _select_valid_base_point(
        search_space, evaluator, random_state
    )
    n_ops = len(base_point)

    values_by_idx = _extract_operator_values(search_space)
    limited_values = [
        _limit_values(values, max_values=max_values_per_operator) for values in values_by_idx
    ]

    if op_pairs is None:
        pairs = list(itertools.combinations(range(n_ops), 2))
    else:
        pairs = []
        for op_i, op_j in op_pairs:
            i = int(op_i)
            j = int(op_j)
            if i == j:
                raise ValueError("Each operator pair must have distinct indices.")
            if i < 0 or j < 0 or i >= n_ops or j >= n_ops:
                raise ValueError(f"Invalid operator index pair ({i}, {j}) for n_ops={n_ops}.")
            if i > j:
                i, j = j, i
            if (i, j) not in pairs:
                pairs.append((i, j))

    tag = _dataset_tag(str(dataset))
    out_dir = Path(output_dir) / f"sensitivity2_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "base_point.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "base_point_index": base_idx,
                "base_point": [(op, repr(param)) for op, param in base_point],
                "base_point_valid": True,
                "max_values_per_operator": max_values_per_operator,
                "num_pairs": len(pairs),
            },
            indent=2,
        )
    )

    all_rows = []
    summary_rows = []

    for op_i, op_j in pairs:
        op_i_name = str(base_point[op_i][0])
        op_j_name = str(base_point[op_j][0])
        vals_i = limited_values[op_i]
        vals_j = limited_values[op_j]

        val_i_labels = [str(v) for v in vals_i]
        val_j_labels = [str(v) for v in vals_j]
        i_key_to_idx = {repr(v): idx for idx, v in enumerate(vals_i)}
        j_key_to_idx = {repr(v): idx for idx, v in enumerate(vals_j)}

        emd_matrix = np.full((len(vals_j), len(vals_i)), np.nan, dtype=float)
        val_score_matrix = np.full((len(vals_j), len(vals_i)), np.nan, dtype=float)
        test_score_matrix = np.full((len(vals_j), len(vals_i)), np.nan, dtype=float)
        train_score_matrix = np.full((len(vals_j), len(vals_i)), np.nan, dtype=float)
        valid_matrix = np.zeros((len(vals_j), len(vals_i)), dtype=bool)

        for val_i, val_j in itertools.product(vals_i, vals_j):
            point = _build_two_variant_point(base_point, op_i, val_i, op_j, val_j)
            ctx = evaluator.transform(point)
            Xtr = None if ctx is None else np.asarray(ctx["Xtr"])
            metrics = evaluator.evaluate(point)

            if Xtr is None or base_Xtr is None:
                emd = math.nan
            else:
                emd = float(max_feature_emd(base_Xtr, Xtr))

            row_idx = j_key_to_idx[repr(val_j)]
            col_idx = i_key_to_idx[repr(val_i)]
            emd_matrix[row_idx, col_idx] = emd
            if Xtr is not None:
                valid_matrix[row_idx, col_idx] = True
                val_score_matrix[row_idx, col_idx] = float(metrics.get("val_score", 0.0))
                test_score_matrix[row_idx, col_idx] = float(metrics.get("test_score", 0.0))
                train_score_matrix[row_idx, col_idx] = float(metrics.get("train_score", 0.0))

            all_rows.append(
                [
                    str(dataset),
                    op_i,
                    op_i_name,
                    str(val_i),
                    repr(val_i),
                    op_j,
                    op_j_name,
                    str(val_j),
                    repr(val_j),
                    Xtr is not None,
                    emd,
                    str(metrics.get("metric_name", metric_name)),
                    float(metrics.get("val_score", 0.0)),
                    float(metrics.get("test_score", 0.0)),
                    float(metrics.get("train_score", 0.0)),
                ]
            )

        pair_stem = (
            f"pair_{op_i:02d}_{_safe_name(op_i_name)}__"
            f"{op_j:02d}_{_safe_name(op_j_name)}"
        )
        pair_csv = out_dir / f"{pair_stem}.csv"
        with pair_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "dataset",
                    "operator_i_index",
                    "operator_i",
                    "operator_i_value",
                    "operator_i_value_repr",
                    "operator_j_index",
                    "operator_j",
                    "operator_j_value",
                    "operator_j_value_repr",
                    "valid",
                    "emd_to_base_point",
                    "metric_name",
                    "val_score",
                    "test_score",
                    "train_score",
                ]
            )
            writer.writerows(
                row
                for row in all_rows
                if int(row[1]) == op_i and int(row[5]) == op_j
            )

        plt.figure(figsize=(8, 6))
        plt.imshow(emd_matrix, aspect="auto", origin="lower")
        plt.colorbar(label="EMD to base point")
        plt.xticks(range(len(vals_i)), val_i_labels, rotation=45, ha="right")
        plt.yticks(range(len(vals_j)), val_j_labels)
        plt.xlabel(f"{op_i_name} (index={op_i})")
        plt.ylabel(f"{op_j_name} (index={op_j})")
        plt.title(f"{tag} | Two-operator EMD")
        plt.tight_layout()
        emd_plot = out_dir / f"{pair_stem}_emd.png"
        plt.savefig(emd_plot, dpi=150)
        plt.close()

        plt.figure(figsize=(8, 6))
        plt.imshow(val_score_matrix, aspect="auto", origin="lower")
        plt.colorbar(label=f"Validation score ({metric_name})")
        plt.xticks(range(len(vals_i)), val_i_labels, rotation=45, ha="right")
        plt.yticks(range(len(vals_j)), val_j_labels)
        plt.xlabel(f"{op_i_name} (index={op_i})")
        plt.ylabel(f"{op_j_name} (index={op_j})")
        plt.title(f"{tag} | Two-operator validation score ({metric_name})")
        plt.tight_layout()
        val_plot = out_dir / f"{pair_stem}_val_score.png"
        plt.savefig(val_plot, dpi=150)
        plt.close()

        valid_mask = valid_matrix
        valid_emd = emd_matrix[~np.isnan(emd_matrix)]
        valid_val_score = val_score_matrix[valid_mask]
        summary_rows.append(
            {
                "dataset": str(dataset),
                "operator_i_index": op_i,
                "operator_i": op_i_name,
                "operator_j_index": op_j,
                "operator_j": op_j_name,
                "num_values_i": len(vals_i),
                "num_values_j": len(vals_j),
                "num_combinations": int(valid_mask.sum()),
                "max_emd_to_base": float(np.max(valid_emd)) if len(valid_emd) else 0.0,
                "mean_emd_to_base": float(np.mean(valid_emd)) if len(valid_emd) else 0.0,
                "metric_name": metric_name,
                "best_val_score": float(np.max(valid_val_score)) if len(valid_val_score) else 0.0,
                "mean_val_score": float(np.mean(valid_val_score)) if len(valid_val_score) else 0.0,
                "csv_path": str(pair_csv),
                "emd_plot_path": str(emd_plot),
                "val_score_plot_path": str(val_plot),
            }
        )

    all_csv = out_dir / "all_pair_sensitivity.csv"
    with all_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "operator_i_index",
                "operator_i",
                "operator_i_value",
                "operator_i_value_repr",
                "operator_j_index",
                "operator_j",
                "operator_j_value",
                "operator_j_value_repr",
                "valid",
                "emd_to_base_point",
                "metric_name",
                "val_score",
                "test_score",
                "train_score",
            ]
        )
        writer.writerows(all_rows)

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "operator_i_index",
                "operator_i",
                "operator_j_index",
                "operator_j",
                "num_values_i",
                "num_values_j",
                "num_combinations",
                "max_emd_to_base",
                "mean_emd_to_base",
                "metric_name",
                "best_val_score",
                "mean_val_score",
                "csv_path",
                "emd_plot_path",
                "val_score_plot_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Two-operator sensitivity summary saved: {summary_csv}")
    return {
        "dataset": str(dataset),
        "tag": tag,
        "base_point_index": base_idx,
        "base_point": base_point,
        "summary_csv": str(summary_csv),
        "all_csv": str(all_csv),
        "rows": summary_rows,
    }


def sample_top_points_from_adjacent_sensitivity(
    sensitivity_dir: str | Path,
    *,
    top_k: int = 10,
):
    top_k = int(top_k)
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")

    sensitivity_dir = Path(sensitivity_dir)
    if not sensitivity_dir.exists():
        raise FileNotFoundError(f"Sensitivity directory not found: {sensitivity_dir}")

    adjacent_files = sorted(sensitivity_dir.glob("operator_*_adjacent.csv"))
    if not adjacent_files:
        raise ValueError(f"No adjacent CSV files found in: {sensitivity_dir}")

    sampled_rows = []
    for csv_path in adjacent_files:
        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            continue

        operator_index = int(rows[0].get("operator_index", 0))
        operator_name = str(rows[0].get("operator", ""))
        dataset = str(rows[0].get("dataset", ""))

        # key -> {"value": str, "repr": str, "changes": [float, ...]}
        value_changes = {}

        def _init_value(key: str, value: str, value_repr: str):
            if key not in value_changes:
                value_changes[key] = {
                    "value": value,
                    "repr": value_repr,
                    "changes": [],
                }

        for row in rows:
            valid_pair = str(row.get("valid_pair", "")).strip().lower() == "true"
            if not valid_pair:
                continue

            try:
                emd = float(row.get("emd_adjacent", "nan"))
            except Exception:
                continue
            if math.isnan(emd):
                continue

            left_value = str(row.get("left_param_value", ""))
            left_repr = str(row.get("left_param_repr", ""))
            right_value = str(row.get("right_param_value", ""))
            right_repr = str(row.get("right_param_repr", ""))
            left_key = left_repr
            right_key = right_repr

            _init_value(left_key, left_value, left_repr)
            _init_value(right_key, right_value, right_repr)
            value_changes[left_key]["changes"].append(emd)
            value_changes[right_key]["changes"].append(emd)

        scored = []
        for info in value_changes.values():
            changes = info["changes"]
            if not changes:
                continue
            score = float(np.mean(changes))
            scored.append((score, info["value"], info["repr"], len(changes)))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = scored[:top_k]

        for rank, (score, value, value_repr, n_neighbors) in enumerate(selected, start=1):
            sampled_rows.append(
                {
                    "dataset": dataset,
                    "operator_index": operator_index,
                    "operator": operator_name,
                    "rank": rank,
                    "selected_param_value": value,
                    "selected_param_repr": value_repr,
                    "change_score": score,
                    "num_neighbor_pairs": n_neighbors,
                    "source_csv": str(csv_path),
                }
            )

    out_csv = sensitivity_dir / f"sampled_top_{top_k}_points.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "operator_index",
                "operator",
                "rank",
                "selected_param_value",
                "selected_param_repr",
                "change_score",
                "num_neighbor_pairs",
                "source_csv",
            ],
        )
        writer.writeheader()
        writer.writerows(sampled_rows)

    print(f"Saved sampled top-{top_k} points: {out_csv}")
    return {
        "sensitivity_dir": str(sensitivity_dir),
        "top_k": top_k,
        "sampled_csv": str(out_csv),
        "num_rows": len(sampled_rows),
    }
