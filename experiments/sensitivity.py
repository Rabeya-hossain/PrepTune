from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from HPO_feb.metrics.emd import max_feature_emd
from HPO_feb.search.eval import SearchEvaluator

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None
    plt = None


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
    return [
        (op_name, new_param if i == op_idx else param)
        for i, (op_name, param) in enumerate(base_point)
    ]


def _point_key(point: Sequence) -> Tuple[Tuple[str, str], ...]:
    return tuple((str(op), repr(param)) for op, param in point)


def _is_all_numeric(values: Sequence) -> bool:
    for v in values:
        if isinstance(v, bool):
            return False
        if not isinstance(v, (int, float, np.integer, np.floating)):
            return False
    return True


def _ordered_value_indices(values: Sequence) -> List[int]:
    if _is_all_numeric(values):
        order = np.argsort(np.asarray([float(v) for v in values]))
        return [int(i) for i in order]
    return list(range(len(values)))


def _emd_rep_from_ctx(ctx):
    if ctx is None:
        return None
    return (
        np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"]), dtype=float),
        list(ctx.get("numeric_feature_names") or [f"x_{i}" for i in range(np.asarray(ctx.get("Xtr_numeric", ctx["Xtr"])).shape[1])]),
    )


def _rep_X(rep):
    if rep is None:
        return None
    if isinstance(rep, tuple) and len(rep) == 2:
        return rep[0]
    return rep


def _emd_between_reps(rep_a, rep_b):
    if rep_a is None or rep_b is None:
        return math.nan
    Xa, names_a = rep_a
    Xb, names_b = rep_b
    return float(max_feature_emd(Xa, Xb, feature_names1=names_a, feature_names2=names_b))


def _fixed_interval_indices(n_values: int, n_keep: int) -> List[int]:
    n_values = int(max(n_values, 0))
    n_keep = int(max(n_keep, 0))
    if n_values == 0 or n_keep == 0:
        return []
    if n_keep >= n_values:
        return list(range(n_values))
    if n_keep == 1:
        return [0]

    raw = np.linspace(0, n_values - 1, num=n_keep)
    picked = []
    seen = set()
    for idx in raw.tolist():
        rounded = int(round(idx))
        rounded = min(max(rounded, 0), n_values - 1)
        if rounded in seen:
            continue
        seen.add(rounded)
        picked.append(rounded)

    for idx in range(n_values):
        if len(picked) >= n_keep:
            break
        if idx not in seen:
            seen.add(idx)
            picked.append(idx)
    return sorted(picked)


def _allocate_counts_with_minimum(total_budget: int, capacities: Sequence[int], minimum: int = 1) -> List[int]:
    capacities = [int(max(c, 0)) for c in capacities]
    if not capacities:
        return []

    counts = [min(int(minimum), cap) for cap in capacities]
    budget_left = int(total_budget) - sum(counts)
    if budget_left <= 0:
        return counts

    while budget_left > 0:
        room = [cap - count for cap, count in zip(capacities, counts)]
        total_room = sum(r for r in room if r > 0)
        if total_room <= 0:
            break

        progress = 0
        for idx, free in sorted(enumerate(room), key=lambda x: x[1], reverse=True):
            if budget_left <= 0:
                break
            if free <= 0:
                continue
            counts[idx] += 1
            budget_left -= 1
            progress += 1
        if progress == 0:
            break

    return [min(count, cap) for count, cap in zip(counts, capacities)]


def _subsample_operator_values(values: Sequence, keep_count: int) -> List:
    ordered_idx = _ordered_value_indices(values)
    keep_pos = set(_fixed_interval_indices(len(ordered_idx), keep_count))
    selected_ordered_idx = [ordered_idx[pos] for pos in range(len(ordered_idx)) if pos in keep_pos]
    return [values[idx] for idx in selected_ordered_idx]


def _plan_sensitivity_materialization(
    values_by_idx: Sequence[Sequence],
    *,
    materialization_budget: int | None,
    beam_width: int,
) -> Dict[str, Any]:
    if materialization_budget is None:
        return {
            "beam_width": int(max(1, beam_width)),
            "values_by_idx": [list(values) for values in values_by_idx],
            "budget": None,
            "estimated_cost": None,
            "used_value_subsampling": False,
            "notes": [],
        }

    budget = int(max(materialization_budget, 1))
    max_beam_width = int(max(1, beam_width))
    op_sizes = [len(values) for values in values_by_idx]
    notes: List[str] = []

    if not op_sizes:
        return {
            "beam_width": max_beam_width,
            "values_by_idx": [],
            "budget": budget,
            "estimated_cost": 0,
            "used_value_subsampling": False,
            "notes": notes,
        }

    first_cost = op_sizes[0]
    tail_cost = sum(op_sizes[1:])
    planned_beam_width = max_beam_width

    if tail_cost > 0:
        feasible_beam = (budget - first_cost) // tail_cost
        planned_beam_width = min(max_beam_width, max(1, int(feasible_beam)))

    estimated_cost = first_cost + planned_beam_width * tail_cost
    planned_values_by_idx = [list(values) for values in values_by_idx]
    used_value_subsampling = False

    if estimated_cost > budget:
        per_operator_budget = _allocate_counts_with_minimum(budget, op_sizes, minimum=1)
        planned_values_by_idx = [
            _subsample_operator_values(values, keep_count)
            for values, keep_count in zip(values_by_idx, per_operator_budget)
        ]
        estimated_cost = sum(len(values) for values in planned_values_by_idx)
        planned_beam_width = 1
        used_value_subsampling = True
        notes.append(
            "Sensitivity budget could not cover all operator values even with beam_width=1; "
            "used fixed-interval value subsampling."
        )
    elif planned_beam_width < max_beam_width:
        notes.append(
            f"Reduced sensitivity beam width from {max_beam_width} to {planned_beam_width} "
            "to satisfy the sensitivity materialization budget."
        )

    return {
        "beam_width": planned_beam_width,
        "values_by_idx": planned_values_by_idx,
        "budget": budget,
        "estimated_cost": estimated_cost,
        "used_value_subsampling": used_value_subsampling,
        "notes": notes,
    }


def _select_sensitive_keys(
    values: Sequence,
    transformed: Sequence,
    *,
    emd_threshold: float,
    debug_label: str | None = None,
) -> Tuple[set, List[float]]:
    """Select parameter values with adaptive farthest-first EMD spacing.

    ``emd_threshold`` is used as a ratio, not a fixed distance. With the runner's
    current value of 0.1, selection stops when the best candidate's minimum
    distance to the selected set is <= one tenth of the initial farthest distance.
    """
    ordered_idx = _ordered_value_indices(values)
    raw_emd_values = []
    valid_idx = [idx for idx in ordered_idx if transformed[idx] is not None]
    prefix = f"[SensitivityPruning] {debug_label}" if debug_label else "[SensitivityPruning]"
    invalid_idx = [idx for idx in ordered_idx if transformed[idx] is None]
    # for idx in invalid_idx:
    #     print(f"{prefix} value={values[idx]!r} -> PRUNED (pipeline transformation was invalid)")
    if not valid_idx:
        # print(f"{prefix} no valid values; caller will retain all planned values as a fallback")
        return set(), raw_emd_values

    selected_idx = [valid_idx[0]]
    # print(
    #     f"{prefix} value={values[valid_idx[0]]!r} -> RETAINED "
    #     "(deterministic first-value anchor)"
    # )
    remaining = set(valid_idx[1:])
    if not remaining:
        return {repr(values[idx]) for idx in selected_idx}, raw_emd_values

    min_dists = {}
    seed_rep = transformed[selected_idx[0]]
    for idx in remaining:
        dist = _emd_between_reps(seed_rep, transformed[idx])
        if math.isnan(dist):
            continue
        raw_emd_values.append(dist)
        min_dists[idx] = dist

    if not min_dists:
        # for idx in sorted(remaining):
        #     print(f"{prefix} value={values[idx]!r} -> PRUNED (no finite EMD to anchor)")
        return {repr(values[idx]) for idx in selected_idx}, raw_emd_values

    farthest_idx = max(min_dists, key=lambda idx: float(min_dists[idx]))
    initial_farthest_distance = float(min_dists[farthest_idx])
    if initial_farthest_distance <= 0.0 or not math.isfinite(initial_farthest_distance):
        # for idx in sorted(remaining):
        #     print(
        #         f"{prefix} value={values[idx]!r} -> PRUNED "
        #         f"(minimum EMD={float(min_dists.get(idx, math.nan)):.6g}; "
        #         "no positive finite separation from anchor)"
        #     )
        return {repr(values[idx]) for idx in selected_idx}, raw_emd_values

    selected_idx.append(farthest_idx)
    remaining.remove(farthest_idx)
    adaptive_stop_distance = float(emd_threshold) * initial_farthest_distance
    # print(
    #     f"{prefix} value={values[farthest_idx]!r} -> RETAINED "
    #     f"(farthest from anchor; EMD={initial_farthest_distance:.6g})"
    # )
    # print(
    #     f"{prefix} adaptive cutoff={adaptive_stop_distance:.6g} "
    #     f"(ratio={float(emd_threshold):.6g} × initial farthest EMD="
    #     f"{initial_farthest_distance:.6g})"
    # )

    for idx in list(remaining):
        dist = _emd_between_reps(transformed[farthest_idx], transformed[idx])
        if math.isnan(dist):
            continue
        raw_emd_values.append(dist)
        min_dists[idx] = min(float(min_dists.get(idx, math.inf)), dist)

    while remaining:
        finite_candidates = [
            idx for idx in remaining
            if math.isfinite(float(min_dists.get(idx, -math.inf)))
        ]
        if not finite_candidates:
            break

        next_idx = max(finite_candidates, key=lambda idx: float(min_dists[idx]))
        best_min_dist = float(min_dists[next_idx])
        if best_min_dist <= adaptive_stop_distance:
            break

        selected_idx.append(next_idx)
        remaining.remove(next_idx)
        # print(
        #     f"{prefix} value={values[next_idx]!r} -> RETAINED "
        #     f"(minimum EMD to retained set={best_min_dist:.6g} > "
        #     f"cutoff={adaptive_stop_distance:.6g})"
        # )

        for idx in list(remaining):
            dist = _emd_between_reps(transformed[next_idx], transformed[idx])
            if math.isnan(dist):
                continue
            raw_emd_values.append(dist)
            min_dists[idx] = min(float(min_dists.get(idx, math.inf)), dist)

    for idx in ordered_idx:
        if idx in valid_idx and idx not in selected_idx:
            min_dist = float(min_dists.get(idx, math.nan))
            reason = (
                f"minimum EMD to retained set={min_dist:.6g} <= "
                f"cutoff={adaptive_stop_distance:.6g}"
                if math.isfinite(min_dist)
                else "no finite EMD to retained set"
            )
            # print(f"{prefix} value={values[idx]!r} -> PRUNED ({reason})")

    selected = {repr(values[idx]) for idx in selected_idx}
    return selected, raw_emd_values


def _select_farthest_beam(
    candidate_points: Sequence[Sequence],
    transformed: Sequence,
    *,
    beam_width: int,
    rng: np.random.Generator,
) -> List[List]:
    valid_candidates = [
        (list(point), rep)
        for point, rep in zip(candidate_points, transformed)
        if rep is not None
    ]

    if not valid_candidates:
        return []
    if len(valid_candidates) <= int(beam_width):
        return [point for point, _ in valid_candidates]

    seed_idx = int(rng.integers(0, len(valid_candidates)))
    selected = [seed_idx]
    remaining = set(range(len(valid_candidates)))
    remaining.remove(seed_idx)

    min_dists = np.full(len(valid_candidates), -math.inf, dtype=float)
    seed_rep = valid_candidates[seed_idx][1]
    for idx in remaining:
        dist = _emd_between_reps(seed_rep, valid_candidates[idx][1])
        min_dists[idx] = dist if not math.isnan(dist) else -math.inf

    while remaining and len(selected) < int(beam_width):
        next_idx = max(remaining, key=lambda idx: float(min_dists[idx]))
        if not math.isfinite(float(min_dists[next_idx])):
            next_idx = min(remaining)
        selected.append(next_idx)
        remaining.remove(next_idx)

        next_rep = valid_candidates[next_idx][1]
        for idx in remaining:
            dist = _emd_between_reps(next_rep, valid_candidates[idx][1])
            if math.isnan(dist):
                continue
            if not math.isfinite(float(min_dists[idx])):
                min_dists[idx] = dist
            else:
                min_dists[idx] = min(float(min_dists[idx]), dist)

    return [valid_candidates[idx][0] for idx in selected]


def _select_valid_base_point(
    search_space: Sequence[Sequence],
    evaluator: SearchEvaluator,
    random_state: int,
):
    rng = np.random.default_rng(random_state)
    order = np.arange(len(search_space))
    rng.shuffle(order)

    for idx in order.tolist():
        point = list(search_space[int(idx)])
        try:
            ctx = evaluator.transform(point)
        except Exception:
            continue
        if ctx is not None:
            return int(idx), point, _emd_rep_from_ctx(ctx)

    raise ValueError("No valid base point found in search_space for this dataset/model.")


def filter_search_space_by_adjacent_sensitivity(
    search_space: Iterable,
    evaluator: SearchEvaluator,
    *,
    random_state: int = 42,
    emd_threshold: float = 0.1,
    beam_width: int = 10,
    materialization_budget: int | None = None,
) -> Dict[str, Any]:
    """Beam-search filter that keeps only sensitivity-relevant pipeline values.

    Uses the provided evaluator (which already holds train/val/test splits) so the
    dataset is not re-loaded.
    """
    search_space = list(search_space)
    if not search_space:
        raise ValueError("search_space is empty.")

    rng = np.random.default_rng(random_state)
    metric_name = str(evaluator.metric)
    values_by_idx = _extract_operator_values(search_space)
    plan = _plan_sensitivity_materialization(
        values_by_idx,
        materialization_budget=materialization_budget,
        beam_width=beam_width,
    )
    planned_values_by_idx = plan["values_by_idx"]
    beam_width = int(plan["beam_width"])

    beam_points: List[List] = [[]]
    selected_by_operator: List[Dict[str, Any]] = []
    filter_notes: List[str] = list(plan["notes"])
    retained_keys_by_idx: List[set] = []

    def _empty_result(reason: str):
        return {
            "metric_name": metric_name,
            "original_size": len(search_space),
            "filtered_size": len(search_space),
            "used_original_space": True,
            "selected_by_operator": selected_by_operator,
            "search_space": list(search_space),
            "filter_skipped_reason": reason,
            "beam_width": int(beam_width),
            "sensitivity_materialization_budget": plan["budget"],
            "estimated_sensitivity_materializations": plan["estimated_cost"],
        }

    for op_idx, (values, planned_values) in enumerate(zip(values_by_idx, planned_values_by_idx)):
        op_name = str(search_space[0][op_idx][0])
        retained_keys = set()

        for beam_point in beam_points:
            transformed = []
            for param in planned_values:
                prefix = list(beam_point) + [(op_name, param)]
                ctx = evaluator.transform(prefix)
                transformed.append(_emd_rep_from_ctx(ctx))

            beam_context = beam_point if beam_point else "root"
            selected_keys, _ = _select_sensitive_keys(
                planned_values,
                transformed,
                emd_threshold=emd_threshold,
                debug_label=f"op#{op_idx} {op_name} | prefix={beam_context}",
            )
            retained_keys.update(selected_keys)

        if not retained_keys:
            retained_keys = {repr(param) for param in planned_values}
            filter_notes.append(
                f"operator {op_idx} ({op_name}) retained no values above threshold; used all planned values."
            )

        retained_values = [param for param in planned_values if repr(param) in retained_keys]
        retained_keys_by_idx.append(set(retained_keys))
        print(
            f"[SensitivityFilter] op#{op_idx} {op_name} retained parameter values: {retained_values}"
        )

        candidate_points = []
        seen_candidates = set()
        for beam_point in beam_points:
            for param in retained_values:
                candidate = list(beam_point) + [(op_name, param)]
                key = _point_key(candidate)
                if key in seen_candidates:
                    continue
                seen_candidates.add(key)
                candidate_points.append(candidate)

        candidate_transformed = []
        for point in candidate_points:
            ctx = evaluator.transform(point)
            candidate_transformed.append(_emd_rep_from_ctx(ctx))

        next_beam = _select_farthest_beam(
            candidate_points, candidate_transformed, beam_width=beam_width, rng=rng,
        )

        if not next_beam:
            filter_notes.append(
                f"operator {op_idx} ({op_name}) produced no valid beam candidates; using original search space."
            )
            return _empty_result("; ".join(filter_notes))

        beam_points = next_beam
        print(f"[SensitivityFilter] op#{op_idx} {op_name} retained beam pipelines:")
        for beam_idx, beam_point in enumerate(beam_points, start=1):
            print(f"[SensitivityFilter]   beam[{beam_idx}] = {beam_point}")
        selected_by_operator.append(
            {
                "operator_index": op_idx,
                "operator": op_name,
                "selected_values": retained_values,
                "selected_count": len(retained_values),
                "num_total_values": len(values),
                "planned_num_values": len(planned_values),
                "beam_size_after_selection": len(beam_points),
            }
        )

    final_search_space = [
        list(point)
        for point in search_space
        if all(repr(param) in retained_keys_by_idx[i] for i, (_, param) in enumerate(point))
    ]
    if not final_search_space:
        return _empty_result("beam search returned no final pipelines")

    return {
        "metric_name": metric_name,
        "original_size": len(search_space),
        "filtered_size": len(final_search_space),
        "used_original_space": False,
        "selected_by_operator": selected_by_operator,
        "search_space": final_search_space,
        "filter_skipped_reason": "; ".join(filter_notes) if filter_notes else None,
        "beam_width": int(beam_width),
        "sensitivity_materialization_budget": plan["budget"],
        "estimated_sensitivity_materializations": plan["estimated_cost"],
    }


def run_operator_sensitivity(
    dataset,
    search_space: Iterable,
    evaluator: SearchEvaluator,
    *,
    random_state: int = 42,
    output_dir: str = "plots/sensitivity",
    distance_mode: str = "base",
):
    """Per-operator sensitivity scan around a single base point.

    Uses the provided evaluator (already loaded with the dataset splits).
    """
    search_space = list(search_space)
    if not search_space:
        raise ValueError("search_space is empty.")

    distance_mode = str(distance_mode).strip().lower()
    if distance_mode not in {"base", "adjacent"}:
        raise ValueError("distance_mode must be one of: base, adjacent")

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
            rep = _emd_rep_from_ctx(ctx)
            metrics = evaluator.evaluate(p)
            points.append((param, p))
            transformed.append(rep)
            metric_rows.append(metrics)
            if rep is not None:
                valid_values.append(param)

        is_numeric = _is_all_numeric([p[0] for p in points])
        ordered_idx = _ordered_value_indices([p[0] for p in points])

        if distance_mode == "base":
            emd_to_base = [
                math.nan if (rep is None or base_Xtr is None) else _emd_between_reps(base_Xtr, rep)
                for rep in transformed
            ]

            op_csv = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}.csv"
            with op_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "dataset", "operator_index", "operator",
                    "param_value", "param_repr", "valid", "emd_to_base_point",
                    "metric_name", "val_score", "test_score", "train_score",
                ])
                for i in ordered_idx:
                    param, _ = points[i]
                    Xi = _rep_X(transformed[i])
                    m = metric_rows[i]
                    row = [
                        str(dataset), op_idx, op_name, str(param), repr(param),
                        Xi is not None, emd_to_base[i],
                        str(m.get("metric_name", metric_name)),
                        float(m.get("val_score", 0.0)),
                        float(m.get("test_score", 0.0)),
                        float(m.get("train_score", 0.0)),
                    ]
                    writer.writerow(row)
                    all_rows.append(row)

            x_labels = [str(points[i][0]) for i in ordered_idx]
            y_vals = [emd_to_base[i] for i in ordered_idx]

            if is_numeric:
                plt.figure(figsize=(8, 4))
                plt.plot([float(points[i][0]) for i in ordered_idx], y_vals, marker="o")
                plt.xlabel("Parameter value")
            else:
                plt.figure(figsize=(10, 4))
                plt.plot(range(len(ordered_idx)), y_vals, marker="o")
                plt.xticks(range(len(ordered_idx)), x_labels, rotation=45, ha="right")
                plt.xlabel("Parameter value")

            plt.ylabel("EMD to base point")
            plt.title(f"{tag} | {op_name} (index={op_idx})")
            plt.tight_layout()
            plot_path = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
        else:
            adjacent_rows = []
            y_vals = []
            for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:]):
                left_param, _ = points[left_i]
                right_param, _ = points[right_i]
                left_rep = transformed[left_i]
                right_rep = transformed[right_i]
                if left_rep is None or right_rep is None:
                    emd_adj = math.nan
                else:
                    emd_adj = _emd_between_reps(left_rep, right_rep)
                y_vals.append(emd_adj)
                adjacent_rows.append([
                    str(dataset), op_idx, op_name,
                    str(left_param), repr(left_param),
                    str(right_param), repr(right_param),
                    left_rep is not None and right_rep is not None, emd_adj,
                ])

            op_csv = out_dir / f"operator_{op_idx:02d}_{_safe_name(op_name)}_adjacent.csv"
            with op_csv.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "dataset", "operator_index", "operator",
                    "left_param_value", "left_param_repr",
                    "right_param_value", "right_param_repr",
                    "valid_pair", "emd_adjacent",
                ])
                writer.writerows(adjacent_rows)
                all_rows.extend(adjacent_rows)

            if is_numeric:
                x_plot = [
                    (float(points[left_i][0]) + float(points[right_i][0])) / 2.0
                    for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:])
                ]
                plt.figure(figsize=(8, 4))
                plt.plot(x_plot, y_vals, marker="o")
                plt.xlabel("Adjacent parameter midpoint")
            else:
                x_labels = [
                    f"{points[left_i][0]}->{points[right_i][0]}"
                    for left_i, right_i in zip(ordered_idx[:-1], ordered_idx[1:])
                ]
                plt.figure(figsize=(10, 4))
                plt.plot(range(len(x_labels)), y_vals, marker="o")
                plt.xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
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
            plt.figure(figsize=(8, 4))
        else:
            x_metric = list(range(len(ordered_idx)))
            plt.figure(figsize=(10, 4))

        plt.plot(x_metric, [val_scores[i] for i in ordered_idx], marker="o", label="val_score")
        plt.plot(x_metric, [test_scores[i] for i in ordered_idx], marker="o", label="test_score")
        plt.plot(x_metric, [train_scores[i] for i in ordered_idx], marker="o", label="train_score")

        if not is_numeric:
            plt.xticks(x_metric, [str(points[i][0]) for i in ordered_idx], rotation=45, ha="right")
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
        summary_rows.append({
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
        })

    all_csv = out_dir / "all_operator_sensitivity.csv"
    with all_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        if distance_mode == "base":
            writer.writerow([
                "dataset", "operator_index", "operator",
                "param_value", "param_repr", "valid", "emd_to_base_point",
                "metric_name", "val_score", "test_score", "train_score",
            ])
        else:
            writer.writerow([
                "dataset", "operator_index", "operator",
                "left_param_value", "left_param_repr",
                "right_param_value", "right_param_repr",
                "valid_pair", "emd_adjacent",
            ])
        writer.writerows(all_rows)

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "operator_index", "operator", "distance_mode",
            "num_values", "num_valid_values", "max_emd", "mean_emd",
            "metric_name", "best_val_score", "mean_val_score",
            "csv_path", "plot_path", "metric_plot_path",
        ])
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
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        operator_index = int(rows[0].get("operator_index", 0))
        operator_name = str(rows[0].get("operator", ""))
        dataset = str(rows[0].get("dataset", ""))

        value_changes: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if str(row.get("valid_pair", "")).strip().lower() != "true":
                continue
            try:
                emd = float(row.get("emd_adjacent", "nan"))
            except Exception:
                continue
            if math.isnan(emd):
                continue

            for side in ("left", "right"):
                value = str(row.get(f"{side}_param_value", ""))
                value_repr = str(row.get(f"{side}_param_repr", ""))
                info = value_changes.setdefault(
                    value_repr, {"value": value, "repr": value_repr, "changes": []}
                )
                info["changes"].append(emd)

        scored = [
            (float(np.mean(info["changes"])), info["value"], info["repr"], len(info["changes"]))
            for info in value_changes.values()
            if info["changes"]
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        for rank, (score, value, value_repr, n_neighbors) in enumerate(scored[:top_k], start=1):
            sampled_rows.append({
                "dataset": dataset,
                "operator_index": operator_index,
                "operator": operator_name,
                "rank": rank,
                "selected_param_value": value,
                "selected_param_repr": value_repr,
                "change_score": score,
                "num_neighbor_pairs": n_neighbors,
                "source_csv": str(csv_path),
            })

    out_csv = sensitivity_dir / f"sampled_top_{top_k}_points.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "operator_index", "operator", "rank",
            "selected_param_value", "selected_param_repr",
            "change_score", "num_neighbor_pairs", "source_csv",
        ])
        writer.writeheader()
        writer.writerows(sampled_rows)

    print(f"Saved sampled top-{top_k} points: {out_csv}")
    return {
        "sensitivity_dir": str(sensitivity_dir),
        "top_k": top_k,
        "sampled_csv": str(out_csv),
        "num_rows": len(sampled_rows),
    }
