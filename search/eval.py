from __future__ import annotations

from typing import Callable, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from HPO_feb.data import load_and_prepare
from HPO_feb.metrics.emd import compute_emd_distance_matrix
from HPO_feb.pipeline import build_pipeline
from HPO_feb.search.sampling import lhs_like_sample
from HPO_feb.search.ucb import ucb_cluster_search


def _set_seeds(seed: int):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def make_transform_fn(Xtr_raw, Xval_raw, Xte_raw, ytr_raw, yval_raw, yte_raw):
    cache = {}

    def point_key(point):
        return tuple((op, repr(param)) for op, param in point)

    def transform_fn(point):
        key = point_key(point)
        if key in cache:
            return cache[key]

        pipe = build_pipeline(point, random_state=42)
        out = pipe.fit_transform(Xtr_raw, ytr_raw)
        if out is None:
            cache[key] = None
            return None

        Xtr_t, ytr_t = out
        Xval_t = pipe.transform(Xval_raw)
        Xte_t = pipe.transform(Xte_raw)
        ctx = {
            "Xtr": Xtr_t,
            "Xval": Xval_t,
            "Xte": Xte_t,
            "ytr": ytr_t,
            "yval": yval_raw,
            "yte": yte_raw,
        }
        cache[key] = ctx
        return ctx

    return transform_fn


def make_eval_fn(transform_fn: Callable, model_spec: Dict):
    def make_model():
        if model_spec["name"] == "logreg":
            return LogisticRegression(**model_spec.get("params", {}))
        if model_spec["name"] == "rf":
            params = dict(model_spec.get("params", {}))
            params.setdefault("random_state", 42)
            return RandomForestClassifier(**params)
        if model_spec["name"] == "diffprep_logreg":
            try:
                import torch
                import torch.nn as nn
            except Exception as exc:
                raise RuntimeError("PyTorch is required for diffprep_logreg") from exc

            class DiffPrepLogReg(nn.Module):
                def __init__(self, input_dim, output_dim):
                    super().__init__()
                    self.linear = nn.Linear(input_dim, output_dim)

                def forward(self, x):
                    return self.linear(x)

            return DiffPrepLogReg
        raise ValueError(f"Unknown model: {model_spec['name']}")

    def eval_fn(point):
        ctx = transform_fn(point)
        if ctx is None:
            return 0.0
        name = model_spec["name"]
        if name in {"logreg", "rf"}:
            _set_seeds(42)
            model = make_model()
            model.fit(ctx["Xtr"], ctx["ytr"])
            preds = model.predict(ctx["Xval"])
            return accuracy_score(ctx["yval"], preds)

        if name == "diffprep_logreg":
            import numpy as np
            import torch
            import torch.nn as nn

            _set_seeds(42)
            params = model_spec.get("params", {})
            epochs = int(params.get("epochs", 50))
            lr = float(params.get("lr", 1e-2))
            weight_decay = float(params.get("weight_decay", 0.0))
            batch_size = int(params.get("batch_size", 256))
            device = params.get("device", "cpu")

            Xtr = torch.tensor(np.asarray(ctx["Xtr"]), dtype=torch.float32, device=device)
            ytr = torch.tensor(np.asarray(ctx["ytr"]), dtype=torch.long, device=device)
            Xval = torch.tensor(
                np.asarray(ctx["Xval"]), dtype=torch.float32, device=device
            )
            yval = torch.tensor(
                np.asarray(ctx["yval"]), dtype=torch.long, device=device
            )

            input_dim = Xtr.shape[1]
            num_classes = int(torch.max(ytr).item() + 1)
            ModelCls = make_model()
            model = ModelCls(input_dim, num_classes).to(device)

            criterion = nn.CrossEntropyLoss()
            optim = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )

            n = Xtr.shape[0]
            idx = torch.arange(n, device=device)

            model.train()
            for _ in range(epochs):
                perm = idx[torch.randperm(n, device=device)]
                for i in range(0, n, batch_size):
                    batch_idx = perm[i : i + batch_size]
                    xb = Xtr[batch_idx]
                    yb = ytr[batch_idx]
                    optim.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optim.step()

            model.eval()
            with torch.no_grad():
                logits = model(Xval)
                preds = torch.argmax(logits, dim=1)
                acc = (preds == yval).float().mean().item()
            return float(acc)

        raise ValueError(f"Unknown model: {name}")

    return eval_fn


def run_ucb_search(
    dataset,
    search_space,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    budget=10,
    initial_sample=100,
    initial_clusters=2,
    initial_per_cluster=3,
    refine_clusters=2,
    refine_per_cluster=2,
    refine_additional_ratio=0.3,
    ucb_c=1.0,
):
    Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
        dataset, test_size=test_size, val_size=val_size, random_state=random_state
    )
    transform_fn = make_transform_fn(Xtr, Xval, Xte, ytr, yval, yte)
    eval_fn = make_eval_fn(transform_fn, model_spec)

    return ucb_cluster_search(
        search_space,
        eval_fn,
        transform_fn=transform_fn,
        budget=budget,
        random_state=random_state,
        initial_sample=initial_sample,
        initial_clusters=initial_clusters,
        initial_per_cluster=initial_per_cluster,
        refine_clusters=refine_clusters,
        refine_per_cluster=refine_per_cluster,
        refine_additional_ratio=refine_additional_ratio,
        ucb_c=ucb_c,
    )


def run_initial_grid_search(
    dataset,
    search_space,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    initial_sample=100,
    n_clusters=5,
    output_csv=None,
    plot_path=None,
    show_plot=False,
):
    import csv
    from pathlib import Path

    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.manifold import MDS

    Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
        dataset, test_size=test_size, val_size=val_size, random_state=random_state
    )
    transform_fn = make_transform_fn(Xtr, Xval, Xte, ytr, yval, yte)
    eval_fn = make_eval_fn(transform_fn, model_spec)

    rng = np.random.default_rng(random_state)
    all_points = list(search_space)
    sampled = lhs_like_sample(all_points, min(initial_sample, len(all_points)), rng)

    records = []
    valid_points = []
    datasets = []

    for pt in sampled:
        ctx = transform_fn(pt)
        if ctx is None:
            records.append(
                {"point": pt, "val_acc": 0.0, "test_acc": 0.0, "valid": False}
            )
            continue
        val_acc = float(eval_fn(pt))
        test_acc = float(evaluate_point(pt, transform_fn, model_spec)["test_acc"])
        records.append(
            {
                "point": pt,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "valid": True,
            }
        )
        valid_points.append(pt)
        datasets.append(ctx["Xtr"])

    valid_records = [r for r in records if r["valid"]]
    if not valid_records:
        return None, 0.0, records, {}

    best_record = max(valid_records, key=lambda r: r["val_acc"])
    best_pt = best_record["point"]
    best_acc = float(best_record["val_acc"])

    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["point", "val_accuracy", "test_accuracy", "valid"])
            for r in records:
                writer.writerow(
                    [
                        repr(r["point"]),
                        f"{r['val_acc']:.6f}",
                        f"{r['test_acc']:.6f}",
                        int(r["valid"]),
                    ]
                )

    embed = None
    labels = None
    # if len(valid_points) >= 2:
    #     D = compute_emd_distance_matrix(datasets)
    #     mds = MDS(n_components=2, dissimilarity="precomputed", random_state=random_state)
    #     embed = mds.fit_transform(D)
    #     k = min(n_clusters, len(valid_points))
    #     labels = KMeans(n_clusters=k, random_state=random_state).fit_predict(embed)

    #     if plot_path or show_plot:
    #         import matplotlib.pyplot as plt

    #         accs = np.array([r["test_acc"] for r in valid_records], dtype=float)
    #         x = np.arange(len(accs))
    #         fig, ax = plt.subplots(figsize=(9, 5))
    #         cmap = plt.get_cmap("tab20", k)
    #         ax.scatter(
    #             x,
    #             accs,
    #             c=labels,
    #             cmap=cmap,
    #             s=90,
    #             alpha=0.85,
    #             edgecolor="black",
    #             linewidth=0.3,
    #         )
    #         ax.set_title("Initial Sample Test Accuracy by Cluster")
    #         ax.set_xlabel("Point Index")
    #         ax.set_ylabel("Test Accuracy")
    #         fig.tight_layout()

    #         if plot_path:
    #             plot_path = Path(plot_path)
    #             plot_path.parent.mkdir(parents=True, exist_ok=True)
    #             fig.savefig(plot_path, dpi=160)
    #         if show_plot:
    #             plt.show()
    #         plt.close(fig)

    return best_pt, best_acc, records, {"embed": embed, "labels": labels}


def evaluate_point(point, transform_fn: Callable, model_spec: Dict):
    ctx = transform_fn(point)
    if ctx is None:
        return {"train_acc": 0.0, "val_acc": 0.0, "test_acc": 0.0}

    def make_model():
        if model_spec["name"] == "logreg":
            return LogisticRegression(**model_spec.get("params", {}))
        if model_spec["name"] == "rf":
            params = dict(model_spec.get("params", {}))
            params.setdefault("random_state", 42)
            return RandomForestClassifier(**params)
        if model_spec["name"] == "diffprep_logreg":
            try:
                import torch
                import torch.nn as nn
            except Exception as exc:
                raise RuntimeError("PyTorch is required for diffprep_logreg") from exc

            class DiffPrepLogReg(nn.Module):
                def __init__(self, input_dim, output_dim):
                    super().__init__()
                    self.linear = nn.Linear(input_dim, output_dim)

                def forward(self, x):
                    return self.linear(x)

            return DiffPrepLogReg
        raise ValueError(f"Unknown model: {model_spec['name']}")

    name = model_spec["name"]
    if name in {"logreg", "rf"}:
        _set_seeds(42)
        model = make_model()
        model.fit(ctx["Xtr"], ctx["ytr"])
        train_preds = model.predict(ctx["Xtr"])
        val_preds = model.predict(ctx["Xval"])
        test_preds = model.predict(ctx["Xte"])
        return {
            "train_acc": accuracy_score(ctx["ytr"], train_preds),
            "val_acc": accuracy_score(ctx["yval"], val_preds),
            "test_acc": accuracy_score(ctx["yte"], test_preds),
        }

    if name == "diffprep_logreg":
        import numpy as np
        import torch
        import torch.nn as nn

        _set_seeds(42)
        params = model_spec.get("params", {})
        epochs = int(params.get("epochs", 50))
        lr = float(params.get("lr", 1e-2))
        weight_decay = float(params.get("weight_decay", 0.0))
        batch_size = int(params.get("batch_size", 256))
        device = params.get("device", "cpu")

        Xtr = torch.tensor(np.asarray(ctx["Xtr"]), dtype=torch.float32, device=device)
        ytr = torch.tensor(np.asarray(ctx["ytr"]), dtype=torch.long, device=device)
        Xval = torch.tensor(np.asarray(ctx["Xval"]), dtype=torch.float32, device=device)
        yval = torch.tensor(np.asarray(ctx["yval"]), dtype=torch.long, device=device)
        Xte = torch.tensor(np.asarray(ctx["Xte"]), dtype=torch.float32, device=device)
        yte = torch.tensor(np.asarray(ctx["yte"]), dtype=torch.long, device=device)

        input_dim = Xtr.shape[1]
        num_classes = int(torch.max(ytr).item() + 1)
        ModelCls = make_model()
        model = ModelCls(input_dim, num_classes).to(device)

        criterion = nn.CrossEntropyLoss()
        optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        n = Xtr.shape[0]
        idx = torch.arange(n, device=device)

        model.train()
        for _ in range(epochs):
            perm = idx[torch.randperm(n, device=device)]
            for i in range(0, n, batch_size):
                batch_idx = perm[i : i + batch_size]
                xb = Xtr[batch_idx]
                yb = ytr[batch_idx]
                optim.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optim.step()

        def _acc(x, y):
            model.eval()
            with torch.no_grad():
                logits = model(x)
                preds = torch.argmax(logits, dim=1)
                return (preds == y).float().mean().item()

        return {
            "train_acc": float(_acc(Xtr, ytr)),
            "val_acc": float(_acc(Xval, yval)),
            "test_acc": float(_acc(Xte, yte)),
        }

    raise ValueError(f"Unknown model: {name}")
