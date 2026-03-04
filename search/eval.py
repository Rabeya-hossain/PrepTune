from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

from HPO_feb.data import load_and_prepare
from HPO_feb.pipeline import build_pipeline
from HPO_feb.search.bayes import bayes_search
from HPO_feb.search.ucb import ucb_cluster_search


def _set_seeds(seed: int) -> None:
    import random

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


def _point_key(point):
    return tuple((op, repr(param)) for op, param in point)


def _normalize_metric_name(metric: str) -> str:
    name = str(metric).strip().lower()
    aliases = {
        "acc": "accuracy",
        "accuracy": "accuracy",
        "f1": "f1",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "f1_micro": "f1_micro",
    }
    if name not in aliases:
        raise ValueError(
            f"Unsupported metric: {metric}. "
            "Choose from: accuracy, f1, f1_macro, f1_weighted, f1_micro"
        )
    return aliases[name]


def _metric_score(y_true, y_pred, metric_name: str) -> float:
    if metric_name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric_name == "f1":
        return float(f1_score(y_true, y_pred, zero_division=0))
    if metric_name == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric_name == "f1_weighted":
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric_name == "f1_micro":
        return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    raise ValueError(f"Unsupported metric: {metric_name}")


def _build_metrics(ytr, ytr_pred, yval, yval_pred, yte, yte_pred, metric_name: str) -> Dict[str, float]:
    return {
        "metric_name": metric_name,
        "train_acc": float(accuracy_score(ytr, ytr_pred)),
        "val_acc": float(accuracy_score(yval, yval_pred)),
        "test_acc": float(accuracy_score(yte, yte_pred)),
        "train_score": _metric_score(ytr, ytr_pred, metric_name),
        "val_score": _metric_score(yval, yval_pred, metric_name),
        "test_score": _metric_score(yte, yte_pred, metric_name),
    }


def _split_parts(X):
    if isinstance(X, dict) and "num" in X and "cat" in X:
        return np.asarray(X["num"]), np.asarray(X["cat"])
    X_arr = np.asarray(X)
    return X_arr, np.empty((len(X_arr), 0))


def _join_features(X_num, X_cat):
    X_num = np.asarray(X_num)
    X_cat = np.asarray(X_cat)
    if X_cat.shape[1] == 0:
        return X_num
    if X_num.shape[1] == 0:
        return X_cat
    return np.concatenate([X_num, X_cat], axis=1)


def _torch_tensors(ctx, device):
    import torch

    Xtr = torch.tensor(np.asarray(ctx["Xtr"]), dtype=torch.float32, device=device)
    ytr = torch.tensor(np.asarray(ctx["ytr"]), dtype=torch.long, device=device)
    Xval = torch.tensor(np.asarray(ctx["Xval"]), dtype=torch.float32, device=device)
    yval = torch.tensor(np.asarray(ctx["yval"]), dtype=torch.long, device=device)
    Xte = torch.tensor(np.asarray(ctx["Xte"]), dtype=torch.float32, device=device)
    yte = torch.tensor(np.asarray(ctx["yte"]), dtype=torch.long, device=device)
    return Xtr, ytr, Xval, yval, Xte, yte


def _torch_predict(model, x):
    import torch

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(x), dim=1)
        return preds.detach().cpu().numpy()


def _evaluate_torch_model(ctx, model_spec: Dict, *, random_state: int, metric_name: str):
    import torch
    import torch.nn as nn

    name = model_spec["name"]
    params = dict(model_spec.get("params", {}))
    _set_seeds(random_state)

    if name == "torch_nn2_relu100":
        params.setdefault("hidden_dim", 100)
        params.setdefault("dropout", 0.2)
        params.setdefault("lr", 1e-3)
        params.setdefault("weight_decay", 1e-4)
        params.setdefault("epochs", 100)
        params.setdefault("batch_size", 64)
        params.setdefault("patience", 10)
        params.setdefault("min_delta", 0.0)
        params.setdefault("optimizer", "adamw")
        use_early_stopping = True

        def build_model(input_dim, num_classes):
            return nn.Sequential(
                nn.Linear(input_dim, int(params["hidden_dim"])),
                nn.ReLU(),
                nn.Dropout(float(params["dropout"])),
                nn.Linear(int(params["hidden_dim"]), num_classes),
            )

    elif name == "diffprep_logreg":
        params.setdefault("lr", 1e-2)
        params.setdefault("weight_decay", 0.0)
        params.setdefault("epochs", 50)
        params.setdefault("batch_size", 256)
        params.setdefault("optimizer", "adam")
        use_early_stopping = False

        def build_model(input_dim, num_classes):
            return nn.Linear(input_dim, num_classes)

    else:
        raise ValueError(f"Unsupported torch model: {name}")

    device = params.get("device", "cpu")
    Xtr, ytr, Xval, yval, Xte, yte = _torch_tensors(ctx, device)

    model = build_model(Xtr.shape[1], int(torch.max(ytr).item() + 1)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer_name = str(params.get("optimizer", "adamw")).lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
        )

    n = Xtr.shape[0]
    idx = torch.arange(n, device=device)
    batch_size = int(params["batch_size"])
    epochs = int(params["epochs"])

    best_state = None
    best_val_loss = float("inf")
    wait = 0
    patience = int(params.get("patience", 10))
    min_delta = float(params.get("min_delta", 0.0))

    for _ in range(epochs):
        model.train()
        perm = idx[torch.randperm(n, device=device)]
        for i in range(0, n, batch_size):
            batch_idx = perm[i : i + batch_size]
            xb = Xtr[batch_idx]
            yb = ytr[batch_idx]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        if use_early_stopping:
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(Xval), yval).item())
            if val_loss < (best_val_loss - min_delta):
                best_val_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ytr_np = ytr.detach().cpu().numpy()
    yval_np = yval.detach().cpu().numpy()
    yte_np = yte.detach().cpu().numpy()
    return _build_metrics(
        ytr_np,
        _torch_predict(model, Xtr),
        yval_np,
        _torch_predict(model, Xval),
        yte_np,
        _torch_predict(model, Xte),
        metric_name,
    )


def _evaluate_sklearn_model(ctx, model_spec: Dict, *, random_state: int, metric_name: str):
    name = model_spec["name"]
    params = dict(model_spec.get("params", {}))

    model_builders = {
        "logreg": lambda p: LogisticRegression(**p),
        "rf": lambda p: RandomForestClassifier(
            **{**p, "random_state": p.get("random_state", random_state)}
        ),
        "mlp2_relu100": lambda p: MLPClassifier(
            **{
                **p,
                "hidden_layer_sizes": p.get("hidden_layer_sizes", (100,)),
                "activation": p.get("activation", "relu"),
                "random_state": p.get("random_state", random_state),
                "max_iter": p.get("max_iter", 300),
            }
        ),
    }

    if name not in model_builders:
        raise ValueError(f"Unsupported sklearn model: {name}")

    _set_seeds(random_state)
    model = model_builders[name](params)
    model.fit(ctx["Xtr"], ctx["ytr"])

    ytr_pred = model.predict(ctx["Xtr"])
    yval_pred = model.predict(ctx["Xval"])
    yte_pred = model.predict(ctx["Xte"])
    return _build_metrics(
        np.asarray(ctx["ytr"]),
        ytr_pred,
        np.asarray(ctx["yval"]),
        yval_pred,
        np.asarray(ctx["yte"]),
        yte_pred,
        metric_name,
    )


@dataclass
class SearchEvaluator:
    model_spec: Dict
    random_state: int = 42
    metric: str = "accuracy"

    def __post_init__(self):
        self.metric = _normalize_metric_name(self.metric)
        self._transform_cache = {}
        self._metric_cache = {}

    @classmethod
    def from_dataset(
        cls,
        dataset,
        model_spec,
        *,
        test_size=0.2,
        val_size=0.2,
        random_state=42,
        cat_imputation="mode",
        metric="accuracy",
    ):
        Xtr, Xval, Xte, ytr, yval, yte = load_and_prepare(
            dataset,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
            return_feature_parts=True,
            cat_imputation=cat_imputation,
        )
        evaluator = cls(model_spec=model_spec, random_state=random_state, metric=metric)
        evaluator.set_data(Xtr, Xval, Xte, ytr, yval, yte)
        return evaluator

    def set_data(self, Xtr_raw, Xval_raw, Xte_raw, ytr_raw, yval_raw, yte_raw):
        self._transform_cache.clear()
        self._metric_cache.clear()
        self.Xtr_num_raw, self.Xtr_cat_raw = _split_parts(Xtr_raw)
        self.Xval_num_raw, self.Xval_cat_raw = _split_parts(Xval_raw)
        self.Xte_num_raw, self.Xte_cat_raw = _split_parts(Xte_raw)
        self.ytr_raw = ytr_raw
        self.yval_raw = yval_raw
        self.yte_raw = yte_raw

    def transform(self, point):
        key = _point_key(point)
        if key in self._transform_cache:
            return self._transform_cache[key]

        pipe = build_pipeline(point, random_state=self.random_state)
        out = pipe.fit_transform(self.Xtr_num_raw, self.ytr_raw)
        if out is None:
            self._transform_cache[key] = None
            return None

        Xtr_num_t, ytr_t = out
        Xval_num_t = pipe.transform(self.Xval_num_raw)
        Xte_num_t = pipe.transform(self.Xte_num_raw)

        # Row-changing transforms (for example SMOTE or outlier row filtering) are
        # compatible with numeric-only datasets. For mixed data, categorical rows
        # cannot be realigned here, so such points are marked invalid.
        if self.Xtr_cat_raw.shape[1] == 0:
            Xtr_cat_t = np.empty((Xtr_num_t.shape[0], 0))
        elif Xtr_num_t.shape[0] == self.Xtr_cat_raw.shape[0]:
            Xtr_cat_t = self.Xtr_cat_raw
        else:
            self._transform_cache[key] = None
            return None

        if self.Xval_cat_raw.shape[1] == 0:
            Xval_cat_t = np.empty((Xval_num_t.shape[0], 0))
        elif Xval_num_t.shape[0] == self.Xval_cat_raw.shape[0]:
            Xval_cat_t = self.Xval_cat_raw
        else:
            self._transform_cache[key] = None
            return None

        if self.Xte_cat_raw.shape[1] == 0:
            Xte_cat_t = np.empty((Xte_num_t.shape[0], 0))
        elif Xte_num_t.shape[0] == self.Xte_cat_raw.shape[0]:
            Xte_cat_t = self.Xte_cat_raw
        else:
            self._transform_cache[key] = None
            return None

        if ytr_t is None or len(ytr_t) != Xtr_num_t.shape[0]:
            self._transform_cache[key] = None
            return None

        ctx = {
            "Xtr": _join_features(Xtr_num_t, Xtr_cat_t),
            "Xval": _join_features(Xval_num_t, Xval_cat_t),
            "Xte": _join_features(Xte_num_t, Xte_cat_t),
            "ytr": ytr_t,
            "yval": self.yval_raw,
            "yte": self.yte_raw,
        }
        self._transform_cache[key] = ctx
        return ctx

    def evaluate(self, point):
        key = _point_key(point)
        if key in self._metric_cache:
            return self._metric_cache[key]

        ctx = self.transform(point)
        if ctx is None:
            metrics = {
                "metric_name": self.metric,
                "valid": False,
                "train_acc": 0.0,
                "val_acc": 0.0,
                "test_acc": 0.0,
                "train_score": 0.0,
                "val_score": 0.0,
                "test_score": 0.0,
            }
            self._metric_cache[key] = metrics
            return metrics

        model_name = self.model_spec["name"]
        if model_name in {"logreg", "rf", "mlp2_relu100"}:
            metrics = _evaluate_sklearn_model(
                ctx,
                self.model_spec,
                random_state=self.random_state,
                metric_name=self.metric,
            )
        elif model_name in {"torch_nn2_relu100", "diffprep_logreg"}:
            metrics = _evaluate_torch_model(
                ctx,
                self.model_spec,
                random_state=self.random_state,
                metric_name=self.metric,
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        metrics["valid"] = True
        self._metric_cache[key] = metrics
        return metrics


def run_ucb_search(
    dataset,
    search_space: Iterable,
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
    cat_imputation="mode",
    metric="accuracy",
):
    evaluator = SearchEvaluator.from_dataset(
        dataset,
        model_spec,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cat_imputation=cat_imputation,
        metric=metric,
    )

    return ucb_cluster_search(
        search_space,
        evaluator,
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


def run_bayes_search(
    dataset,
    search_space: Iterable,
    model_spec,
    *,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    budget=10,
    initial_sample=12,
    xi=0.01,
    n_estimators=200,
    cat_imputation="mode",
    metric="accuracy",
):
    evaluator = SearchEvaluator.from_dataset(
        dataset,
        model_spec,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        cat_imputation=cat_imputation,
        metric=metric,
    )

    return bayes_search(
        search_space,
        evaluator,
        budget=budget,
        random_state=random_state,
        initial_sample=initial_sample,
        xi=xi,
        n_estimators=n_estimators,
    )
