"""Model building and evaluation for sklearn and PyTorch classifiers."""
from __future__ import annotations

import random
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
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


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def normalize_metric_name(metric: str) -> str:
    aliases = {
        "acc": "accuracy",
        "accuracy": "accuracy",
        "auc": "auc",
        "roc_auc": "auc",
        "f1": "f1",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
        "f1_micro": "f1_micro",
    }
    name = str(metric).strip().lower()
    if name not in aliases:
        raise ValueError(
            f"Unsupported metric: {metric}. "
            "Choose from: accuracy, auc, f1, f1_macro, f1_weighted, f1_micro"
        )
    return aliases[name]


def _metric_score(y_true, y_pred, metric_name: str) -> float:
    if metric_name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric_name == "auc":
        unique = np.unique(y_true)
        if len(unique) != 2:
            raise ValueError("AUC is currently supported only for binary classification datasets.")
        return float(roc_auc_score(y_true, y_pred))
    if metric_name == "f1":
        average = "binary" if len(np.unique(y_true)) <= 2 else "macro"
        return float(f1_score(y_true, y_pred, average=average))
    if metric_name == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric_name == "f1_weighted":
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric_name == "f1_micro":
        return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    raise ValueError(f"Unsupported metric: {metric_name}")


def _build_metrics(
    ytr,
    ytr_pred,
    yval,
    yval_pred,
    yte,
    yte_pred,
    metric_name: str,
    *,
    ytr_score=None,
    yval_score=None,
    yte_score=None,
) -> Dict:
    train_metric_input = ytr_score if metric_name == "auc" else ytr_pred
    val_metric_input = yval_score if metric_name == "auc" else yval_pred
    test_metric_input = yte_score if metric_name == "auc" else yte_pred
    return {
        "metric_name": metric_name,
        "train_acc": float(accuracy_score(ytr, ytr_pred)),
        "val_acc": float(accuracy_score(yval, yval_pred)),
        "test_acc": float(accuracy_score(yte, yte_pred)),
        "train_score": _metric_score(ytr, train_metric_input, metric_name),
        "val_score": _metric_score(yval, val_metric_input, metric_name),
        "test_score": _metric_score(yte, test_metric_input, metric_name),
    }


# ---------------------------------------------------------------------------
# Sklearn models
# ---------------------------------------------------------------------------

SKLEARN_MODELS = {"logreg", "rf", "mlp2_relu100", "categoricalNB"}


def _positive_class_index(classes, positive_label=1) -> int:
    classes = list(classes)
    if positive_label in classes:
        return classes.index(positive_label)
    if len(classes) == 2:
        return 1
    raise ValueError("Binary score extraction requires exactly two estimator classes.")


def _binary_score_from_estimator(model, X, *, positive_label=1):
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X))
        if scores.ndim == 2:
            if scores.shape[1] < 2:
                raise ValueError("Binary AUC requires probability scores for both classes.")
            if hasattr(model, "classes_"):
                return scores[:, _positive_class_index(model.classes_, positive_label)]
            return scores[:, 1]
        return scores
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X))
        if scores.ndim == 2:
            if scores.shape[1] < 2:
                raise ValueError("Binary AUC requires decision scores for both classes.")
            if hasattr(model, "classes_"):
                return scores[:, _positive_class_index(model.classes_, positive_label)]
            return scores[:, 1]
        if hasattr(model, "classes_") and len(model.classes_) == 2 and model.classes_[0] == positive_label:
            return -scores
        return scores
    raise ValueError("AUC requires an estimator with predict_proba or decision_function.")


def _categorical_nb_matrix(Xtr, Xval, Xte):
    matrices = [np.asarray(X, dtype=object) for X in (Xtr, Xval, Xte)]
    Xtr_obj = matrices[0]
    encoded = [np.zeros(X.shape, dtype=np.int64) for X in matrices]

    for col_idx in range(Xtr_obj.shape[1]):
        categories = {
            value: idx + 1
            for idx, value in enumerate(dict.fromkeys(Xtr_obj[:, col_idx].tolist()))
            if value == value
        }
        for matrix, out in zip(matrices, encoded):
            out[:, col_idx] = [categories.get(value, 0) for value in matrix[:, col_idx]]

    return tuple(encoded)


def evaluate_sklearn_model(ctx, model_spec: Dict, *, random_state: int, metric_name: str) -> Dict:
    name = model_spec["name"]
    params = dict(model_spec.get("params", {}))

    model_builders = {
        "logreg": lambda p: LogisticRegression(
            **{**p, "random_state": p.get("random_state", random_state)}
        ),
        "rf": lambda p: RandomForestClassifier(
            **{**p, "random_state": p.get("random_state", random_state)}
        ),
        "mlp2_relu100": lambda p: MLPClassifier(**{
            **p,
            "hidden_layer_sizes": p.get("hidden_layer_sizes", (100,)),
            "activation": p.get("activation", "relu"),
            "random_state": p.get("random_state", random_state),
            "max_iter": p.get("max_iter", 300),
        }),
        "categoricalNB": lambda p: CategoricalNB(**p),
    }

    if name not in model_builders:
        raise ValueError(f"Unsupported sklearn model: {name}")

    set_seeds(random_state)
    model = model_builders[name](params)
    Xtr, Xval, Xte = ctx["Xtr"], ctx["Xval"], ctx["Xte"]
    if name == "categoricalNB":
        Xtr, Xval, Xte = _categorical_nb_matrix(Xtr, Xval, Xte)

    model.fit(Xtr, ctx["ytr"])

    ytr = np.asarray(ctx["ytr"])
    yval = np.asarray(ctx["yval"])
    yte = np.asarray(ctx["yte"])
    ytr_pred = model.predict(Xtr)
    yval_pred = model.predict(Xval)
    yte_pred = model.predict(Xte)

    ytr_score = yval_score = yte_score = None
    if metric_name == "auc":
        ytr_score = _binary_score_from_estimator(model, Xtr)
        yval_score = _binary_score_from_estimator(model, Xval)
        yte_score = _binary_score_from_estimator(model, Xte)

    return _build_metrics(
        ytr,
        ytr_pred,
        yval,
        yval_pred,
        yte,
        yte_pred,
        metric_name,
        ytr_score=ytr_score,
        yval_score=yval_score,
        yte_score=yte_score,
    )


# ---------------------------------------------------------------------------
# PyTorch models
# ---------------------------------------------------------------------------

TORCH_MODELS = {"torch_nn2_relu100", "diffprep_logreg"}


def _torch_tensors(ctx, device):
    import torch
    return (
        torch.tensor(np.asarray(ctx["Xtr"]), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(ctx["ytr"]), dtype=torch.long, device=device),
        torch.tensor(np.asarray(ctx["Xval"]), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(ctx["yval"]), dtype=torch.long, device=device),
        torch.tensor(np.asarray(ctx["Xte"]), dtype=torch.float32, device=device),
        torch.tensor(np.asarray(ctx["yte"]), dtype=torch.long, device=device),
    )


def _torch_predict(model, x):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.argmax(model(x), dim=1).detach().cpu().numpy()


def _torch_binary_score(model, x):
    import torch
    model.eval()
    with torch.no_grad():
        logits = model(x)
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError("AUC is currently supported only for binary classification torch models.")
        probs = torch.softmax(logits, dim=1)
        return probs[:, 1].detach().cpu().numpy()


def _build_torch_model(name: str, params: Dict, input_dim: int, num_classes: int):
    import torch.nn as nn
    if name == "torch_nn2_relu100":
        return nn.Sequential(
            nn.Linear(input_dim, int(params["hidden_dim"])),
            nn.ReLU(),
            nn.Dropout(float(params["dropout"])),
            nn.Linear(int(params["hidden_dim"]), num_classes),
        )
    if name == "diffprep_logreg":
        return nn.Linear(input_dim, num_classes)
    raise ValueError(f"Unsupported torch model: {name}")


def evaluate_torch_model(ctx, model_spec: Dict, *, random_state: int, metric_name: str) -> Dict:
    import torch
    import torch.nn as nn

    name = model_spec["name"]
    params = dict(model_spec.get("params", {}))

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
    elif name == "diffprep_logreg":
        params.setdefault("lr", 1e-2)
        params.setdefault("weight_decay", 0.0)
        params.setdefault("epochs", 50)
        params.setdefault("batch_size", 256)
        params.setdefault("optimizer", "adam")
        use_early_stopping = False
    else:
        raise ValueError(f"Unsupported torch model: {name}")

    set_seeds(random_state)
    device = params.get("device", "cpu")
    Xtr, ytr, Xval, yval, Xte, yte = _torch_tensors(ctx, device)

    model = _build_torch_model(name, params, Xtr.shape[1], int(torch.max(ytr).item() + 1)).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer_name = str(params.get("optimizer", "adamw")).lower()
    optimizer_cls = torch.optim.Adam if optimizer_name == "adam" else torch.optim.AdamW
    optimizer = optimizer_cls(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )

    n = Xtr.shape[0]
    idx = torch.arange(n, device=device)
    batch_size = int(params["batch_size"])
    patience = int(params.get("patience", 10))
    min_delta = float(params.get("min_delta", 0.0))

    best_state, best_val_loss, wait = None, float("inf"), 0
    for _ in range(int(params["epochs"])):
        model.train()
        perm = idx[torch.randperm(n, device=device)]
        for i in range(0, n, batch_size):
            batch_idx = perm[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            criterion(model(Xtr[batch_idx]), ytr[batch_idx]).backward()
            optimizer.step()

        if use_early_stopping:
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(Xval), yval).item())
            if val_loss < (best_val_loss - min_delta):
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
    ytr_pred = _torch_predict(model, Xtr)
    yval_pred = _torch_predict(model, Xval)
    yte_pred = _torch_predict(model, Xte)

    ytr_score = yval_score = yte_score = None
    if metric_name == "auc":
        ytr_score = _torch_binary_score(model, Xtr)
        yval_score = _torch_binary_score(model, Xval)
        yte_score = _torch_binary_score(model, Xte)

    return _build_metrics(
        ytr_np,
        ytr_pred,
        yval_np,
        yval_pred,
        yte_np,
        yte_pred,
        metric_name,
        ytr_score=ytr_score,
        yval_score=yval_score,
        yte_score=yte_score,
    )
