from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder


def load_and_prepare(path, test_size=0.2, random_state=42, stratify=False):
    if path.endswith(".csv"):
        df = pd.read_csv(path)

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        cat_cols = X.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            enc = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            X[cat_cols] = enc.fit_transform(X[cat_cols])

        X = X.to_numpy(dtype=float)

        if y.dtype == "object" or str(y.dtype).startswith("category"):
            y = LabelEncoder().fit_transform(y)

        y = y.astype(int)

    elif path == "secom":
        url_data = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data"
        url_labels = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data"

        print("Loading SECOM dataset from UCI repository...")
        print("URL:", url_data)

        df = pd.read_csv(url_data, sep=r"\s+", header=None)
        labels_df = pd.read_csv(
            url_labels, sep=r"\s+", header=None, names=["label", "timestamp"]
        )

        X = df
        y = labels_df["label"]

        y = (y == 1).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        return X_train, X_test, y_train, y_test

    else:
        X, y = fetch_openml(
            name=path,
            version=1,
            parser="auto",
            return_X_y=True,
        )
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify and len(np.unique(y)) > 1 else None,
    )

    return Xtr, Xte, ytr, yte
