

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer


def _print_split_summary(Xtr, Xval, Xte, ytr, yval, yte):
    labels_tr, counts_tr = np.unique(np.asarray(ytr), return_counts=True)
    labels_val, counts_val = np.unique(np.asarray(yval), return_counts=True)
    labels_te, counts_te = np.unique(np.asarray(yte), return_counts=True)

    train_counts = {int(lbl): int(cnt) for lbl, cnt in zip(labels_tr, counts_tr)}
    val_counts = {int(lbl): int(cnt) for lbl, cnt in zip(labels_val, counts_val)}
    test_counts = {int(lbl): int(cnt) for lbl, cnt in zip(labels_te, counts_te)}

    print(f"Split shapes -> train: {Xtr.shape}, validation: {Xval.shape}, test: {Xte.shape}")
    print(
        "Class counts -> "
        f"train: {train_counts}, "
        f"validation: {val_counts}, "
        f"test: {test_counts}"
    )


def load_and_prepare(
    path,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    stratify=True,
    return_feature_parts=False,
    cat_imputation="mode",
):
    if path.endswith(".csv"):
        df = pd.read_csv(path)

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Drop rows with missing target labels
        if y.isna().any():
            mask = ~y.isna()
            X = X[mask]
            y = y[mask]

        # Normalize labels to 0..C-1
        y = LabelEncoder().fit_transform(y.to_numpy())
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
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        val_ratio = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_ratio,
            random_state=random_state,
            
        )
        _print_split_summary(X_train, X_val, X_test, y_train, y_val, y_test)
        return X_train, X_val, X_test, y_train, y_val, y_test

    else:
        try:
            X, y = fetch_openml(
                name=path,
                version=1,
                parser="auto",
                return_X_y=True,
                as_frame=True,
            )
        except TypeError:
            X, y = fetch_openml(
                name=path,
                version=1,
                parser="auto",
                return_X_y=True,
            )
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        y = np.asarray(y)
        y = LabelEncoder().fit_transform(y)
        y = y.astype(int)

    X_temp, Xte, y_temp, yte = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        # stratify=y if stratify and len(np.unique(y)) > 1 else None,
    )

    val_ratio = val_size / (1.0 - test_size)
    Xtr, Xval, ytr, yval = train_test_split(
        X_temp,
        y_temp,
        test_size=val_ratio,
        random_state=random_state,
        # stratify=y_temp if stratify and len(np.unique(y_temp)) > 1 else None,
    )
    _print_split_summary(Xtr, Xval, Xte, ytr, yval, yte)

    # Split numeric/categorical after train/val/test split.
    if isinstance(Xtr, pd.DataFrame):
        cat_cols = Xtr.select_dtypes(include=["object", "category", "bool"]).columns
        num_cols = Xtr.columns.difference(cat_cols)

        Xtr_num = Xtr[num_cols].to_numpy(dtype=float) if len(num_cols) > 0 else np.empty((len(Xtr), 0))
        Xval_num = Xval[num_cols].to_numpy(dtype=float) if len(num_cols) > 0 else np.empty((len(Xval), 0))
        Xte_num = Xte[num_cols].to_numpy(dtype=float) if len(num_cols) > 0 else np.empty((len(Xte), 0))

        # Remove numeric columns that are all missing in training.
        if Xtr_num.shape[1] > 0:
            keep = ~np.all(np.isnan(Xtr_num), axis=0)
            Xtr_num = Xtr_num[:, keep]
            Xval_num = Xval_num[:, keep]
            Xte_num = Xte_num[:, keep]

        if len(cat_cols) > 0:
            if cat_imputation == "mode":
                cat_imputer = SimpleImputer(strategy="most_frequent")
            elif cat_imputation == "dummy":
                cat_imputer = SimpleImputer(strategy="constant", fill_value="dummy")
            else:
                raise ValueError(
                    f"Unsupported cat_imputation: {cat_imputation}. "
                    "Use 'mode' or 'dummy'."
                )
            Xtr_cat = cat_imputer.fit_transform(Xtr[cat_cols])
            Xval_cat = cat_imputer.transform(Xval[cat_cols])
            Xte_cat = cat_imputer.transform(Xte[cat_cols])

            try:
                ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
            Xtr_cat_ohe = ohe.fit_transform(Xtr_cat)
            Xval_cat_ohe = ohe.transform(Xval_cat)
            Xte_cat_ohe = ohe.transform(Xte_cat)
        else:
            Xtr_cat_ohe = np.empty((len(Xtr), 0))
            Xval_cat_ohe = np.empty((len(Xval), 0))
            Xte_cat_ohe = np.empty((len(Xte), 0))
    else:
        Xtr_num = np.asarray(Xtr, dtype=float)
        Xval_num = np.asarray(Xval, dtype=float)
        Xte_num = np.asarray(Xte, dtype=float)

        keep = ~np.all(np.isnan(Xtr_num), axis=0)
        Xtr_num = Xtr_num[:, keep]
        Xval_num = Xval_num[:, keep]
        Xte_num = Xte_num[:, keep]

        Xtr_cat_ohe = np.empty((Xtr_num.shape[0], 0))
        Xval_cat_ohe = np.empty((Xval_num.shape[0], 0))
        Xte_cat_ohe = np.empty((Xte_num.shape[0], 0))

    if return_feature_parts:
        Xtr = {"num": Xtr_num, "cat": Xtr_cat_ohe}
        Xval = {"num": Xval_num, "cat": Xval_cat_ohe}
        Xte = {"num": Xte_num, "cat": Xte_cat_ohe}
    else:
        Xtr = np.concatenate([Xtr_num, Xtr_cat_ohe], axis=1)
        Xval = np.concatenate([Xval_num, Xval_cat_ohe], axis=1)
        Xte = np.concatenate([Xte_num, Xte_cat_ohe], axis=1)

    return Xtr, Xval, Xte, ytr, yval, yte
