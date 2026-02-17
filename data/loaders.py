

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer


def load_and_prepare(
    path, test_size=0.2, val_size=0.2, random_state=42, stratify=False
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
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        val_ratio = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_ratio,
            random_state=random_state,
            stratify=y_temp,
        )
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
        stratify=y if stratify and len(np.unique(y)) > 1 else None,
    )

    val_ratio = val_size / (1.0 - test_size)
    Xtr, Xval, ytr, yval = train_test_split(
        X_temp,
        y_temp,
        test_size=val_ratio,
        random_state=random_state,
        stratify=y_temp if stratify and len(np.unique(y_temp)) > 1 else None,
    )

    # Impute missing categorical values with mode, then one-hot encode categorical features.
    if isinstance(Xtr, pd.DataFrame):
        cat_cols = Xtr.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) > 0:
            cat_imputer = SimpleImputer(strategy="most_frequent")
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

            num_cols = Xtr.select_dtypes(include=["number"]).columns
            Xtr_num = Xtr[num_cols].to_numpy(dtype=float)
            Xval_num = Xval[num_cols].to_numpy(dtype=float)
            Xte_num = Xte[num_cols].to_numpy(dtype=float)

            Xtr = np.concatenate([Xtr_num, Xtr_cat_ohe], axis=1)
            Xval = np.concatenate([Xval_num, Xval_cat_ohe], axis=1)
            Xte = np.concatenate([Xte_num, Xte_cat_ohe], axis=1)
        else:
            Xtr = Xtr.to_numpy(dtype=float)
            Xval = Xval.to_numpy(dtype=float)
            Xte = Xte.to_numpy(dtype=float)

    # Remove columns that are all missing in training (mirror DiffPrep logic)
    if isinstance(Xtr, np.ndarray):
        keep = ~np.all(np.isnan(Xtr), axis=0)
        Xtr = Xtr[:, keep]
        Xval = Xval[:, keep]
        Xte = Xte[:, keep]
    else:
        is_all_na = Xtr.isnull().values.all(axis=0)
        columns = Xtr.columns[~is_all_na]
        Xtr = Xtr[columns]
        Xval = Xval[columns]
        Xte = Xte[columns]

    return Xtr, Xval, Xte, ytr, yval, yte
