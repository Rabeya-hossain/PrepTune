import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder


def _print_split_summary(Xtr, Xval, Xte, ytr, yval, yte):
    def _counts(y):
        labels, counts = np.unique(np.asarray(y), return_counts=True)
        return {int(lbl): int(cnt) for lbl, cnt in zip(labels, counts)}

    print(f"Split shapes -> train: {Xtr.shape}, validation: {Xval.shape}, test: {Xte.shape}")
    print(
        "Class counts -> "
        f"train: {_counts(ytr)}, validation: {_counts(yval)}, test: {_counts(yte)}"
    )


def load_and_prepare(
    path,
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    stratify=True,
    return_feature_parts=False,
    cat_imputation="mode",
    cat_encoding="onehot",
    max_missing_ratio=0.9,
):
    if not str(path).endswith(".csv"):
        raise ValueError(f"Only CSV datasets are supported. Got: {path}")

    df = pd.read_csv(path)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    if y.isna().any():
        mask = ~y.isna()
        X = X[mask]
        y = y[mask]
    y = LabelEncoder().fit_transform(y.to_numpy()).astype(int)

    stratify_full = y if stratify and len(np.unique(y)) > 1 else None
    X_temp, Xte, y_temp, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_full,
    )
    val_ratio = val_size / (1.0 - test_size)
    stratify_temp = y_temp if stratify and len(np.unique(y_temp)) > 1 else None
    Xtr, Xval, ytr, yval = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=stratify_temp,
    )
    _print_split_summary(Xtr, Xval, Xte, ytr, yval, yte)

    # Drop columns that are mostly missing based on the training split only.
    missing_ratio = Xtr.isna().mean()
    keep_cols = missing_ratio[missing_ratio <= float(max_missing_ratio)].index
    dropped = len(Xtr.columns) - len(keep_cols)
    if dropped:
        print(
            f"Dropping {dropped} columns with more than "
            f"{100 * float(max_missing_ratio):.0f}% missing values."
        )
    Xtr = Xtr.loc[:, keep_cols]
    Xval = Xval.loc[:, keep_cols]
    Xte = Xte.loc[:, keep_cols]

    cat_cols = Xtr.select_dtypes(include=["object", "category", "bool"]).columns
    num_cols = Xtr.columns.difference(cat_cols)

    def _numeric(df_part):
        if len(num_cols) == 0:
            return np.empty((len(df_part), 0))
        return df_part[num_cols].to_numpy(dtype=float)

    Xtr_num = _numeric(Xtr)
    Xval_num = _numeric(Xval)
    Xte_num = _numeric(Xte)

    if Xtr_num.shape[1] > 0:
        keep = ~np.all(np.isnan(Xtr_num), axis=0)
        Xtr_num = Xtr_num[:, keep]
        Xval_num = Xval_num[:, keep]
        Xte_num = Xte_num[:, keep]
        num_cols = num_cols[keep]

    if len(cat_cols) > 0:
        if cat_imputation == "mode":
            cat_imputer = SimpleImputer(strategy="most_frequent")
        elif cat_imputation == "dummy":
            cat_imputer = SimpleImputer(strategy="constant", fill_value="dummy")
        elif cat_imputation in {"nan", "missing"}:
            cat_imputer = SimpleImputer(strategy="constant", fill_value="nan")
        else:
            raise ValueError(
                f"Unsupported cat_imputation: {cat_imputation}. "
                "Use 'mode', 'dummy', 'nan', or 'missing'."
            )
        Xtr_cat = cat_imputer.fit_transform(Xtr[cat_cols])
        Xval_cat = cat_imputer.transform(Xval[cat_cols])
        Xte_cat = cat_imputer.transform(Xte[cat_cols])

        encoding = str(cat_encoding).strip().lower()
        if encoding in {"onehot", "one_hot", "ohe"}:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        elif encoding in {"label", "labelencoder", "label_encoder"}:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64,
            )
        else:
            raise ValueError(
                f"Unsupported cat_encoding: {cat_encoding}. Use 'onehot' or 'label'."
            )
        Xtr_cat_enc = encoder.fit_transform(Xtr_cat)
        Xval_cat_enc = encoder.transform(Xval_cat)
        Xte_cat_enc = encoder.transform(Xte_cat)
        cat_feature_names = encoder.get_feature_names_out(cat_cols).astype(str).tolist()
    else:
        Xtr_cat_enc = np.empty((len(Xtr), 0))
        Xval_cat_enc = np.empty((len(Xval), 0))
        Xte_cat_enc = np.empty((len(Xte), 0))
        cat_feature_names = []

    if return_feature_parts:
        names = {"num_names": num_cols.astype(str).tolist(), "cat_names": cat_feature_names}
        Xtr_out = {"num": Xtr_num, "cat": Xtr_cat_enc, **names}
        Xval_out = {"num": Xval_num, "cat": Xval_cat_enc, **names}
        Xte_out = {"num": Xte_num, "cat": Xte_cat_enc, **names}
    else:
        Xtr_out = np.concatenate([Xtr_num, Xtr_cat_enc], axis=1)
        Xval_out = np.concatenate([Xval_num, Xval_cat_enc], axis=1)
        Xte_out = np.concatenate([Xte_num, Xte_cat_enc], axis=1)

    def _shape(X):
        if isinstance(X, dict):
            return {k: v.shape for k, v in X.items() if hasattr(v, "shape")}
        return X.shape

    print(
        f"Final shapes -> train: {_shape(Xtr_out)}, "
        f"validation: {_shape(Xval_out)}, test: {_shape(Xte_out)}"
    )
    return Xtr_out, Xval_out, Xte_out, ytr, yval, yte
