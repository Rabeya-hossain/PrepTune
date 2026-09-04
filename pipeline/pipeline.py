from __future__ import annotations


class Pipeline:
    def __init__(self, tfs):
        self.tfs = tfs

    def fit_transform(self, X, y=None):
        for tf in self.tfs:
            if getattr(tf, "requires_y", False):
                out = tf.fit_transform(X, y)
            else:
                try:
                    out = tf.fit_transform(X, y)
                except TypeError:
                    out = tf.fit_transform(X)
            if out is None:
                return None
            if isinstance(out, tuple) and len(out) == 2:
                X, y = out
            else:
                X = out
        return X, y

    def transform(self, X):
        for tf in self.tfs:
            X = tf.transform(X)
        return X

    def apply(self, Xtr, Xte, ytr=None, yte=None):
        out = self.fit_transform(Xtr, ytr)
        if out is None:
            return None
        Xtr_t, ytr_t = out
        Xte_t = self.transform(Xte)
        return Xtr_t, Xte_t, ytr_t, yte

    def get_feature_names_out(self, input_features):
        """Return fitted output names, including names for generated features."""
        names = [str(name) for name in input_features]
        for tf in self.tfs:
            method = getattr(tf, "method", tf.__class__.__name__.lower())
            if method == "feature_selection":
                names = [names[int(i)] for i in tf.idx]
            elif method == "variancethreshold":
                names = [name for name, keep in zip(names, tf.selector.get_support()) if keep]
            elif method == "polynomialfeatures":
                names = tf.poly.get_feature_names_out(names).astype(str).tolist()
            elif method in {"randomtreesembedding", "nystroem", "rbf_sampler"}:
                output_dim = (tf.embedder if method == "randomtreesembedding" else tf._fitted).transform(
                    [[0.0] * len(names)]
                ).shape[1]
                generated = [f"{method}_{i}" for i in range(output_dim)]
                names = names + generated if getattr(tf, "concat_original", False) else generated
            elif method == "poly_append" and tf._poly is not None:
                expanded = tf._poly.get_feature_names_out(names[:tf._kk]).astype(str).tolist()
                names = names + expanded[tf._kk:]
            elif method == "woe" and getattr(tf, "keep_original", False):
                names = names + [f"woe({name})" for name in names]
            elif method in {"kbins", "discretizer"} and getattr(tf, "encode", None) == "onehot":
                cols = tf._active_columns
                other = [name for i, name in enumerate(names) if i not in cols]
                selected = [names[i] for i in cols]
                binned = tf.kbins.get_feature_names_out(selected).astype(str).tolist()
                names = other + binned
        return names
