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
