from __future__ import annotations


class Pipeline:
    def __init__(self, tfs):
        self.tfs = tfs

    def fit_transform(self, X, y=None):
        for tf in self.tfs:
            out = tf.fit_transform(X, y)
            if out is None:
                return None
            X, y = out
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
