"""Unsupervised anomaly detectors: Isolation Forest and PCA reconstruction error."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfTransformer


def _ensure_unseen(df: pd.DataFrame) -> pd.DataFrame:
    if "unseen" in df.columns:
        return df
    out = df.copy()
    out["unseen"] = 0
    return out


class _BaseDetector:
    """Shared TF-IDF + percentile-threshold anomaly detector scaffold."""

    def __init__(self, pct: float = 97):
        self.tf = TfidfTransformer()
        self.pct = pct
        self.cols: list = []
        self._unseen_idx: int | None = None
        self.thr: float = 0.0

    def _fit_model(self, X: np.ndarray) -> None:
        raise NotImplementedError

    def _s(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(self, M_train: pd.DataFrame) -> _BaseDetector:
        M_fit = _ensure_unseen(M_train)
        self.cols = list(M_fit.columns)
        self._unseen_idx = self.cols.index("unseen") if "unseen" in self.cols else None
        X = self.tf.fit_transform(M_fit.values).toarray()
        self._fit_model(X)
        self.thr = float(np.percentile(self._s(X), self.pct))
        return self

    def score(self, M: pd.DataFrame) -> np.ndarray:
        M_aligned = M.reindex(columns=self.cols, fill_value=0)
        X = self.tf.transform(M_aligned.values).toarray()
        return self._s(X)

    def predict(self, M: pd.DataFrame) -> np.ndarray:
        return self.score(M) > self.thr


class Detector(_BaseDetector):
    """TF-IDF + IsolationForest anomaly detector."""

    def __init__(self, n_estimators: int = 200, pct: float = 97, seed: int = 42):
        super().__init__(pct=pct)
        self.iso = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def _fit_model(self, X: np.ndarray) -> None:
        self.iso.fit(X)

    def _s(self, X: np.ndarray) -> np.ndarray:
        base = -self.iso.score_samples(X)
        if self._unseen_idx is not None:
            base = base + X[:, self._unseen_idx]
        return base


class PCADetector(_BaseDetector):
    """TF-IDF + PCA squared reconstruction error anomaly detector."""

    def __init__(self, n_components: float | int = 0.95, pct: float = 97, seed: int = 42):
        super().__init__(pct=pct)
        self.pca = PCA(n_components=n_components, random_state=seed)

    def _fit_model(self, X: np.ndarray) -> None:
        self.pca.fit(X)

    def _s(self, X: np.ndarray) -> np.ndarray:
        Z = self.pca.transform(X)
        X_rec = self.pca.inverse_transform(Z)
        return np.sum((X - X_rec) ** 2, axis=1)
