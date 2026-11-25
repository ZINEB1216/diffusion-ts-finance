"""Preprocessing : log-returns, normalisation, fenêtrage.
Owner : membre B.

Règle d'or anti-fuite : les statistiques de normalisation (mean, std) se
calculent sur le TRAIN uniquement, puis s'appliquent au val/test.
"""
import numpy as np


def to_log_returns(prices, eps=1e-8):
    """Prix -> log-rendements. prices : array 1D ou 2D (T,) / (T, D)."""
    prices = np.asarray(prices, dtype=np.float64)
    return np.diff(np.log(prices + eps), axis=0)


class Standardizer:
    """Normalisation z-score, ajustée sur le train seulement."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x_train):                      # x_train : (N, L, D) ou (T, D)
        axis = tuple(range(x_train.ndim - 1))
        self.mean = x_train.mean(axis=axis, keepdims=True)
        self.std = x_train.std(axis=axis, keepdims=True) + 1e-8
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse_transform(self, x):
        return x * self.std + self.mean


def sliding_windows(series, window, stride=1):
    """Découpe une série (T, D) en fenêtres (N, window, D)."""
    series = np.asarray(series)
    T = series.shape[0]
    idx = range(0, T - window + 1, stride)
    return np.stack([series[i:i + window] for i in idx], axis=0)
