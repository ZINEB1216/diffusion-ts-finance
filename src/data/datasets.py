"""Chargement des données.
Owner : membre B.

Deux sources, toutes deux renvoyées au format partagé (B, L, D) :
  - exchange_rate : benchmark financier via GluonTS (phase 1-2).
  - yfinance      : données réelles pour l'application (phase 3).

Chaque loader renvoie un dict :
  {"train", "val", "test"} : tenseurs (N, L, D)
  "scaler"                 : normaliseur ajusté sur le train (pour dé-normaliser)
  "n_features"             : D
"""
import numpy as np
import torch

from .preprocessing import Standardizer, sliding_windows, to_log_returns


def _split_normalize_window(data, window, train_frac, val_frac, device):
    """data (T, D) -> dict de splits (N, window, D). Découpage temporel +
    normalisation ajustée sur le train uniquement (anti-fuite)."""
    T = data.shape[0]
    n_train = int(T * train_frac)
    n_val = int(T * (train_frac + val_frac))
    train_raw, val_raw, test_raw = data[:n_train], data[n_train:n_val], data[n_val:]

    scaler = Standardizer().fit(train_raw)

    def to_tensor(arr):
        windows = sliding_windows(scaler.transform(arr), window)
        return torch.tensor(windows, dtype=torch.float32, device=device)

    return {
        "train": to_tensor(train_raw),
        "val": to_tensor(val_raw),
        "test": to_tensor(test_raw),
        "scaler": scaler,
        "n_features": data.shape[1],
    }


# ----------------------------------------------------------------------
# exchange_rate — benchmark financier (8 devises, quotidien).
# ----------------------------------------------------------------------
def load_exchange_rate(window=50, train_frac=0.7, val_frac=0.1, device="cpu"):
    from gluonts.dataset.repository.datasets import get_dataset

    ds = get_dataset("exchange_rate")
    series = [np.asarray(e["target"], dtype=np.float64) for e in ds.train]
    T = min(len(s) for s in series)
    data = np.stack([s[:T] for s in series], axis=1)            # (T, 8)
    return _split_normalize_window(data, window, train_frac, val_frac, device)


# ----------------------------------------------------------------------
# yfinance — prix réels -> log-rendements.
# ----------------------------------------------------------------------
def load_yfinance(tickers, start, end, window=50, train_frac=0.7, val_frac=0.1,
                  device="cpu"):
    import yfinance as yf

    df = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)["Close"]
    prices = df.dropna().to_numpy(dtype=np.float64)             # (T, D)
    if prices.ndim == 1:
        prices = prices[:, None]
    data = to_log_returns(prices)                              # (T-1, D)
    return _split_normalize_window(data, window, train_frac, val_frac, device)

# ----------------------------------------------------------------------
# electricity — benchmark structuré (consommation horaire, forte saisonnalité).
# ----------------------------------------------------------------------
def load_electricity(window=72, n_series=10, train_frac=0.7, val_frac=0.1, device="cpu"):
    from gluonts.dataset.repository.datasets import get_dataset

    ds = get_dataset("electricity")
    series = [np.asarray(e["target"], dtype=np.float64) for e in list(ds.train)[:n_series]]
    T = min(len(s) for s in series)
    data = np.stack([s[:T] for s in series], axis=1)        # (T, n_series)
    return _split_normalize_window(data, window, train_frac, val_frac, device)
