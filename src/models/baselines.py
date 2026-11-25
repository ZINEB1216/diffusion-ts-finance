"""Baselines pour l'étude comparative (phase 2).
Owner : membre C.

Elles doivent respecter la MÊME interface d'évaluation que le modèle de
diffusion : produire, pour chaque série, soit un point, soit (idéalement)
plusieurs échantillons, afin de calculer les mêmes métriques (CRPS, RMSE masqué).
"""
import numpy as np
import torch


# ----------------------------------------------------------------------
# Baseline 1 — interpolation linéaire (imputation). Déterministe.
# Simple, utile comme plancher de performance.
# ----------------------------------------------------------------------
def linear_interpolation_impute(x0, cond_mask):
    """x0, cond_mask : (B, L, D). Renvoie la série complétée par interpolation
    linéaire sur les points masqués (cond_mask==0)."""
    x = x0.clone().cpu().numpy()
    m = cond_mask.cpu().numpy().astype(bool)
    B, L, D = x.shape
    out = x.copy()
    for b in range(B):
        for d in range(D):
            idx = np.arange(L)
            obs = m[b, :, d]
            if obs.sum() >= 2:
                out[b, ~obs, d] = np.interp(idx[~obs], idx[obs], x[b, obs, d])
    return torch.from_numpy(out).to(x0.device)


# ----------------------------------------------------------------------
# Baseline 2 — DeepAR (prévision probabiliste autorégressive).
# TODO (phase 2) : wrapper autour de GluonTS DeepAREstimator.
# Doit renvoyer des échantillons pour un CRPS comparable.
# ----------------------------------------------------------------------
class DeepARBaseline:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("À implémenter avec gluonts.torch DeepAREstimator")


# ----------------------------------------------------------------------
# Baseline 3 — ARIMA / GARCH (classique, pour la finance).
# TODO (phase 3) : statsmodels / arch. Pour la prévision de volatilité.
# ----------------------------------------------------------------------
class ArimaBaseline:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("À implémenter avec statsmodels / arch")
