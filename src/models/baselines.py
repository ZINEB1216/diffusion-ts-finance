"""Baselines déterministes pour l'étude comparative.

Seule l'interpolation linéaire est implémentée ici (référence d'imputation).
Les baselines probabilistes — DeepAR et le prédicteur naïf (SeasonalNaive) —
sont évaluées directement via GluonTS dans le notebook `3_comparaison.ipynb`,
car elles reposent sur l'API d'entraînement/prédiction de cette bibliothèque.
"""
import numpy as np
import torch


def linear_interpolation_impute(x0, cond_mask):
    """Imputation par interpolation linéaire des points masqués.

    x0, cond_mask : (B, L, D) ; cond_mask == 1 pour les points observés.
    Renvoie la série complétée (déterministe, sans mesure d'incertitude)."""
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