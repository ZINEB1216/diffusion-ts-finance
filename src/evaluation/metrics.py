"""Métriques d'évaluation.
Owner : membre C.

Toutes les métriques se calculent UNIQUEMENT sur les points à prédire
(target_mask = 1 - cond_mask), jamais sur le contexte observé.

Formes attendues :
  samples   : (n_samples, B, L, D)  -> sorties du modèle de diffusion
  truth     : (B, L, D)
  cond_mask : (B, L, D)  (1 = observé, 0 = à prédire)
"""
import torch


def _target_mask(cond_mask):
    return 1.0 - cond_mask


def masked_rmse(pred_point, truth, cond_mask):
    """pred_point : (B, L, D) estimation ponctuelle (ex. médiane des échantillons)."""
    tm = _target_mask(cond_mask)
    se = ((pred_point - truth) ** 2 * tm).sum()
    return torch.sqrt(se / tm.sum().clamp(min=1))


def masked_mae(pred_point, truth, cond_mask):
    tm = _target_mask(cond_mask)
    ae = ((pred_point - truth).abs() * tm).sum()
    return ae / tm.sum().clamp(min=1)


def crps_ensemble(samples, truth, cond_mask):
    """CRPS estimé par ensemble (forme énergie), moyenné sur les points masqués.

    CRPS(F, y) ≈ mean_i |x_i - y| - 0.5 * mean_{i,j} |x_i - x_j|
    où x_i sont les n_samples échantillons. Plus bas = mieux.
    """
    n = samples.size(0)
    tm = _target_mask(cond_mask).bool()                      # (B, L, D)
    y = truth.unsqueeze(0)                                   # (1, B, L, D)

    term1 = (samples - y).abs().mean(dim=0)                  # (B, L, D)
    # différences deux à deux entre échantillons
    diff = (samples.unsqueeze(0) - samples.unsqueeze(1)).abs()   # (n, n, B, L, D)
    term2 = 0.5 * diff.mean(dim=(0, 1))                      # (B, L, D)
    crps = term1 - term2                                     # (B, L, D)
    return crps[tm].mean()


def coverage(samples, truth, cond_mask, lower=0.1, upper=0.9):
    """Taux de couverture de l'intervalle [lower, upper].
    Idéalement proche de (upper - lower), ici 0.8."""
    tm = _target_mask(cond_mask).bool()
    q_lo = samples.quantile(lower, dim=0)
    q_hi = samples.quantile(upper, dim=0)
    inside = ((truth >= q_lo) & (truth <= q_hi)).float()
    return inside[tm].mean()


def evaluate_all(samples, truth, cond_mask):
    """Renvoie un dict de toutes les métriques — à logguer dans results/."""
    median = samples.median(dim=0).values
    return {
        "CRPS": crps_ensemble(samples, truth, cond_mask).item(),
        "RMSE": masked_rmse(median, truth, cond_mask).item(),
        "MAE": masked_mae(median, truth, cond_mask).item(),
        "coverage_80": coverage(samples, truth, cond_mask).item(),
    }
