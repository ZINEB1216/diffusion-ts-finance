"""Service d'inférence : charge le modèle de diffusion entraîné et expose
l'imputation, la prévision probabiliste et les métriques de risque (VaR).

Réutilise le code de `src/` — aucune duplication.
"""
import numpy as np
import torch

from src.models.denoisers import DenoiseNet
from src.models.diffusion import make_schedule, sample


class DiffusionService:
    def __init__(self, artifact_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(artifact_path, map_location=self.device, weights_only=False)
        self.D = ck["n_features"]
        self.window = ck["window"]
        self.horizon = ck["horizon"]
        self.mean = np.asarray(ck["scaler_mean"]).reshape(1, -1)   # (1, D)
        self.std = np.asarray(ck["scaler_std"]).reshape(1, -1)
        self.calib = float(ck.get("calib", 1.0))
        self.model = DenoiseNet(n_features=self.D).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.sched = make_schedule(T=100, device=self.device)

    # --- normalisation (mêmes stats que l'entraînement) ---
    def _norm(self, x):   return (x - self.mean) / self.std
    def _denorm(self, x): return x * self.std + self.mean

    @torch.no_grad()
    def _run(self, x0_norm, mask, n_samples):
        x0 = torch.tensor(x0_norm[None], dtype=torch.float32, device=self.device)
        m = torch.tensor(mask[None], dtype=torch.float32, device=self.device)
        s = sample(self.model, x0, m, self.sched, n_samples=n_samples)[:, 0]  # (n, L, D)
        return s.cpu().numpy()

    def _summary(self, samples_norm, calibrate=True):
        """Dé-normalise et résume une distribution d'échantillons (n, L, D)."""
        med = np.median(samples_norm, axis=0)
        if calibrate:
            samples_norm = med[None] + self.calib * (samples_norm - med[None])
        den = self._denorm(samples_norm.reshape(-1, self.D)).reshape(samples_norm.shape)
        return {
            "median": self._denorm(med),
            "q10": np.quantile(den, 0.1, axis=0),
            "q90": np.quantile(den, 0.9, axis=0),
            "samples": den,
        }

    # ---------------------------------------------------------------
    # Imputation : returns (L, D), observed_mask (L, D) 1=observé 0=manquant
    # ---------------------------------------------------------------
    def impute(self, returns, observed_mask, n_samples=100):
        s = self._run(self._norm(returns.astype(np.float32)), observed_mask.astype(np.float32), n_samples)
        return self._summary(s)

    # ---------------------------------------------------------------
    # Prévision : à partir d'un contexte de (window - horizon) rendements,
    # renvoie la distribution des `horizon` rendements futurs + la VaR.
    # ---------------------------------------------------------------
    def forecast(self, context_returns, n_samples=200):
        L, D, h = self.window, self.D, self.horizon
        ctx = np.asarray(context_returns, dtype=np.float32)[-(L - h):]
        x0 = np.zeros((L, D), dtype=np.float32)
        x0[:L - h] = ctx
        mask = np.ones((L, D), dtype=np.float32)
        mask[L - h:] = 0.0

        s = self._run(self._norm(x0), mask, n_samples)       # (n, L, D) normalisé
        out = self._summary(s)
        fut = out["samples"][:, L - h:, :]                   # (n, h, D) rendements futurs
        cum = fut.sum(axis=1)                                # (n, D) rendement cumulé sur l'horizon

        out["forecast_from"] = L - h
        out["cum_return_samples"] = cum
        out["VaR_95"] = -np.quantile(cum, 0.05, axis=0)      # perte au seuil 95 %
        out["VaR_99"] = -np.quantile(cum, 0.01, axis=0)
        return out
