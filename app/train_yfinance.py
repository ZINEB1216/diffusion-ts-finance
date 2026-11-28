"""Prépare le modèle pour l'application : entraîne la diffusion sur des données
yfinance réelles (log-rendements), estime le facteur de calibration, et
sauvegarde tous les artefacts nécessaires au service d'inférence.

Usage :
    python -m app.train_yfinance --tickers AAPL --start 2015-01-01 --end 2024-01-01
"""
import argparse
import os
import numpy as np
import torch

from src.utils import set_seed
from src.data.datasets import load_yfinance
from src.data.masking import random_mask, block_mask, forecast_mask
from src.models.denoisers import DenoiseNet
from src.models.diffusion import make_schedule, sample
from src.training.trainer import train


def find_scale(samples, truth, mask, target=0.8):
    """Facteur de calibration des intervalles, estimé sur la validation."""
    grid = np.linspace(1.0, 5.0, 41)
    med = samples.median(0).values
    tm = (1 - mask).bool()

    def cov(s):
        sc = med.unsqueeze(0) + s * (samples - med.unsqueeze(0))
        q10, q90 = sc.quantile(0.1, 0), sc.quantile(0.9, 0)
        return ((truth >= q10) & (truth <= q90)).float()[tm].mean().item()

    return float(min(grid, key=lambda s: abs(cov(s) - target)))


def main(args):
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    data = load_yfinance(args.tickers, args.start, args.end, window=args.window, device=device)
    train_set, D = data["train"], data["n_features"]
    print("train:", train_set.shape, "| D =", D)
    B = 64

    def get_batch():
        idx = torch.randint(0, train_set.size(0), (B,), device=device)
        x0 = train_set[idx]
        r = torch.rand(1).item()
        if r < 0.34:
            m = random_mask(x0.shape, 0.3, device=device)
        elif r < 0.67:
            m = block_mask(x0.shape, max(2, args.window // 6), 2, device=device)
        else:
            m = forecast_mask(x0.shape, args.horizon, device=device)
        return x0, m

    model = DenoiseNet(n_features=D)
    sched = make_schedule(T=100, device=device)
    cfg = dict(lr=1e-3, n_steps=args.steps, log_every=500, save_every=args.steps,
               device=device, ckpt_path=os.path.join(args.out, "_tmp.pt"))
    model = train(model, get_batch, sched, cfg)

    # Calibration sur la validation (scénario prévision)
    set_seed(42)
    n = min(100, data["val"].size(0))
    iv = torch.randint(0, data["val"].size(0), (n,), device=device)
    x0v = data["val"][iv]
    mv = forecast_mask(x0v.shape, args.horizon, device=device)
    sv = sample(model, x0v, mv, sched, n_samples=50)
    s_star = find_scale(sv, x0v, mv)

    os.makedirs(args.out, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "n_features": D,
        "window": args.window,
        "horizon": args.horizon,
        "scaler_mean": np.asarray(data["scaler"].mean).reshape(1, -1),
        "scaler_std": np.asarray(data["scaler"].std).reshape(1, -1),
        "calib": s_star,
        "tickers": args.tickers,
    }, os.path.join(args.out, "model.pt"))
    print(f"✓ Artefacts sauvegardés dans {args.out} | facteur de calibration = {s_star:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=["AAPL"])
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-01-01")
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--out", default="app/artifacts")
    main(p.parse_args())
