"""Cœur du modèle de diffusion (DDPM) pour séries temporelles.

Contient : le noise schedule, le forward process q(x_t|x_0),
une étape d'entraînement, un pas de débruitage et l'échantillonnage complet.

Ce code est la version VALIDÉE sur la tâche jouet (sinusoïdes, J1).
Owner : membre A.
"""
import torch


# ----------------------------------------------------------------------
# 0. Noise schedule
# ----------------------------------------------------------------------
def make_schedule(T=100, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars, "T": T}


# ----------------------------------------------------------------------
# 1. Forward process : q(x_t | x_0) = sqrt(ab) x0 + sqrt(1-ab) eps
# ----------------------------------------------------------------------
def q_sample(x0, t, sched, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    ab = sched["alpha_bars"][t].view(-1, *([1] * (x0.dim() - 1)))
    x_t = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise
    return x_t, noise


# ----------------------------------------------------------------------
# 2. Une étape d'entraînement (perte masquée sur les points à prédire)
# ----------------------------------------------------------------------
def diffusion_loss(model, x0, cond_mask, sched):
    """Renvoie la perte (tenseur) pour un batch. cond_mask : 1=observé, 0=à prédire."""
    B = x0.size(0)
    t = torch.randint(0, sched["T"], (B,), device=x0.device)
    x_t, noise = q_sample(x0, t, sched)
    pred_noise = model(x_t, cond_mask, x_cond=x0, t=t)
    target_mask = 1.0 - cond_mask
    return ((pred_noise - noise) ** 2 * target_mask).sum() / target_mask.sum().clamp(min=1)


# ----------------------------------------------------------------------
# 3. Un pas de débruitage DDPM (reverse)
# ----------------------------------------------------------------------
def p_sample_step(model, x, x_cond, cond_mask, ti, sched):
    t = torch.full((x.size(0),), ti, device=x.device, dtype=torch.long)
    eps = model(x, cond_mask, x_cond, t)
    beta, alpha = sched["betas"][ti], sched["alphas"][ti]
    ab = sched["alpha_bars"][ti]
    z = torch.randn_like(x) if ti > 0 else torch.zeros_like(x)
    mean = (1 / torch.sqrt(alpha)) * (x - beta / torch.sqrt(1 - ab) * eps)
    x = mean + torch.sqrt(beta) * z
    # on force les points observés à garder leur vraie valeur
    return cond_mask * x_cond + (1.0 - cond_mask) * x


# ----------------------------------------------------------------------
# 4. Échantillonnage complet -> plusieurs complétions (côté probabiliste)
# ----------------------------------------------------------------------
@torch.no_grad()
def sample(model, x_cond, cond_mask, sched, n_samples=1):
    """Renvoie (n_samples, B, L, D) : n_samples complétions de la série."""
    model.eval()
    B, L, D = x_cond.shape
    outs = []
    for _ in range(n_samples):
        x = torch.randn(B, L, D, device=x_cond.device)
        for ti in reversed(range(sched["T"])):
            x = p_sample_step(model, x, x_cond, cond_mask, ti, sched)
        outs.append(x)
    return torch.stack(outs, dim=0)
