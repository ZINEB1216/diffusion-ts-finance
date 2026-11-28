"""Cœur du modèle de diffusion (DDPM) avec normalisation par fenêtre."""
import torch


def make_schedule(T=100, beta_start=1e-4, beta_end=0.02, device="cpu"):
    betas = torch.linspace(beta_start, beta_end, T, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {"betas": betas, "alphas": alphas, "alpha_bars": alpha_bars, "T": T}


def q_sample(x0, t, sched, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    ab = sched["alpha_bars"][t].view(-1, *([1] * (x0.dim() - 1)))
    return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise, noise


def instance_normalize(x, cond_mask, eps=1e-5):
    obs = cond_mask
    count = obs.sum(dim=1, keepdim=True).clamp(min=1)
    mean = (x * obs).sum(dim=1, keepdim=True) / count
    var = (((x - mean) * obs) ** 2).sum(dim=1, keepdim=True) / count
    std = (var + eps).sqrt()
    return (x - mean) / std, mean, std


def diffusion_loss(model, x0, cond_mask, sched):
    x0n, _, _ = instance_normalize(x0, cond_mask)
    B = x0n.size(0)
    t = torch.randint(0, sched["T"], (B,), device=x0n.device)
    x_t, noise = q_sample(x0n, t, sched)
    pred_noise = model(x_t, cond_mask, x_cond=x0n, t=t)
    target_mask = 1.0 - cond_mask
    return ((pred_noise - noise) ** 2 * target_mask).sum() / target_mask.sum().clamp(min=1)


def p_sample_step(model, x, x_cond, cond_mask, ti, sched):
    t = torch.full((x.size(0),), ti, device=x.device, dtype=torch.long)
    eps = model(x, cond_mask, x_cond, t)
    beta, alpha = sched["betas"][ti], sched["alphas"][ti]
    ab = sched["alpha_bars"][ti]
    z = torch.randn_like(x) if ti > 0 else torch.zeros_like(x)
    mean = (1 / torch.sqrt(alpha)) * (x - beta / torch.sqrt(1 - ab) * eps)
    x = mean + torch.sqrt(beta) * z
    return cond_mask * x_cond + (1.0 - cond_mask) * x


@torch.no_grad()
def sample(model, x_cond, cond_mask, sched, n_samples=1):
    model.eval()
    x_cond_n, mean, std = instance_normalize(x_cond, cond_mask)
    B, L, D = x_cond_n.shape
    outs = []
    for _ in range(n_samples):
        x = torch.randn(B, L, D, device=x_cond_n.device)
        for ti in reversed(range(sched["T"])):
            x = p_sample_step(model, x, x_cond_n, cond_mask, ti, sched)
        outs.append(x * std + mean)
    return torch.stack(outs, dim=0)
