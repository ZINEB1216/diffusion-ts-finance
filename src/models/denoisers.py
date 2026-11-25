"""Réseaux de débruitage : prédisent le bruit epsilon à partir de la série
bruitée, du contexte observé et du pas de temps t.

DenoiseNet = U-Net 1D léger (validé sur la tâche jouet).
Owner : membre A.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Embedding sinusoïdal du pas de diffusion t (comme dans les Transformers)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)   # (B, dim)


class DenoiseNet(nn.Module):
    """U-Net 1D léger.

    Entrée : série bruitée x_t + contexte observé (x_cond * cond_mask) + t.
    Sortie : bruit prédit, même forme que x_t.  (B, L, D)
    """

    def __init__(self, n_features, hidden=128, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.in_proj = nn.Conv1d(n_features * 2, hidden, 3, padding=1)
        self.block1 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.block2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.out_proj = nn.Conv1d(hidden, n_features, 3, padding=1)

    def forward(self, x_t, cond_mask, x_cond, t):
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))     # (B, hidden)
        inp = torch.cat([x_t, x_cond * cond_mask], dim=-1)       # (B, L, 2D)
        h = inp.transpose(1, 2)                                  # (B, 2D, L)
        h = F.silu(self.in_proj(h))
        h = h + temb.unsqueeze(-1)                               # injection de t
        h = F.silu(self.block1(h))
        h = F.silu(self.block2(h))
        return self.out_proj(h).transpose(1, 2)                 # (B, L, D)


# ----------------------------------------------------------------------
# Variantes d'architecture pour l'étude comparative (phase 2).
# À implémenter par le membre A.
# ----------------------------------------------------------------------
class ResidualDenoiseNet(nn.Module):
    """TODO (phase 2) : version plus profonde avec blocs résiduels dilatés,
    style WaveNet/CSDI, pour comparer la capacité du débruiteur."""
    pass
