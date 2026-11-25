"""Stratégies de masquage : définissent ce que le modèle doit prédire.
cond_mask : 1 = point OBSERVÉ (contexte), 0 = point À PRÉDIRE.
Owner : membre B.
"""
import torch


def random_mask(shape, mask_ratio=0.3, device="cpu"):
    """Masquage aléatoire -> tâche d'IMPUTATION.
    mask_ratio = proportion de points à prédire (donc mis à 0)."""
    return (torch.rand(shape, device=device) > mask_ratio).float()


def forecast_mask(shape, horizon, device="cpu"):
    """Masque les `horizon` derniers pas -> tâche de PRÉVISION.
    shape = (B, L, D)."""
    B, L, D = shape
    mask = torch.ones(shape, device=device)
    mask[:, L - horizon:, :] = 0.0
    return mask


def block_mask(shape, block_len, n_blocks=1, device="cpu"):
    """Masque des blocs contigus -> imputation de trous réalistes
    (capteur en panne, marché fermé...). À utiliser en phase 3."""
    B, L, D = shape
    mask = torch.ones(shape, device=device)
    for b in range(B):
        for _ in range(n_blocks):
            start = torch.randint(0, max(1, L - block_len), (1,)).item()
            mask[b, start:start + block_len, :] = 0.0
    return mask
