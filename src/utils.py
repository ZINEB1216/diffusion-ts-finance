"""Utilitaires transverses : seed, device, logging."""
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Fixe toutes les sources d'aléa pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
