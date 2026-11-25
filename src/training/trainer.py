"""Boucle d'entraînement, checkpoints et reprise automatique.
Owner : membre D.

Pensé pour Colab/Kaggle : sauvegarde régulière sur un chemin (idéalement Drive)
et reprise exacte (modèle + optimiseur + step) après une déconnexion.
"""
import os
import torch

from ..models.diffusion import diffusion_loss


def save_checkpoint(model, optimizer, step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict()}, path)


def load_checkpoint(model, optimizer, path):
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        print(f"Reprise au pas {ck['step']}")
        return ck["step"]
    print("Pas de checkpoint — démarrage à zéro")
    return 0


def train(model, get_batch, sched, cfg):
    """get_batch() -> (x0, cond_mask), tous deux (B, L, D) sur le bon device.
    cfg : dict avec lr, n_steps, save_every, ckpt_path, log_every, device.
    """
    device = cfg["device"]
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    start = load_checkpoint(model, optimizer, cfg["ckpt_path"])

    model.train()
    for step in range(start, cfg["n_steps"]):
        x0, cond_mask = get_batch()
        loss = diffusion_loss(model, x0, cond_mask, sched)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        if step % cfg["log_every"] == 0:
            print(f"step {step}  loss {loss.item():.4f}")
        if step % cfg["save_every"] == 0 and step > start:
            save_checkpoint(model, optimizer, step, cfg["ckpt_path"])

    save_checkpoint(model, optimizer, cfg["n_steps"], cfg["ckpt_path"])
    return model
