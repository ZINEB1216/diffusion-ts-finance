"""Débruiteur dilaté résiduel (style WaveNet/CSDI)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, hidden, dilation, t_dim):
        super().__init__()
        self.conv = nn.Conv1d(hidden, 2 * hidden, 3, padding=dilation, dilation=dilation)
        self.t_proj = nn.Linear(t_dim, 2 * hidden)
        self.out = nn.Conv1d(hidden, 2 * hidden, 1)

    def forward(self, x, temb):
        h = self.conv(x) + self.t_proj(temb).unsqueeze(-1)
        a, b = h.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.out(h)
        res, skip = h.chunk(2, dim=1)
        return (x + res) / math.sqrt(2.0), skip


class DenoiseNet(nn.Module):
    def __init__(self, n_features, hidden=64, t_dim=128, n_layers=8):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.in_proj = nn.Conv1d(n_features * 3, hidden, 1)
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden, dilation=2 ** (i % 6), t_dim=t_dim) for i in range(n_layers)
        ])
        self.out1 = nn.Conv1d(hidden, hidden, 1)
        self.out2 = nn.Conv1d(hidden, n_features, 1)

    def forward(self, x_t, cond_mask, x_cond, t):
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))
        inp = torch.cat([x_t, x_cond * cond_mask, cond_mask], dim=-1)
        h = F.silu(self.in_proj(inp.transpose(1, 2)))
        skips = 0
        for blk in self.blocks:
            h, skip = blk(h, temb)
            skips = skips + skip
        h = F.silu(self.out1(skips))
        return self.out2(h).transpose(1, 2)

class TransformerDenoiser(nn.Module):
    """Débruiteur à backbone Transformer (attention sur l'axe temporel), inspiré de CSDI.
    Strictement interchangeable avec DenoiseNet : même signature forward(x_t, cond_mask, x_cond, t),
    mêmes formes (B, L, D). Le pas de diffusion t et la position sont injectés dans les tokens."""

    def __init__(self, n_features, d_model=64, t_dim=128, n_layers=4,
                 n_heads=4, ff=128, dropout=0.0, max_len=512):
        super().__init__()
        self.t_dim = t_dim
        self.in_proj = nn.Linear(n_features * 3, d_model)          # [x_t, x_cond*mask, mask]
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, d_model), nn.SiLU(),
                                   nn.Linear(d_model, d_model))
        self.register_buffer("pe", self._pos_enc(max_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.out_proj = nn.Linear(d_model, n_features)

    @staticmethod
    def _pos_enc(L, d):
        pos = torch.arange(L).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(L, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x_t, cond_mask, x_cond, t):
        B, L, D = x_t.shape
        h = torch.cat([x_t, x_cond * cond_mask, cond_mask], dim=-1)   # (B, L, 3D)
        h = self.in_proj(h)                                           # (B, L, d_model)
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))          # (B, d_model)
        h = h + temb.unsqueeze(1) + self.pe[:L].unsqueeze(0)          # injecte t + position
        h = self.encoder(h)
        return self.out_proj(h)                                       # (B, L, D)
