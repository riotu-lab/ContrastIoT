"""Stage 1: self-supervised FlowEncoder trained with the NT-Xent contrastive loss.

Backbone h_theta: Linear(d, 256) -> BatchNorm -> ReLU -> Linear(256, 128), l2-normalised.
Projection head g_phi: used only during training, discarded at inference.
Augmentations: view 1 = x + sigma_n * eps, view 2 = m * x (feature masking).
No class label is used at any point of this stage.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class FlowEncoder(nn.Module):
    """MLP backbone (used for retrieval) + projection head (used only for training)."""

    def __init__(self, input_dim: int, hidden_dims=(256,), emb_dim: int = 128, proj_dim: int = 128):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, emb_dim))
        self.backbone = nn.Sequential(*layers)
        self.projector = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.ReLU(), nn.Linear(emb_dim, proj_dim))

    def encode(self, x):
        """Embedding e used for FAISS indexing and retrieval."""
        return nn.functional.normalize(self.backbone(x), dim=1)

    def forward(self, x):
        """Projection z used by the contrastive loss."""
        return nn.functional.normalize(self.projector(self.backbone(x)), dim=1)


def augment(x: torch.Tensor, noise_std: float, drop_prob: float):
    """Two asymmetric views of a batch: Gaussian noise and random feature masking."""
    noisy = x + noise_std * torch.randn_like(x)
    mask = torch.rand_like(x) < drop_prob
    return noisy, x.masked_fill(mask, 0.0)


class NTXentLoss(nn.Module):
    """NT-Xent loss over the 2N views of a batch."""

    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        z = torch.cat([z1, z2], dim=0)
        sim = z @ z.T / self.temperature
        sim.fill_diagonal_(-1e9)
        labels = (torch.arange(z.size(0), device=z.device) + z.size(0) // 2) % z.size(0)
        return nn.functional.cross_entropy(sim, labels)


def build_encoder(input_dim: int, ecfg: dict) -> FlowEncoder:
    return FlowEncoder(input_dim, ecfg["hidden_dims"], ecfg["emb_dim"], ecfg["proj_dim"])


def train_encoder(X_train: np.ndarray, ecfg: dict, device: str, log=print, epochs: int | None = None):
    """Train the encoder on unlabelled flows; returns (model, mean loss per epoch)."""
    model = build_encoder(X_train.shape[1], ecfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ecfg["lr"])
    criterion = NTXentLoss(ecfg["temperature"])
    loader = DataLoader(torch.from_numpy(X_train), batch_size=ecfg["batch_size"], shuffle=True, drop_last=True)
    history = []
    for epoch in range(epochs or ecfg["epochs"]):
        model.train()
        total = 0.0
        for x in loader:
            x1, x2 = augment(x.to(device), ecfg["noise_std"], ecfg["drop_prob"])
            loss = criterion(model(x1), model(x2))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total / max(len(loader), 1))
        log(f"Epoch {epoch + 1} | NT-Xent loss {history[-1]:.4f}")
    return model, history


@torch.no_grad()
def encode(model: FlowEncoder, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = [model.encode(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu()
           for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy().astype(np.float32)
