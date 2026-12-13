"""GRU over the last `lookback` trading days of price + tweet features for one stock."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


def make_sequences(df: pd.DataFrame, cols: list[str], lookback: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(n_rows, lookback, n_features): row i's window ends at row i (same ticker), zero-padded."""
    x = ((df[cols].to_numpy(dtype=np.float32) - mean) / std)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clip(-5, 5)
    out = np.zeros((len(df), lookback, len(cols)), dtype=np.float32)
    tick = df["ticker"].to_numpy()
    for k in range(lookback):
        shifted = np.roll(x, k, axis=0)
        same = np.roll(tick, k) == tick
        same[:k] = False
        out[:, lookback - 1 - k] = np.where(same[:, None], shifted, 0.0)
    return out


class GRUClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


def train_gru(xtr, ytr, xva, yva, epochs: int = 30, lr: float = 1e-3, seed: int = 42, patience: int = 5):
    torch.manual_seed(seed)
    model = GRUClassifier(xtr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.float32))
    xv = torch.from_numpy(xva)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt)).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, torch.sigmoid(model(xv)).numpy())
        if auc > best:
            best, bad, best_state = auc, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_gru(model, x) -> np.ndarray:
    return torch.sigmoid(model(torch.from_numpy(x))).numpy()
