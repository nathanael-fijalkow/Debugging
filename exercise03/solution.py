# =============================================================================
# Exercise 03 - Self-Attention from Scratch
# =============================================================================
# The script below trains a single-head self-attention model on a synthetic
# sequence regression task.
#
# Fix this code by modifying AT MOST 3 lines.
#
# Success criterion: achieve a test MSE below the target in config.json.
#
# To grade your submission:
#   python grader.py submission.py
# =============================================================================

import math
import torch
import torch.nn as nn
from data import get_data

D_MODEL  = 16
D_K      = 16
N_EPOCHS = 2000
LR       = 3e-3


class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.d_k = d_k

    def forward(self, X):
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        attn   = torch.softmax(scores, dim=-1)
        out    = X + attn @ V
        return out


class AttentionRegressor(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.attn   = SelfAttention(d_model, d_k)
        self.linear = nn.Linear(d_model, 1)

    def forward(self, X):
        H     = self.attn(X)          # (batch, seq, d_model)
        h_avg = H.mean(dim=1)         # (batch, d_model)
        return self.linear(h_avg).squeeze(-1)


def train(X, y, d_model=D_MODEL, d_k=D_K, lr=LR, n_epochs=N_EPOCHS):
    torch.manual_seed(1)
    model     = AttentionRegressor(d_model, d_k)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(n_epochs):
        y_pred = model(X)
        loss   = criterion(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()
    model  = train(X_train, y_train)
    y_pred = model(X_test).detach()
    mse    = ((y_pred - y_test) ** 2).mean().item()
    print(f"Test MSE : {mse:.6f}")
    print(f"METRIC: {mse:.6f}")
