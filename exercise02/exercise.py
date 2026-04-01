# =============================================================================
# Exercise 02 - Feed-Forward Network
# =============================================================================
# The script below trains a two-layer neural network (one hidden layer) on a
# synthetic nonlinear regression task.
#
# Fix this code by modifying AT MOST 3 lines.
#
# Success criterion: achieve a test MSE below the target in config.json.
#
# To grade your submission:
#   python grader.py submission.py
# =============================================================================

import torch
import torch.nn as nn
from data import get_data

HIDDEN = 32
LR     = 0.01
EPOCHS = 2000


class Net(nn.Module):
    def __init__(self, n_features, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.fc1.weight)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x.squeeze(-1)


def train(X, y, hidden_size=HIDDEN, lr=LR, n_epochs=EPOCHS):
    torch.manual_seed(1)
    model     = Net(X.shape[1], hidden_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(n_epochs):
        y_pred = model(X)
        loss   = -criterion(y_pred, y)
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
