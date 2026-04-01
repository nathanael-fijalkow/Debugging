# =============================================================================
# Exercise 01 - Linear Regression: Gradient Descent
# =============================================================================
# The script below trains a linear regression model on a synthetic dataset.
#
# Fix this code by modifying AT MOST 3 lines.
#
# Success criterion: achieve a test MSE below the target in config.json.
#
# To grade your submission:
#   python grader.py submission.py
# =============================================================================

import torch
from data import get_data


def normalise(X_train, X_test):
    mean = X_train.mean(dim=0)
    std  = X_train.std(dim=0)
    return (X_train - mean) / std, (X_test - mean) / std


def train(X, y, lr=0.01, n_iter=500):
    theta = torch.zeros(X.shape[1], requires_grad=True)
    bias  = torch.zeros(1, requires_grad=True)

    for _ in range(n_iter):
        y_pred = X @ theta + bias
        loss   = ((y_pred - y) ** 2).mean()
        loss.backward()

        with torch.no_grad():
            theta -= lr * theta.grad
            bias  -= lr * bias.grad
            for p in [theta, bias]: p.grad.zero_()

    return theta.detach(), bias.detach()


def predict(X, theta, bias):
    return X @ theta + bias


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()
    X_train_n, X_test_n = normalise(X_train, X_test)
    theta, bias = train(X_train_n, y_train)
    y_pred = predict(X_test_n, theta, bias)
    mse = ((y_pred - y_test) ** 2).mean().item()
    print(f"Test MSE : {mse:.6f}")
    print(f"METRIC: {mse:.6f}")
