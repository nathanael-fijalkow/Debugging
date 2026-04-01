import torch

def get_data(seed=0):
    torch.manual_seed(seed)
    n_samples = 400
    X = torch.randn(n_samples, 2)
    y = torch.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.1 * torch.randn(n_samples)
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    mean, std = X_train.mean(0), X_train.std(0)
    return (X_train - mean) / std, (X_test - mean) / std, y_train, y_test
