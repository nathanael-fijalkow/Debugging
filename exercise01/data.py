import torch

def get_data(seed=42):
    torch.manual_seed(seed)
    n_samples, n_features = 200, 2
    X = torch.randn(n_samples, n_features) * 10
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + torch.randn(n_samples) * 0.5
    split = int(0.8 * n_samples)
    return X[:split], X[split:], y[:split], y[split:]
