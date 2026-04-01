import torch

def get_data(seed=7):
    gen = torch.Generator().manual_seed(seed)
    n_samples, seq_len, d_model = 800, 8, 16

    X = torch.randn(n_samples, seq_len, d_model, generator=gen)

    v = torch.randn(d_model, generator=gen)
    v = v / v.norm()
    weights = torch.exp(-torch.arange(seq_len, dtype=torch.float32))
    weights = weights / weights.sum()

    y = (X @ v * weights.unsqueeze(0)).sum(dim=1)

    split = int(0.8 * n_samples)
    return X[:split], X[split:], y[:split], y[split:]
