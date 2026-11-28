import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


def make_dataset(n_samples: int = 2000, n_features: int = 10, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, n_features, generator=g)
    w = torch.randn(n_features, generator=g)
    score = x @ w + 0.5 * (x[:, 0] * x[:, 1]) - 0.3 * x[:, 2] ** 2
    noise = 0.3 * torch.randn(n_samples, generator=g)
    y = (score + noise > score.median()).float().unsqueeze(1)
    return TensorDataset(x, y)


def make_loaders(
    dataset: TensorDataset,
    val_fraction: float = 0.2,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    n_val = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    return train_loader, val_loader
