import torch
from torch import nn
from torch.utils.data import DataLoader

from utils import accuracy


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device)))
        targets.append(y.to(device))
    return accuracy(torch.cat(logits), torch.cat(targets))


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> nn.Module:
    device = device or torch.device("cpu")
    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:2d}/{epochs}  loss {loss:.4f}  val_acc {val_acc:.4f}")
    return model
