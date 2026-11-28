import torch

from data import make_dataset, make_loaders
from model import MLP
from train import evaluate, train
from utils import set_seed


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = make_dataset(n_samples=2000, n_features=10)
    train_loader, val_loader = make_loaders(dataset)

    model = MLP(in_features=10)
    train(model, train_loader, val_loader, epochs=30, device=device)

    print(f"\nfinal train accuracy: {evaluate(model, train_loader, device):.4f}")
    print(f"final val accuracy:   {evaluate(model, val_loader, device):.4f}")

    model.eval()
    sample = torch.randn(5, 10, device=device)
    with torch.no_grad():
        probs = torch.sigmoid(model(sample)).squeeze(1)
    print("\ninference on 5 random samples:")
    for i, p in enumerate(probs.tolist()):
        print(f"  sample {i}: p(class=1) = {p:.3f} -> class {int(p > 0.5)}")


if __name__ == "__main__":
    main()
