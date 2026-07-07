import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

DATA_ROOT = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


class TransformSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, target = self.subset[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class CIFAR10CNN(nn.Module):
    def __init__(self, use_bn=False, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32) if use_bn else nn.Identity(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64) if use_bn else nn.Identity(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128) if use_bn else nn.Identity(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_dataloaders(batch_size=128, val_fraction=0.1):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    base_train = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True, transform=train_transform)
    base_val = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True, transform=eval_transform)

    val_size = int(len(base_train) * val_fraction)
    train_size = len(base_train) - val_size
    indices = list(range(len(base_train)))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(base_train, train_indices)
    val_subset = Subset(base_val, val_indices)

    train_loader = DataLoader(TransformSubset(train_subset, train_transform), batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(TransformSubset(val_subset, eval_transform), batch_size=batch_size, shuffle=False, num_workers=2)

    test_dataset = datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True, transform=eval_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader


def train_model(config, train_loader, val_loader, test_loader):
    torch.manual_seed(42)
    model = CIFAR10CNN(use_bn=config["use_bn"], dropout=config["dropout"]).to(DEVICE)

    if config["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"])
    elif config["optimizer"] == "sgd_momentum":
        optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
    elif config["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    else:
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")

    criterion = nn.CrossEntropyLoss()

    histories = {"train_loss": [], "val_acc": []}
    start_time = time.time()
    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        histories["train_loss"].append(train_loss)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)
        val_acc = correct / total
        histories["val_acc"].append(val_acc)

        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            best_epoch = epoch

        print(
            f"[{config['name']}] Epoch {epoch}/{config['epochs']} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f}"
        )

    elapsed = time.time() - start_time
    convergence_epoch = None
    for idx, acc in enumerate(histories["val_acc"]):
        if acc >= best_val_acc * 0.995:
            convergence_epoch = idx + 1
            break

    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            test_correct += (preds == targets).sum().item()
            test_total += targets.size(0)
    test_acc = test_correct / test_total

    return {
        "name": config["name"],
        "train_loss": float(histories["train_loss"][-1]),
        "val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc),
        "train_time_seconds": float(elapsed),
        "convergence_epoch": int(convergence_epoch or best_epoch),
        "history": histories,
    }


def plot_results(results):
    plt.figure(figsize=(12, 4))
    ax1 = plt.subplot(1, 2, 1)
    for result in results:
        ax1.plot(result["history"]["train_loss"], label=result["name"])
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2 = plt.subplot(1, 2, 2)
    for result in results:
        ax2.plot(result["history"]["val_acc"], label=result["name"])
    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curves.png")
    plt.close()


def main():
    train_loader, val_loader, test_loader = build_dataloaders(batch_size=128)

    configs = [
        {"name": "Baseline_SGD", "optimizer": "sgd", "lr": 0.01, "use_bn": False, "dropout": 0.0, "epochs": 8},
        {"name": "BN_Dropout_0.2_SGD_Mom", "optimizer": "sgd_momentum", "lr": 0.01, "use_bn": True, "dropout": 0.2, "epochs": 8},
        {"name": "BN_Dropout_0.4_SGD_Mom", "optimizer": "sgd_momentum", "lr": 0.01, "use_bn": True, "dropout": 0.4, "epochs": 8},
        {"name": "BN_Dropout_0.3_Adam", "optimizer": "adam", "lr": 0.001, "use_bn": True, "dropout": 0.3, "epochs": 8},
    ]

    results = []
    for config in configs:
        print(f"\n=== Training {config['name']} ===")
        results.append(train_model(config, train_loader, val_loader, test_loader))

    plot_results(results)

    summary = []
    for item in results:
        summary.append(
            {
                "model": item["name"],
                "training_loss": item["train_loss"],
                "validation_accuracy": item["val_accuracy"],
                "test_accuracy": item["test_accuracy"],
                "train_time_seconds": item["train_time_seconds"],
                "convergence_epoch": item["convergence_epoch"],
            }
        )

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Summary ===")
    for row in summary:
        print(
            f"{row['model']}: train_loss={row['training_loss']:.4f}, "
            f"val_acc={row['validation_accuracy']:.4f}, test_acc={row['test_accuracy']:.4f}, "
            f"time={row['train_time_seconds']:.1f}s, convergence_epoch={row['convergence_epoch']}"
        )


if __name__ == "__main__":
    main()
