"""
CNN image classifier on CIFAR-10 (PyTorch).

- 3 conv blocks (conv -> batchnorm -> relu -> maxpool) + fully connected output
- data augmentation: random crop, horizontal flip, rotation, zoom (affine scale)
- early stopping on validation loss (min 10 epochs enforced)
- classification report (precision / recall / F1) + confusion matrix

Run:  python cnn_cifar10.py
Needs: torch, torchvision, scikit-learn, matplotlib, seaborn
"""

import copy
import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ----------------------------- config ---------------------------------------
SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 40
MIN_EPOCHS = 10          # assignment: train for at least 10 epochs
PATIENCE = 5             # early stopping patience (epochs without val-loss gain)
LEARNING_RATE = 1e-3
VAL_SIZE = 5000
DATA_DIR = "./data"
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- data -----------------------------------------
def get_dataloaders():
    """Returns train / val / test loaders. Augmentation is applied to train only."""
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=15, scale=(0.9, 1.1)),  # rotation + zoom
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # same underlying images, different transforms for train vs val
    train_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_tf)

    indices = np.random.permutation(len(train_full))
    val_idx, train_idx = indices[:VAL_SIZE], indices[VAL_SIZE:]

    train_loader = DataLoader(Subset(train_full, train_idx), BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(Subset(val_full, val_idx), BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader, test_set.classes


# ----------------------------- model ----------------------------------------
def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 32x32 -> 16x16
            conv_block(32, 64),    # 16x16 -> 8x8
            conv_block(64, 128),   # 8x8   -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),   # logits; softmax is inside the loss
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ----------------------------- training -------------------------------------
def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over loader. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss, best_state, wait = float("inf"), None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(va_loss)

        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

        # early stopping on validation loss
        if va_loss < best_val_loss:
            best_val_loss, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE and epoch >= MIN_EPOCHS:
                print(f"early stopping at epoch {epoch} (best val loss {best_val_loss:.4f})")
                break

    model.load_state_dict(best_state)   # restore best weights
    return history


# ----------------------------- evaluation -----------------------------------
@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, labels_all = [], []
    for images, labels in loader:
        preds.append(model(images.to(DEVICE)).argmax(1).cpu())
        labels_all.append(labels)
    return torch.cat(labels_all).numpy(), torch.cat(preds).numpy()


def plot_history(history, path="training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(history[f"train_{key}"], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set(title=title, xlabel="epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (test set)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------- main -----------------------------------------
def main():
    set_seed(SEED)
    print(f"using device: {DEVICE}")

    train_loader, val_loader, test_loader, class_names = get_dataloaders()
    model = CNN(num_classes=len(class_names)).to(DEVICE)
    print(model)

    history = train(model, train_loader, val_loader)
    plot_history(history)

    y_true, y_pred = predict(model, test_loader)
    print("\nclassification report (test set):\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    plot_confusion_matrix(y_true, y_pred, class_names)

    torch.save(model.state_dict(), "cnn_cifar10.pt")
    print("saved: cnn_cifar10.pt, training_curves.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
