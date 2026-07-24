"""Evaluates the trained checkpoint on the held-out test split and writes:
  - outputs/metrics.json          (accuracy + per-class precision/recall/f1)
  - outputs/confusion_matrix.png
  - outputs/training_curves.png   (from history.json, if present)

Usage:
    python -m src.evaluate
"""

import argparse
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from src.config import NUM_CLASSES
from src.data import get_dataloaders
from src.model import build_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Test Set)")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=8,
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history, out_path):
    epochs = list(range(1, len(history) + 1))
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    phase_boundary = next((i for i, h in enumerate(history) if h["phase"] == "finetune"), None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, train_acc, label="train")
    ax1.plot(epochs, val_acc, label="val")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("epoch")
    ax1.legend()

    ax2.plot(epochs, train_loss, label="train")
    ax2.plot(epochs, val_loss, label="val")
    ax2.set_title("Loss")
    ax2.set_xlabel("epoch")
    ax2.legend()

    if phase_boundary is not None:
        for ax in (ax1, ax2):
            ax.axvline(phase_boundary + 0.5, color="gray", linestyle="--", linewidth=1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    device = torch.device("cpu")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    class_names = checkpoint["class_names"]

    model = build_model(NUM_CLASSES, freeze_backbone=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    print("Loading test data...")
    _train_loader, _val_loader, test_loader, _ = get_dataloaders(
        root=args.data_root, batch_size=args.batch_size,
    )

    print("Running inference on test set...")
    preds, labels = collect_predictions(model, test_loader, device)

    accuracy = float((preds == labels).mean())
    report = classification_report(labels, preds, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds)

    print(f"\nTest accuracy: {accuracy:.4f}")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))

    metrics = {
        "test_accuracy": accuracy,
        "num_test_images": int(len(labels)),
        "classification_report": report,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")
    print(f"Saved confusion matrix to {output_dir / 'confusion_matrix.png'}")

    history_path = output_dir / "history.json"
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)["history"]
        plot_training_curves(history, output_dir / "training_curves.png")
        print(f"Saved training curves to {output_dir / 'training_curves.png'}")

    print(f"Saved metrics to {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
