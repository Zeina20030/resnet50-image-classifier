"""Two-phase transfer learning on CPU:

Phase 1 (feature extraction): the ResNet-50 backbone is frozen, only the new
classification head is trained. Backprop never touches the ~23M backbone
parameters, which is what keeps this practical on a CPU.

Phase 2 (fine-tuning): layer4 (the last residual block, ~15M params) is
unfrozen and trained at a low learning rate to squeeze out extra accuracy,
while layers 1-3 stay frozen to keep the extra cost small.

Usage:
    python -m src.train
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.config import NUM_CLASSES, SEED
from src.data import get_dataloaders
from src.model import build_model, trainable_parameters, unfreeze_layer4


def run_epoch(model, loader, criterion, optimizer, device):
    train_mode = optimizer is not None
    model.train(train_mode)

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train_mode):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if train_mode:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train_mode:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, phase_name, history, best_state):
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device)
        elapsed = time.time() - start

        history.append(
            {
                "phase": phase_name,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "seconds": elapsed,
            }
        )
        print(
            f"[{phase_name}] epoch {epoch}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({elapsed:.1f}s)"
        )

        if val_acc > best_state["val_acc"]:
            best_state["val_acc"] = val_acc
            best_state["state_dict"] = {k: v.clone() for k, v in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=8)
    parser.add_argument("--epochs-finetune", type=int, default=5)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="0 = use all available CPU cores")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    torch.manual_seed(SEED)
    device = torch.device("cpu")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train_loader, val_loader, _test_loader, class_names = get_dataloaders(
        root=args.data_root, batch_size=args.batch_size, num_workers=args.num_workers,
    )
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = build_model(NUM_CLASSES, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_state = {"val_acc": -1.0, "state_dict": None}

    print("\n=== Phase 1: training classification head (backbone frozen) ===")
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=args.lr_head, weight_decay=args.weight_decay)
    fit(model, train_loader, val_loader, criterion, optimizer, device, args.epochs_head, "head", history, best_state)

    print("\n=== Phase 2: fine-tuning layer4 (low learning rate) ===")
    unfreeze_layer4(model)
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=args.lr_finetune, weight_decay=args.weight_decay)
    fit(model, train_loader, val_loader, criterion, optimizer, device, args.epochs_finetune, "finetune", history, best_state)

    # Restore the best checkpoint seen across both phases.
    model.load_state_dict(best_state["state_dict"])
    torch.save({"state_dict": model.state_dict(), "class_names": class_names}, output_dir / "best_model.pt")

    with open(output_dir / "history.json", "w") as f:
        json.dump({"history": history, "best_val_acc": best_state["val_acc"], "class_names": class_names}, f, indent=2)

    print(f"\nBest val accuracy: {best_state['val_acc']:.4f}")
    print(f"Saved checkpoint to {output_dir / 'best_model.pt'}")
    print(f"Saved training history to {output_dir / 'history.json'}")


if __name__ == "__main__":
    main()
