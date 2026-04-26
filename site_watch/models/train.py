"""Training script for FMoW-Sentinel scene classifier.

Usage:
    poetry run python -m site_watch.models.train \
        --data-root data/fmow-sentinel \
        --categories construction_site military_facility \
        --backbone resnet18 \
        --epochs 30 \
        --batch-size 64 \
        --lr 1e-3

Produces:
    - checkpoints/best_model.pt (best val accuracy)
    - checkpoints/training_log.csv (per-epoch metrics)
"""

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from site_watch.models.classifier import SentinelClassifier
from site_watch.models.dataset import FMoWSentinelDataset


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser(description="Train FMoW-Sentinel classifier")
    parser.add_argument("--data-root", type=str, required=True, help="Root dir with fmow-sentinel/")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["construction_site", "military_facility"],
        help="Categories to classify",
    )
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--no-pretrained", action="store_true", help="Don't use ImageNet pretrained backbone")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply random flips + 90° rotations to training images. Free 8× "
             "data diversity, directly fights overfitting on small classes.",
    )
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Paths
    data_root = Path(args.data_root)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = data_root / "train.csv"
    val_csv = data_root / "val.csv"

    # Datasets
    print(f"\nCategories: {args.categories}")
    print(f"Backbone: {args.backbone}")

    train_dataset = FMoWSentinelDataset(
        data_root=str(data_root),
        csv_path=str(train_csv),
        categories=args.categories,
        augment=args.augment,
    )
    val_dataset = FMoWSentinelDataset(
        data_root=str(data_root),
        csv_path=str(val_csv),
        categories=args.categories,
        augment=False,
    )

    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"  Class distribution: {train_dataset.class_counts()}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"  Class distribution: {val_dataset.class_counts()}")

    # Handle class imbalance with weighted loss
    train_counts = train_dataset.class_counts()
    total_train = sum(train_counts.values())
    class_weights = torch.tensor(
        [total_train / (len(train_counts) * train_counts[cat]) for cat in train_dataset.categories],
        dtype=torch.float32,
    ).to(device)
    print(f"  Class weights: {class_weights.tolist()}")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    # Model
    model = SentinelClassifier(
        num_classes=train_dataset.num_classes,
        backbone=args.backbone,
        pretrained_backbone=not args.no_pretrained,
    )
    model = model.to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {param_count / 1e6:.1f}M")

    # Training setup
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_acc = 0.0
    log_path = output_dir / "training_log.csv"

    with open(log_path, "w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "time_s"])

        print(f"\n{'='*70}")
        print(f"{'Epoch':>5} {'Train Loss':>10} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10} {'LR':>10} {'Time':>6}")
        print(f"{'='*70}")

        for epoch in range(1, args.epochs + 1):
            start = time.time()

            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            elapsed = time.time() - start
            lr = optimizer.param_groups[0]["lr"]

            # Log
            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}", f"{lr:.6f}", f"{elapsed:.1f}"])
            log_file.flush()

            # Print
            marker = " *" if val_acc > best_val_acc else ""
            print(f"{epoch:>5} {train_loss:>10.4f} {train_acc:>10.1%} {val_loss:>10.4f} {val_acc:>10.1%} {lr:>10.6f} {elapsed:>5.0f}s{marker}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_acc": val_acc,
                        "categories": train_dataset.categories,
                        "backbone": args.backbone,
                        "num_classes": train_dataset.num_classes,
                    },
                    output_dir / "best_model.pt",
                )

    # Save final model too
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "val_acc": val_acc,
            "categories": train_dataset.categories,
            "backbone": args.backbone,
            "num_classes": train_dataset.num_classes,
        },
        output_dir / "final_model.pt",
    )

    print(f"\n{'='*70}")
    print(f"Training complete.")
    print(f"Best val accuracy: {best_val_acc:.1%}")
    print(f"Model saved to: {output_dir / 'best_model.pt'}")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
