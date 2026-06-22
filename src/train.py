#!/usr/bin/env python3
import argparse
import csv
import json
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights
from torchvision.utils import make_grid


CLASS_NAMES = ["ants", "bees"]


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ResNet18 transfer-learning experiment")
    parser.add_argument("--experiment", choices=["transfer", "baseline"], required=True)
    parser.add_argument("--data-dir", type=str, default="data/hymenoptera_data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--save-errors", type=int, default=12, help="Max val error cases to save")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dataset_layout(data_dir: Path) -> None:
    required_dirs = [
        data_dir / "train" / "ants",
        data_dir / "train" / "bees",
        data_dir / "val" / "ants",
        data_dir / "val" / "bees",
    ]
    missing = [str(p) for p in required_dirs if not p.is_dir()]
    if missing:
        msg = (
            "Dataset layout check failed. Missing directories:\n"
            + "\n".join(f"- {x}" for x in missing)
            + "\n\nExpected layout:\n"
            "data/hymenoptera_data/train/ants\n"
            "data/hymenoptera_data/train/bees\n"
            "data/hymenoptera_data/val/ants\n"
            "data/hymenoptera_data/val/bees\n"
            "\nDownload reference: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html"
        )
        raise FileNotFoundError(msg)


def get_transforms() -> Dict[str, transforms.Compose]:
    return {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }


def create_dataloaders(
    data_dir: Path, batch_size: int, num_workers: int, device: torch.device
) -> Tuple[Dict[str, datasets.ImageFolder], Dict[str, DataLoader], Dict[str, int]]:
    tfms = get_transforms()
    datasets_map = {
        split: datasets.ImageFolder(data_dir / split, tfms[split]) for split in ["train", "val"]
    }

    train_classes = datasets_map["train"].classes
    val_classes = datasets_map["val"].classes
    if train_classes != CLASS_NAMES or val_classes != CLASS_NAMES:
        raise ValueError(
            f"Class names mismatch. Expected {CLASS_NAMES}, got train={train_classes}, val={val_classes}."
        )

    pin_memory = device.type == "cuda"
    dataloaders = {
        split: DataLoader(
            datasets_map[split],
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for split in ["train", "val"]
    }
    sizes = {split: len(datasets_map[split]) for split in ["train", "val"]}
    return datasets_map, dataloaders, sizes


def build_model(experiment: str, device: torch.device) -> nn.Module:
    if experiment == "transfer":
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
    else:
        model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)

    if experiment == "transfer":
        for param in model.fc.parameters():
            param.requires_grad = True

    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss, running_corrects, total = 0.0, 0, 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(dim=1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, running_corrects / total


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int], List[torch.Tensor], List[int]]:
    model.eval()
    running_loss, running_corrects, total = 0.0, 0, 0
    y_true, y_pred = [], []
    error_images, error_indices = [], []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += (preds == labels).sum().item()
            total += labels.size(0)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

            mismatches = preds != labels
            if mismatches.any():
                wrong_imgs = inputs[mismatches].cpu()
                wrong_labels = labels[mismatches].cpu().tolist()
                wrong_preds = preds[mismatches].cpu().tolist()
                for img, t, p in zip(wrong_imgs, wrong_labels, wrong_preds):
                    error_images.append((img, t, p))

    return (
        running_loss / total,
        running_corrects / total,
        y_true,
        y_pred,
        [x[0] for x in error_images],
        [(x[1], x[2]) for x in error_images],
    )


def denorm_image(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = tensor.numpy()
    arr = std * arr + mean
    arr = np.clip(arr, 0, 1)
    return np.transpose(arr, (1, 2, 0))


def save_dataset_preview(train_loader: DataLoader, fig_path: Path) -> None:
    inputs, labels = next(iter(train_loader))
    grid = make_grid(inputs[:8], nrow=4)
    grid_img = denorm_image(grid.cpu())
    label_names = [CLASS_NAMES[x] for x in labels[:8].tolist()]

    plt.figure(figsize=(10, 5))
    plt.imshow(grid_img)
    plt.title("Train Samples: " + ", ".join(label_names))
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()


def save_curves(history: List[EpochStats], fig_path: Path) -> None:
    epochs = [h.epoch for h in history]
    train_loss = [h.train_loss for h in history]
    val_loss = [h.val_loss for h in history]
    train_acc = [h.train_acc for h in history]
    val_acc = [h.val_acc for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="train")
    axes[0].plot(epochs, val_loss, marker="o", label="val")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="train")
    axes[1].plot(epochs, val_acc, marker="o", label="val")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    # With only 1 epoch, a line has no segment; markers + xlim avoid "empty" looking plots.
    if len(epochs) == 1:
        e = epochs[0]
        axes[0].set_xlim(e - 0.5, e + 0.5)
        axes[1].set_xlim(e - 0.5, e + 0.5)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()


def save_confusion_matrix(y_true: List[int], y_pred: List[int], fig_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()


def save_error_cases(
    error_images: List[torch.Tensor],
    error_label_pairs: List[Tuple[int, int]],
    fig_path: Path,
    max_items: int = 12,
) -> None:
    if not error_images:
        return

    n = min(len(error_images), max_items)
    cols = 4
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 3.5 * rows))

    for i in range(n):
        img = denorm_image(error_images[i])
        true_idx, pred_idx = error_label_pairs[i]
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.title(f"True:{CLASS_NAMES[true_idx]} / Pred:{CLASS_NAMES[pred_idx]}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(fig_path, dpi=180)
    plt.close()


def write_csv(history: List[EpochStats], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for h in history:
            writer.writerow([h.epoch, h.train_loss, h.train_acc, h.val_loss, h.val_acc])


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_root = Path(args.output_dir)
    fig_dir = out_root / "figures"
    log_dir = out_root / "logs"
    ckpt_dir = out_root / "checkpoints"
    report_dir = out_root / "reports"
    for p in [fig_dir, log_dir, ckpt_dir, report_dir]:
        p.mkdir(parents=True, exist_ok=True)

    ensure_dataset_layout(data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_map, loaders, sizes = create_dataloaders(data_dir, args.batch_size, args.num_workers, device)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.experiment}_{ts}"

    model = build_model(args.experiment, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(trainable_params, lr=args.lr)

    save_dataset_preview(loaders["train"], fig_dir / f"{run_name}_dataset_samples.png")

    history: List[EpochStats] = []
    best_val_acc = -1.0
    best_ckpt_path = ckpt_dir / f"{run_name}_best.pt"
    start_time = time.time()

    print(f"[INFO] run={run_name} device={device} train={sizes['train']} val={sizes['val']}")
    print(f"[INFO] experiment={args.experiment} epochs={args.epochs} batch_size={args.batch_size} lr={args.lr}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc, y_true, y_pred, error_imgs, error_label_pairs = evaluate(
            model, loaders["val"], criterion, device
        )

        history.append(EpochStats(epoch, train_loss, train_acc, val_loss, val_acc))
        print(
            f"[EPOCH {epoch:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "args": vars(args),
                },
                best_ckpt_path,
            )

    elapsed = time.time() - start_time

    csv_path = log_dir / f"{run_name}_metrics.csv"
    write_csv(history, csv_path)

    save_curves(history, fig_dir / f"{run_name}_curves.png")
    save_confusion_matrix(y_true, y_pred, fig_dir / f"{run_name}_confusion_matrix.png")
    save_error_cases(
        error_imgs,
        error_label_pairs,
        fig_dir / f"{run_name}_error_cases.png",
        max_items=args.save_errors,
    )

    report = {
        "run_name": run_name,
        "timestamp": ts,
        "experiment": args.experiment,
        "device": str(device),
        "data_dir": str(data_dir),
        "dataset_sizes": sizes,
        "class_names": datasets_map["train"].classes,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "best_val_acc": best_val_acc,
        "final_train_acc": history[-1].train_acc,
        "final_val_acc": history[-1].val_acc,
        "final_train_loss": history[-1].train_loss,
        "final_val_loss": history[-1].val_loss,
        "elapsed_seconds": elapsed,
        "checkpoint_best": str(best_ckpt_path),
        "metrics_csv": str(csv_path),
        "figures": {
            "dataset_samples": str(fig_dir / f"{run_name}_dataset_samples.png"),
            "curves": str(fig_dir / f"{run_name}_curves.png"),
            "confusion_matrix": str(fig_dir / f"{run_name}_confusion_matrix.png"),
            "error_cases": str(fig_dir / f"{run_name}_error_cases.png"),
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }

    report_path = report_dir / f"{run_name}_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": history[-1].val_acc,
            "args": vars(args),
        },
        ckpt_dir / f"{run_name}_last.pt",
    )

    print(f"[DONE] best_val_acc={best_val_acc:.4f}, elapsed={elapsed:.1f}s")
    print(f"[DONE] metrics={csv_path}")
    print(f"[DONE] report={report_path}")


if __name__ == "__main__":
    main()
