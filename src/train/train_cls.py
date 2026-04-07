"""
Phase 2: ViT分類学習スクリプト
CIFAR-10でViT-Tiny（FP32 / 1.58bit）を学習
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Literal

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.vit_tiny import vit_tiny_patch4_32
from src.models.vit_tiny_1bit import vit_tiny_1bit_patch4_32
from src.train.utils import (
    set_seed,
    get_device,
    save_checkpoint,
    save_results,
    setup_logging,
    count_parameters,
    get_memory_usage,
    AverageMeter,
    CosineWarmupScheduler,
)


def get_cifar10_loaders(
    batch_size: int = 64,
    num_workers: int = 2
) -> tuple[DataLoader, DataLoader]:
    """CIFAR-10データローダーを取得"""

    # 学習用transform（データ拡張あり）
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    # 検証用transform
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    val_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """1エポックの学習"""
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 精度計算
        _, predicted = outputs.max(1)
        acc = predicted.eq(labels).float().mean().item()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.4f}")

    # MPSメモリクリア
    if device.type == "mps":
        torch.mps.empty_cache()

    return {"train_loss": loss_meter.avg, "train_acc": acc_meter.avg}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """評価"""
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        _, predicted = outputs.max(1)
        acc = predicted.eq(labels).float().mean().item()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))

    return {"val_loss": loss_meter.avg, "val_acc": acc_meter.avg}


def train(
    model_type: Literal["fp32", "1bit_mean", "1bit_median"] = "fp32",
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    warmup_epochs: int = 5,
    seed: int = 42
) -> Dict[str, Any]:
    """メイン学習関数"""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    # モデル作成
    if model_type == "fp32":
        model = vit_tiny_patch4_32(num_classes=10)
        model_name = "vit_tiny_fp32"
    elif model_type == "1bit_mean":
        model = vit_tiny_1bit_patch4_32(num_classes=10, quant_method="mean")
        model_name = "vit_tiny_1bit_mean"
    else:  # 1bit_median
        model = vit_tiny_1bit_patch4_32(num_classes=10, quant_method="median")
        model_name = "vit_tiny_1bit_median"

    model = model.to(device)
    num_params = count_parameters(model)
    print(f"Model: {model_name}, Parameters: {num_params:,}")

    # データローダー
    train_loader, val_loader = get_cifar10_loaders(batch_size=batch_size)

    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_epochs=warmup_epochs, max_epochs=epochs
    )

    # 学習履歴
    history = {
        "model_type": model_type,
        "model_name": model_name,
        "num_params": num_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "seed": seed,
        "device": str(device),
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr_history": [],
    }

    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}/{epochs} (lr: {current_lr:.6f})")

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        val_metrics = evaluate(model, val_loader, criterion, device)

        scheduler.step()

        # 履歴更新
        history["train_loss"].append(train_metrics["train_loss"])
        history["train_acc"].append(train_metrics["train_acc"])
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_acc"].append(val_metrics["val_acc"])
        history["lr_history"].append(current_lr)

        print(f"Train Loss: {train_metrics['train_loss']:.4f}, Train Acc: {train_metrics['train_acc']:.4f}")
        print(f"Val Loss: {val_metrics['val_loss']:.4f}, Val Acc: {val_metrics['val_acc']:.4f}")

        # ベストモデル保存
        if val_metrics["val_acc"] > best_acc:
            best_acc = val_metrics["val_acc"]
            save_checkpoint(
                model, optimizer, epoch,
                {"val_acc": best_acc},
                f"checkpoints/phase2_{model_name}_best.pt",
                scheduler
            )
            print(f"New best accuracy: {best_acc:.4f}")

        # 定期チェックポイント
        if epoch % 20 == 0:
            save_checkpoint(
                model, optimizer, epoch,
                {"val_acc": val_metrics["val_acc"]},
                f"checkpoints/phase2_{model_name}_epoch{epoch}.pt",
                scheduler
            )

    total_time = time.time() - start_time
    history["total_time_sec"] = total_time
    history["best_val_acc"] = best_acc
    history["final_memory_usage"] = get_memory_usage()

    print(f"\nTraining complete!")
    print(f"Best Val Accuracy: {best_acc:.4f}")
    print(f"Total Time: {total_time / 3600:.2f} hours")

    return history


def main():
    parser = argparse.ArgumentParser(description="Phase 2: ViT Classification Training")
    parser.add_argument("--model", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"],
                        help="Model type")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Phase 2: Training {args.model}")
    print("=" * 50)

    history = train(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        seed=args.seed
    )

    # 結果保存
    output_dir = Path("experiments/phase2")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(history, output_dir / f"training_{args.model}.json")
    print(f"Results saved to: experiments/phase2/training_{args.model}.json")


if __name__ == "__main__":
    main()
