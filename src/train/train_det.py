"""
Phase 3: 物体検出学習スクリプト
ViT-Tiny（FP32 / 1.58bit）で簡易検出を学習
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
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.vit_tiny import vit_tiny_patch4_32
from src.models.vit_tiny_1bit import vit_tiny_1bit_patch4_32
from src.models.detector import ViTDetector, DetectionLoss
from src.data.synth_detect import get_detection_loaders, compute_iou
from src.train.utils import (
    set_seed,
    get_device,
    save_checkpoint,
    load_checkpoint,
    save_results,
    count_parameters,
    get_memory_usage,
    AverageMeter,
    CosineWarmupScheduler,
)


class ViTDetector64(nn.Module):
    """64x64入力用のViT Detector"""

    def __init__(
        self,
        model_type: Literal["fp32", "1bit_mean", "1bit_median"] = "fp32",
        num_classes: int = 10,
        pretrained_path: str = None
    ):
        super().__init__()

        # 64x64用に patch_size=4, img_size=64 で再構築
        if model_type == "fp32":
            from src.models.vit_tiny import ViTTiny
            self.encoder = ViTTiny(
                img_size=64, patch_size=4, num_classes=num_classes,
                embed_dim=192, depth=12, num_heads=3
            )
            use_bitlinear = False
            quant_method = "mean"
        elif model_type == "1bit_mean":
            from src.models.vit_tiny_1bit import ViTTiny1Bit
            self.encoder = ViTTiny1Bit(
                img_size=64, patch_size=4, num_classes=num_classes,
                embed_dim=192, depth=12, num_heads=3, quant_method="mean"
            )
            use_bitlinear = True
            quant_method = "mean"
        else:  # 1bit_median
            from src.models.vit_tiny_1bit import ViTTiny1Bit
            self.encoder = ViTTiny1Bit(
                img_size=64, patch_size=4, num_classes=num_classes,
                embed_dim=192, depth=12, num_heads=3, quant_method="median"
            )
            use_bitlinear = True
            quant_method = "median"

        self.embed_dim = self.encoder.embed_dim

        # 事前学習済み重みをロード（サイズが合う部分のみ）
        if pretrained_path and Path(pretrained_path).exists():
            print(f"Loading pretrained weights from: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location="cpu")
            state_dict = checkpoint["model_state_dict"]
            # pos_embedのサイズが異なる場合はスキップ
            model_state = self.encoder.state_dict()
            for key in list(state_dict.keys()):
                if key in model_state:
                    if state_dict[key].shape != model_state[key].shape:
                        print(f"Skipping {key}: shape mismatch")
                        del state_dict[key]
            self.encoder.load_state_dict(state_dict, strict=False)

        # 検出ヘッド
        from src.models.detector import DetectionHead
        self.detection_head = DetectionHead(
            embed_dim=self.embed_dim,
            num_classes=num_classes,
            use_bitlinear=use_bitlinear,
            quant_method=quant_method
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.forward_features(x)
        return self.detection_head(features)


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
    cls_loss_meter = AverageMeter()
    bbox_loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    iou_meter = AverageMeter()

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for images, targets in pbar:
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        optimizer.zero_grad()
        outputs = model(images)
        losses = criterion(outputs, targets)
        losses["loss"].backward()
        optimizer.step()

        # メトリクス計算
        _, predicted = outputs["logits"].max(1)
        acc = predicted.eq(targets["label"]).float().mean().item()
        iou = compute_iou(outputs["bbox"], targets["bbox"]).mean().item()

        batch_size = images.size(0)
        loss_meter.update(losses["loss"].item(), batch_size)
        cls_loss_meter.update(losses["cls_loss"].item(), batch_size)
        bbox_loss_meter.update(losses["bbox_loss"].item(), batch_size)
        acc_meter.update(acc, batch_size)
        iou_meter.update(iou, batch_size)

        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            acc=f"{acc_meter.avg:.4f}",
            iou=f"{iou_meter.avg:.4f}"
        )

    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "train_loss": loss_meter.avg,
        "train_cls_loss": cls_loss_meter.avg,
        "train_bbox_loss": bbox_loss_meter.avg,
        "train_acc": acc_meter.avg,
        "train_iou": iou_meter.avg
    }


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
    iou_meter = AverageMeter()
    iou_50_count = 0
    total_count = 0

    for images, targets in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        outputs = model(images)
        losses = criterion(outputs, targets)

        _, predicted = outputs["logits"].max(1)
        acc = predicted.eq(targets["label"]).float().mean().item()
        ious = compute_iou(outputs["bbox"], targets["bbox"])
        iou = ious.mean().item()
        iou_50_count += (ious >= 0.5).sum().item()
        total_count += images.size(0)

        batch_size = images.size(0)
        loss_meter.update(losses["loss"].item(), batch_size)
        acc_meter.update(acc, batch_size)
        iou_meter.update(iou, batch_size)

    return {
        "val_loss": loss_meter.avg,
        "val_acc": acc_meter.avg,
        "val_iou": iou_meter.avg,
        "val_iou_50": iou_50_count / total_count if total_count > 0 else 0
    }


def train(
    model_type: Literal["fp32", "1bit_mean", "1bit_median"] = "fp32",
    pretrained_path: str = None,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 0.05,
    warmup_epochs: int = 3,
    cls_weight: float = 1.0,
    bbox_weight: float = 5.0,
    seed: int = 42
) -> Dict[str, Any]:
    """メイン学習関数"""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    # モデル作成
    model = ViTDetector64(
        model_type=model_type,
        num_classes=10,
        pretrained_path=pretrained_path
    )
    model = model.to(device)

    model_name = f"vit_detector_{model_type}"
    num_params = count_parameters(model)
    print(f"Model: {model_name}, Parameters: {num_params:,}")

    # データローダー
    train_loader, val_loader = get_detection_loaders(
        batch_size=batch_size,
        canvas_size=64,
        train_samples=50000,
        val_samples=10000
    )

    # Loss, Optimizer, Scheduler
    criterion = DetectionLoss(cls_weight=cls_weight, bbox_weight=bbox_weight)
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
        "cls_weight": cls_weight,
        "bbox_weight": bbox_weight,
        "seed": seed,
        "device": str(device),
        "train_loss": [],
        "train_acc": [],
        "train_iou": [],
        "val_loss": [],
        "val_acc": [],
        "val_iou": [],
        "val_iou_50": [],
    }

    best_iou = 0.0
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
        history["train_iou"].append(train_metrics["train_iou"])
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_acc"].append(val_metrics["val_acc"])
        history["val_iou"].append(val_metrics["val_iou"])
        history["val_iou_50"].append(val_metrics["val_iou_50"])

        print(f"Train - Loss: {train_metrics['train_loss']:.4f}, Acc: {train_metrics['train_acc']:.4f}, IoU: {train_metrics['train_iou']:.4f}")
        print(f"Val - Loss: {val_metrics['val_loss']:.4f}, Acc: {val_metrics['val_acc']:.4f}, IoU: {val_metrics['val_iou']:.4f}, IoU@0.5: {val_metrics['val_iou_50']:.4f}")

        # ベストモデル保存
        if val_metrics["val_iou"] > best_iou:
            best_iou = val_metrics["val_iou"]
            save_checkpoint(
                model, optimizer, epoch,
                {"val_iou": best_iou, "val_acc": val_metrics["val_acc"]},
                f"checkpoints/phase3_{model_name}_best.pt",
                scheduler
            )
            print(f"New best IoU: {best_iou:.4f}")

    total_time = time.time() - start_time
    history["total_time_sec"] = total_time
    history["best_val_iou"] = best_iou
    history["final_memory_usage"] = get_memory_usage()

    print(f"\nTraining complete!")
    print(f"Best Val IoU: {best_iou:.4f}")
    print(f"Total Time: {total_time / 3600:.2f} hours")

    return history


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Detection Training")
    parser.add_argument("--model", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"])
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Path to pretrained Phase 2 checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--cls_weight", type=float, default=1.0)
    parser.add_argument("--bbox_weight", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Phase 3: Detection Training ({args.model})")
    print("=" * 50)

    history = train(
        model_type=args.model,
        pretrained_path=args.pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        cls_weight=args.cls_weight,
        bbox_weight=args.bbox_weight,
        seed=args.seed
    )

    # 結果保存
    output_dir = Path("experiments/phase3")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(history, output_dir / f"training_{args.model}.json")
    print(f"Results saved to: experiments/phase3/training_{args.model}.json")


if __name__ == "__main__":
    main()
