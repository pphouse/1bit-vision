"""
Phase 4: OCR学習スクリプト
ViT-Tiny + Transformerデコーダで合成OCRを学習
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

from src.models.vit_tiny import ViTTiny
from src.models.vit_tiny_1bit import ViTTiny1Bit
from src.models.ocr import OCRModel
from src.data.synth_ocr import (
    get_ocr_loaders,
    compute_cer,
    indices_to_text,
    VOCAB_SIZE,
    PAD_IDX,
    SOS_IDX,
    EOS_IDX
)
from src.train.utils import (
    set_seed,
    get_device,
    save_checkpoint,
    save_results,
    count_parameters,
    get_memory_usage,
    AverageMeter,
    CosineWarmupScheduler,
)


def create_ocr_model(
    encoder_type: Literal["fp32", "1bit_mean", "1bit_median"] = "fp32",
    decoder_type: Literal["fp32", "1bit"] = "fp32",
    img_width: int = 128,
    img_height: int = 32
) -> OCRModel:
    """OCRモデルを作成"""
    # 128x32の画像用にエンコーダを設定
    # patch_size=4: 横32パッチ、縦8パッチ = 256パッチ
    patch_size = 4
    num_patches_w = img_width // patch_size  # 32
    num_patches_h = img_height // patch_size  # 8

    if encoder_type == "fp32":
        encoder = ViTTiny(
            img_size=img_width,  # 正方形でないため後で調整
            patch_size=patch_size,
            num_classes=10,  # ダミー
            embed_dim=192,
            depth=12,
            num_heads=3
        )
        # パッチ埋め込みを非正方形に対応
        encoder.patch_embed.num_patches = num_patches_w * num_patches_h
        encoder.patch_embed.proj = nn.Conv2d(3, 192, kernel_size=patch_size, stride=patch_size)
        encoder.pos_embed = nn.Parameter(torch.zeros(1, num_patches_w * num_patches_h + 1, 192))
        nn.init.trunc_normal_(encoder.pos_embed, std=0.02)
        quant_method = "mean"
    elif encoder_type == "1bit_mean":
        encoder = ViTTiny1Bit(
            img_size=img_width,
            patch_size=patch_size,
            num_classes=10,
            embed_dim=192,
            depth=12,
            num_heads=3,
            quant_method="mean"
        )
        encoder.patch_embed.num_patches = num_patches_w * num_patches_h
        encoder.patch_embed.proj = nn.Conv2d(3, 192, kernel_size=patch_size, stride=patch_size)
        encoder.pos_embed = nn.Parameter(torch.zeros(1, num_patches_w * num_patches_h + 1, 192))
        nn.init.trunc_normal_(encoder.pos_embed, std=0.02)
        quant_method = "mean"
    else:  # 1bit_median
        encoder = ViTTiny1Bit(
            img_size=img_width,
            patch_size=patch_size,
            num_classes=10,
            embed_dim=192,
            depth=12,
            num_heads=3,
            quant_method="median"
        )
        encoder.patch_embed.num_patches = num_patches_w * num_patches_h
        encoder.patch_embed.proj = nn.Conv2d(3, 192, kernel_size=patch_size, stride=patch_size)
        encoder.pos_embed = nn.Parameter(torch.zeros(1, num_patches_w * num_patches_h + 1, 192))
        nn.init.trunc_normal_(encoder.pos_embed, std=0.02)
        quant_method = "median"

    use_bitlinear_decoder = decoder_type == "1bit"

    model = OCRModel(
        encoder=encoder,
        vocab_size=VOCAB_SIZE,
        decoder_layers=2,
        max_len=20,
        use_bitlinear_decoder=use_bitlinear_decoder,
        quant_method=quant_method
    )

    return model


def train_one_epoch(
    model: OCRModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    teacher_forcing_ratio: float = 0.9
) -> Dict[str, float]:
    """1エポックの学習"""
    model.train()
    loss_meter = AverageMeter()
    cer_meter = AverageMeter()

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for images, labels, texts in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # Teacher forcing: 入力はSOS〜最後から2番目まで、ターゲットは2番目〜最後まで
        tgt_input = labels[:, :-1]  # (B, T-1)
        tgt_output = labels[:, 1:]  # (B, T-1)

        optimizer.zero_grad()
        logits = model(images, tgt_input)

        # ロス計算（PADを無視）
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1)
        )
        loss.backward()
        optimizer.step()

        # CER計算（推論モードで）
        with torch.no_grad():
            generated = model.generate(images, sos_idx=SOS_IDX, eos_idx=EOS_IDX)
            batch_cer = 0.0
            for pred, gt in zip(generated, texts):
                pred_text = indices_to_text(pred)
                batch_cer += compute_cer(pred_text, gt)
            batch_cer /= len(texts)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        cer_meter.update(batch_cer, batch_size)

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", cer=f"{cer_meter.avg:.4f}")

    if device.type == "mps":
        torch.mps.empty_cache()

    return {"train_loss": loss_meter.avg, "train_cer": cer_meter.avg}


@torch.no_grad()
def evaluate(
    model: OCRModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """評価"""
    model.eval()
    loss_meter = AverageMeter()
    cer_meter = AverageMeter()
    exact_match = 0
    total = 0

    for images, labels, texts in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        labels = labels.to(device)

        tgt_input = labels[:, :-1]
        tgt_output = labels[:, 1:]

        logits = model(images, tgt_input)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1)
        )

        # 推論
        generated = model.generate(images, sos_idx=SOS_IDX, eos_idx=EOS_IDX)
        batch_cer = 0.0
        for pred, gt in zip(generated, texts):
            pred_text = indices_to_text(pred)
            batch_cer += compute_cer(pred_text, gt)
            if pred_text == gt:
                exact_match += 1
            total += 1
        batch_cer /= len(texts)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        cer_meter.update(batch_cer, batch_size)

    return {
        "val_loss": loss_meter.avg,
        "val_cer": cer_meter.avg,
        "val_exact_match": exact_match / total if total > 0 else 0
    }


def train(
    encoder_type: Literal["fp32", "1bit_mean", "1bit_median"] = "fp32",
    decoder_type: Literal["fp32", "1bit"] = "fp32",
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    warmup_epochs: int = 5,
    seed: int = 42
) -> Dict[str, Any]:
    """メイン学習関数"""
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    # モデル作成
    model = create_ocr_model(
        encoder_type=encoder_type,
        decoder_type=decoder_type
    )
    model = model.to(device)

    model_name = f"ocr_enc{encoder_type}_dec{decoder_type}"
    num_params = count_parameters(model)
    print(f"Model: {model_name}, Parameters: {num_params:,}")

    # データローダー
    train_loader, val_loader = get_ocr_loaders(
        batch_size=batch_size,
        train_samples=50000,
        val_samples=5000
    )

    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_epochs=warmup_epochs, max_epochs=epochs
    )

    # 学習履歴
    history = {
        "encoder_type": encoder_type,
        "decoder_type": decoder_type,
        "model_name": model_name,
        "num_params": num_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": str(device),
        "train_loss": [],
        "train_cer": [],
        "val_loss": [],
        "val_cer": [],
        "val_exact_match": [],
    }

    best_cer = float("inf")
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
        history["train_cer"].append(train_metrics["train_cer"])
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_cer"].append(val_metrics["val_cer"])
        history["val_exact_match"].append(val_metrics["val_exact_match"])

        print(f"Train - Loss: {train_metrics['train_loss']:.4f}, CER: {train_metrics['train_cer']:.4f}")
        print(f"Val - Loss: {val_metrics['val_loss']:.4f}, CER: {val_metrics['val_cer']:.4f}, Exact: {val_metrics['val_exact_match']:.4f}")

        # ベストモデル保存
        if val_metrics["val_cer"] < best_cer:
            best_cer = val_metrics["val_cer"]
            save_checkpoint(
                model, optimizer, epoch,
                {"val_cer": best_cer},
                f"checkpoints/phase4_{model_name}_best.pt",
                scheduler
            )
            print(f"New best CER: {best_cer:.4f}")

    total_time = time.time() - start_time
    history["total_time_sec"] = total_time
    history["best_val_cer"] = best_cer
    history["final_memory_usage"] = get_memory_usage()

    print(f"\nTraining complete!")
    print(f"Best Val CER: {best_cer:.4f}")
    print(f"Total Time: {total_time / 3600:.2f} hours")

    return history


def main():
    parser = argparse.ArgumentParser(description="Phase 4: OCR Training")
    parser.add_argument("--encoder", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"])
    parser.add_argument("--decoder", type=str, default="fp32",
                        choices=["fp32", "1bit"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 50)
    print(f"Phase 4: OCR Training (enc={args.encoder}, dec={args.decoder})")
    print("=" * 50)

    history = train(
        encoder_type=args.encoder,
        decoder_type=args.decoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed
    )

    # 結果保存
    output_dir = Path("experiments/phase4")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(history, output_dir / f"training_enc{args.encoder}_dec{args.decoder}.json")
    print(f"Results saved to: experiments/phase4/")


if __name__ == "__main__":
    main()
