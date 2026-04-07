"""Phase 3: 検出評価スクリプト"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.synth_detect import get_detection_loaders, compute_iou
from src.train.utils import get_device, save_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"])
    args = parser.parse_args()

    device = get_device()

    # モデルロード
    from src.train.train_det import ViTDetector64
    model = ViTDetector64(model_type=args.model)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # データローダー
    _, val_loader = get_detection_loaders(batch_size=64, val_samples=10000)

    # 評価
    total_iou = 0
    iou_50_count = 0
    correct_cls = 0
    total = 0

    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}

            outputs = model(images)

            # IoU計算
            ious = compute_iou(outputs["bbox"], targets["bbox"])
            total_iou += ious.sum().item()
            iou_50_count += (ious >= 0.5).sum().item()

            # 分類精度
            _, predicted = outputs["logits"].max(1)
            correct_cls += predicted.eq(targets["label"]).sum().item()

            total += images.size(0)

    results = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "mIoU": total_iou / total,
        "IoU@0.5": iou_50_count / total,
        "classification_acc": correct_cls / total
    }

    print(f"mIoU: {results['mIoU']:.4f}")
    print(f"IoU@0.5: {results['IoU@0.5']:.4f}")
    print(f"Classification Acc: {results['classification_acc']:.4f}")

    output_dir = Path("experiments/phase3")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(results, output_dir / f"eval_{args.model}.json")


if __name__ == "__main__":
    main()
