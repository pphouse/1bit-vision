"""Phase 2: 分類評価スクリプト"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.vit_tiny import vit_tiny_patch4_32
from src.models.vit_tiny_1bit import vit_tiny_1bit_patch4_32
from src.train.utils import get_device, load_checkpoint, save_results


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """評価"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model", type=str, default="fp32",
                        choices=["fp32", "1bit_mean", "1bit_median"])
    args = parser.parse_args()

    device = get_device()

    # モデル作成
    if args.model == "fp32":
        model = vit_tiny_patch4_32(num_classes=10)
    elif args.model == "1bit_mean":
        model = vit_tiny_1bit_patch4_32(num_classes=10, quant_method="mean")
    else:
        model = vit_tiny_1bit_patch4_32(num_classes=10, quant_method="median")

    # チェックポイントロード
    load_checkpoint(args.checkpoint, model)
    model = model.to(device)

    # データローダー
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ])
    dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)

    # 評価
    accuracy = evaluate(model, loader, device)
    print(f"Test Accuracy: {accuracy:.4f}")

    # 結果保存
    results = {"model": args.model, "accuracy": accuracy, "checkpoint": args.checkpoint}
    output_dir = Path("experiments/phase2")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(results, output_dir / f"eval_{args.model}.json")


if __name__ == "__main__":
    main()
