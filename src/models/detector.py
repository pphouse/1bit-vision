"""
Phase 3: 簡易物体検出ヘッド
ViT-Tinyエンコーダ + 分類/回帰ヘッド
"""

import torch
import torch.nn as nn
from typing import Dict, Literal, Optional

from ..bitlinear import BitLinear


class DetectionHead(nn.Module):
    """
    検出ヘッド（分類 + バウンディングボックス回帰）

    Args:
        embed_dim: 入力特徴量の次元
        num_classes: 分類クラス数
        use_bitlinear: BitLinearを使用するか
        quant_method: 量子化方式
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_classes: int = 10,
        use_bitlinear: bool = False,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        Linear = BitLinear if use_bitlinear else nn.Linear

        if use_bitlinear:
            self.cls_head = BitLinear(embed_dim, num_classes, quant_method=quant_method)
            self.bbox_head = nn.Sequential(
                BitLinear(embed_dim, embed_dim // 2, quant_method=quant_method),
                nn.ReLU(),
                BitLinear(embed_dim // 2, 4, quant_method=quant_method),
                nn.Sigmoid()  # 正規化座標 [0, 1]
            )
        else:
            self.cls_head = nn.Linear(embed_dim, num_classes)
            self.bbox_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Linear(embed_dim // 2, 4),
                nn.Sigmoid()
            )

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: エンコーダ出力 (B, embed_dim)

        Returns:
            {"logits": (B, num_classes), "bbox": (B, 4)}
        """
        logits = self.cls_head(features)
        bbox = self.bbox_head(features)
        return {"logits": logits, "bbox": bbox}


class ViTDetector(nn.Module):
    """
    ViT-Tiny + 検出ヘッド

    Args:
        encoder: ViTエンコーダ（forward_featuresメソッドを持つ）
        num_classes: 分類クラス数
        use_bitlinear_head: 検出ヘッドにBitLinearを使用するか
        quant_method: 量子化方式
    """

    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int = 10,
        use_bitlinear_head: bool = False,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = encoder.embed_dim

        # 元の分類ヘッドを削除
        if hasattr(encoder, 'head'):
            del encoder.head

        self.detection_head = DetectionHead(
            embed_dim=self.embed_dim,
            num_classes=num_classes,
            use_bitlinear=use_bitlinear_head,
            quant_method=quant_method
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: 入力画像 (B, 3, H, W)

        Returns:
            {"logits": (B, num_classes), "bbox": (B, 4)}
        """
        features = self.encoder.forward_features(x)  # (B, embed_dim)
        return self.detection_head(features)


class DetectionLoss(nn.Module):
    """
    検出損失（分類 + bbox回帰）

    Args:
        cls_weight: 分類損失の重み
        bbox_weight: bbox損失の重み
    """

    def __init__(self, cls_weight: float = 1.0, bbox_weight: float = 5.0):
        super().__init__()
        self.cls_weight = cls_weight
        self.bbox_weight = bbox_weight
        self.cls_loss_fn = nn.CrossEntropyLoss()
        self.bbox_loss_fn = nn.SmoothL1Loss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: {"logits": (B, C), "bbox": (B, 4)}
            targets: {"label": (B,), "bbox": (B, 4)}

        Returns:
            {"loss": total, "cls_loss": cls, "bbox_loss": bbox}
        """
        cls_loss = self.cls_loss_fn(outputs["logits"], targets["label"])
        bbox_loss = self.bbox_loss_fn(outputs["bbox"], targets["bbox"])

        total_loss = self.cls_weight * cls_loss + self.bbox_weight * bbox_loss

        return {
            "loss": total_loss,
            "cls_loss": cls_loss,
            "bbox_loss": bbox_loss
        }
