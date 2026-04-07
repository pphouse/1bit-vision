"""
BitLinear層の実装
1.58bit量子化Linear層（重み: {-1, 0, +1}、活性化: 8bit整数）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal


class BitLinear(nn.Linear):
    """
    1.58bit量子化Linear層

    重み: {-1, 0, +1} に量子化（absmean方式）
    活性化: 8bit整数に量子化（absmax方式）
    学習時はSTE（Straight-Through Estimator）で勾配を流す

    Args:
        in_features: 入力特徴量の次元
        out_features: 出力特徴量の次元
        bias: バイアスを使用するかどうか
        quant_method: 量子化方式 ("mean" or "median")
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__(in_features, out_features, bias)
        self.quant_method = quant_method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --- 重みの量子化 ---
        if self.quant_method == "mean":
            scale = self.weight.abs().mean()
        else:  # median
            scale = self.weight.abs().median()
        scale = scale.clamp(min=1e-5)
        w_quant = (self.weight / scale).round().clamp(-1, 1) * scale
        # STE: forward は量子化値、backward はフルプレシジョン勾配
        w = self.weight + (w_quant - self.weight).detach()

        # --- 活性化の8bit量子化 ---
        x_scale = x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5) / 127.0
        x_quant = (x / x_scale).round().clamp(-128, 127) * x_scale

        return F.linear(x_quant, w, self.bias)


def convert_to_bitlinear(
    model: nn.Module,
    quant_method: Literal["mean", "median"] = "mean"
) -> nn.Module:
    """
    モデル内の全nn.LinearをBitLinearに置き換える

    Args:
        model: 変換対象のモデル
        quant_method: 量子化方式

    Returns:
        BitLinear化されたモデル
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            bit_layer = BitLinear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                quant_method=quant_method
            )
            bit_layer.weight = module.weight
            if module.bias is not None:
                bit_layer.bias = module.bias
            setattr(model, name, bit_layer)
        else:
            convert_to_bitlinear(module, quant_method)
    return model
