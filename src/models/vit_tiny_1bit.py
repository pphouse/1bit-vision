"""
ViT-Tiny 1.58bit版
BitLinear層を使用した量子化モデル
"""

import torch
import torch.nn as nn
from typing import Literal

from ..bitlinear import BitLinear


class BitAttention(nn.Module):
    """BitLinear版マルチヘッド自己注意機構"""

    def __init__(
        self,
        dim: int,
        num_heads: int = 3,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = BitLinear(dim, dim * 3, bias=qkv_bias, quant_method=quant_method)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = BitLinear(dim, dim, quant_method=quant_method)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class BitMLP(nn.Module):
    """BitLinear版フィードフォワードネットワーク"""

    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        out_features: int = None,
        drop: float = 0.0,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4

        self.fc1 = BitLinear(in_features, hidden_features, quant_method=quant_method)
        self.act = nn.GELU()
        self.fc2 = BitLinear(hidden_features, out_features, quant_method=quant_method)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class BitBlock(nn.Module):
    """BitLinear版Transformerブロック"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BitAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop,
            quant_method=quant_method
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = BitMLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
            quant_method=quant_method
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """画像をパッチに分割して埋め込み（Conv2Dは量子化しない）"""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class ViTTiny1Bit(nn.Module):
    """
    ViT-Tiny 1.58bit版 for CIFAR-10

    Args:
        img_size: 入力画像サイズ
        patch_size: パッチサイズ
        in_chans: 入力チャンネル数
        num_classes: 分類クラス数
        embed_dim: 埋め込み次元
        depth: Transformerブロック数
        num_heads: 注意機構のヘッド数
        mlp_ratio: MLPの隠れ層倍率
        drop_rate: ドロップアウト率
        attn_drop_rate: 注意機構のドロップアウト率
        quant_method: 量子化方式 ("mean" or "median")
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.quant_method = quant_method

        # Patch embedding (not quantized)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim
        )
        num_patches = self.patch_embed.num_patches

        # CLS token and position embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        # BitLinear Transformer blocks
        self.blocks = nn.Sequential(*[
            BitBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                quant_method=quant_method
            )
            for _ in range(depth)
        ])

        # Classifier head (quantized)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = BitLinear(embed_dim, num_classes, quant_method=quant_method)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m):
        if isinstance(m, (nn.Linear, BitLinear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """特徴抽出（CLSトークンを返す）"""
        B = x.shape[0]

        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.blocks(x)
        x = self.norm(x)

        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.head(x)
        return x


def vit_tiny_1bit_patch4_32(
    num_classes: int = 10,
    quant_method: Literal["mean", "median"] = "mean",
    **kwargs
) -> ViTTiny1Bit:
    """ViT-Tiny 1.58bit for CIFAR-10 (32x32, patch_size=4)"""
    return ViTTiny1Bit(
        img_size=32,
        patch_size=4,
        num_classes=num_classes,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4.0,
        quant_method=quant_method,
        **kwargs
    )
