"""
Phase 4: OCRエンコーダ・デコーダ
ViT-Tinyエンコーダ + Transformerデコーダ
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Literal, Optional, Tuple

from ..bitlinear import BitLinear


class BitTransformerDecoderLayer(nn.Module):
    """BitLinear版Transformerデコーダ層"""

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.1,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # Self-attention
        self.self_attn_qkv = BitLinear(d_model, d_model * 3, quant_method=quant_method)
        self.self_attn_proj = BitLinear(d_model, d_model, quant_method=quant_method)

        # Cross-attention
        self.cross_attn_q = BitLinear(d_model, d_model, quant_method=quant_method)
        self.cross_attn_kv = BitLinear(d_model, d_model * 2, quant_method=quant_method)
        self.cross_attn_proj = BitLinear(d_model, d_model, quant_method=quant_method)

        # FFN
        self.ffn = nn.Sequential(
            BitLinear(d_model, dim_feedforward, quant_method=quant_method),
            nn.GELU(),
            nn.Dropout(dropout),
            BitLinear(dim_feedforward, d_model, quant_method=quant_method),
            nn.Dropout(dropout)
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def _self_attention(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.self_attn_qkv(x).reshape(B, T, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, nhead, T, head_dim)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float('-inf'))
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.self_attn_proj(out)

    def _cross_attention(
        self,
        x: torch.Tensor,
        memory: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape
        S = memory.size(1)

        q = self.cross_attn_q(x).reshape(B, T, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.cross_attn_kv(memory).reshape(B, S, 2, self.nhead, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.cross_attn_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention
        x = x + self.dropout(self._self_attention(self.norm1(x), tgt_mask))
        # Cross-attention
        x = x + self.dropout(self._cross_attention(self.norm2(x), memory))
        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class TransformerDecoderLayer(nn.Module):
    """FP32版Transformerデコーダ層"""

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.1
    ):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # Self-attention
        self.self_attn_qkv = nn.Linear(d_model, d_model * 3)
        self.self_attn_proj = nn.Linear(d_model, d_model)

        # Cross-attention
        self.cross_attn_q = nn.Linear(d_model, d_model)
        self.cross_attn_kv = nn.Linear(d_model, d_model * 2)
        self.cross_attn_proj = nn.Linear(d_model, d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def _self_attention(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.self_attn_qkv(x).reshape(B, T, 3, self.nhead, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float('-inf'))
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.self_attn_proj(out)

    def _cross_attention(
        self,
        x: torch.Tensor,
        memory: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape
        S = memory.size(1)

        q = self.cross_attn_q(x).reshape(B, T, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.cross_attn_kv(memory).reshape(B, S, 2, self.nhead, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.cross_attn_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.dropout(self._self_attention(self.norm1(x), tgt_mask))
        x = x + self.dropout(self._cross_attention(self.norm2(x), memory))
        x = x + self.ffn(self.norm3(x))
        return x


class OCRDecoder(nn.Module):
    """
    OCRデコーダ（自己回帰的テキスト生成）

    Args:
        vocab_size: 語彙サイズ
        d_model: モデル次元
        nhead: ヘッド数
        num_layers: デコーダ層数
        max_len: 最大シーケンス長
        dropout: ドロップアウト率
        use_bitlinear: BitLinearを使用するか
        quant_method: 量子化方式
    """

    def __init__(
        self,
        vocab_size: int = 73,
        d_model: int = 192,
        nhead: int = 3,
        num_layers: int = 2,
        max_len: int = 20,
        dropout: float = 0.1,
        use_bitlinear: bool = False,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Token embedding
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))

        # Decoder layers
        if use_bitlinear:
            self.layers = nn.ModuleList([
                BitTransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                    quant_method=quant_method
                )
                for _ in range(num_layers)
            ])
            self.head = BitLinear(d_model, vocab_size, quant_method=quant_method)
        else:
            self.layers = nn.ModuleList([
                TransformerDecoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=dropout
                )
                for _ in range(num_layers)
            ])
            self.head = nn.Linear(d_model, vocab_size)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """因果マスクを生成"""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            tgt: ターゲットシーケンス (B, T)
            memory: エンコーダ出力 (B, S, d_model)

        Returns:
            logits (B, T, vocab_size)
        """
        B, T = tgt.shape
        device = tgt.device

        # Embedding
        x = self.embed(tgt) + self.pos_embed[:, :T, :]
        x = self.dropout(x)

        # Causal mask
        tgt_mask = self._generate_causal_mask(T, device)

        # Decoder layers
        for layer in self.layers:
            x = layer(x, memory, tgt_mask)

        x = self.norm(x)
        logits = self.head(x)

        return logits


class OCRModel(nn.Module):
    """
    OCRモデル（エンコーダ + デコーダ）

    Args:
        encoder: ViTエンコーダ
        vocab_size: 語彙サイズ
        decoder_layers: デコーダ層数
        max_len: 最大シーケンス長
        use_bitlinear_decoder: デコーダにBitLinearを使用するか
        quant_method: 量子化方式
    """

    def __init__(
        self,
        encoder: nn.Module,
        vocab_size: int = 73,
        decoder_layers: int = 2,
        max_len: int = 20,
        use_bitlinear_decoder: bool = False,
        quant_method: Literal["mean", "median"] = "mean"
    ):
        super().__init__()
        self.encoder = encoder
        self.d_model = encoder.embed_dim

        self.decoder = OCRDecoder(
            vocab_size=vocab_size,
            d_model=self.d_model,
            nhead=3,
            num_layers=decoder_layers,
            max_len=max_len,
            use_bitlinear=use_bitlinear_decoder,
            quant_method=quant_method
        )

        self.vocab_size = vocab_size
        self.max_len = max_len

    def forward(
        self,
        images: torch.Tensor,
        tgt: torch.Tensor
    ) -> torch.Tensor:
        """
        学習時のforward

        Args:
            images: 入力画像 (B, 3, H, W)
            tgt: ターゲットシーケンス (B, T)

        Returns:
            logits (B, T, vocab_size)
        """
        # エンコーダ（全パッチ出力を取得）
        B = images.shape[0]
        x = self.encoder.patch_embed(images)
        cls_tokens = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.encoder.pos_embed
        x = self.encoder.pos_drop(x)
        x = self.encoder.blocks(x)
        memory = self.encoder.norm(x)  # (B, num_patches+1, d_model)

        # デコーダ
        logits = self.decoder(tgt, memory)
        return logits

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        sos_idx: int = 1,
        eos_idx: int = 2
    ) -> torch.Tensor:
        """
        推論時のグリーディ生成

        Args:
            images: 入力画像 (B, 3, H, W)
            sos_idx: SOSトークンのインデックス
            eos_idx: EOSトークンのインデックス

        Returns:
            generated (B, max_len)
        """
        self.eval()
        B = images.shape[0]
        device = images.device

        # エンコーダ
        x = self.encoder.patch_embed(images)
        cls_tokens = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.encoder.pos_embed
        x = self.encoder.pos_drop(x)
        x = self.encoder.blocks(x)
        memory = self.encoder.norm(x)

        # 自己回帰生成
        generated = torch.full((B, self.max_len), 0, dtype=torch.long, device=device)
        generated[:, 0] = sos_idx

        for t in range(1, self.max_len):
            logits = self.decoder(generated[:, :t], memory)
            next_token = logits[:, -1, :].argmax(dim=-1)
            generated[:, t] = next_token

        return generated
