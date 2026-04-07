"""モデル定義"""

from .vit_tiny import ViTTiny, vit_tiny_patch4_32
from .vit_tiny_1bit import ViTTiny1Bit, vit_tiny_1bit_patch4_32

__all__ = [
    "ViTTiny",
    "vit_tiny_patch4_32",
    "ViTTiny1Bit",
    "vit_tiny_1bit_patch4_32",
]
