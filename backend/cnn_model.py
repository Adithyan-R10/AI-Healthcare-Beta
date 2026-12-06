# ==============================================================================
# cnn_model.py
# Hybrid EfficientNetV2-S + Vision Transformer (EffNetV2-ViT) architecture
# for the trained binary BreaKHis histopathology classifier.
# Keep layer names and dimensions unchanged to match effnetv2_vit_binary_best.pth.
# ==============================================================================

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


class PatchEmbedding(nn.Module):
    """Projects 2D feature map from CNN backbone into 1D token sequence."""

    def __init__(self, in_channels: int = 1280, embed_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                  # (B, D, H, W)
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, D)
        return x


class EffNetV2_ViT_Hybrid(nn.Module):
    """
    Hybrid EfficientNetV2-S and Vision Transformer (EffNetV2-ViT)
    for binary breast histopathology classification (0: Benign, 1: Malignant).
    """

    def __init__(
        self,
        num_classes: int = 2,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        mlp_dim: int = 512,
        dropout: float = 0.25,
        pretrained_backbone: bool = False,
    ):
        super().__init__()

        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained_backbone else None
        effnet = models.efficientnet_v2_s(weights=weights)
        self.backbone = effnet.features
        in_channels = 1280
        self.is_timm = False

        self.patch_embed = PatchEmbedding(in_channels=in_channels, embed_dim=embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 100, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)  # (B, 1280, 7, 7) for 224x224 input
        tokens = self.patch_embed(feat)
        batch_size, num_patches, _ = tokens.shape

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, tokens), dim=1)
        x = x + self.pos_embed[:, : (num_patches + 1), :]
        x = self.pos_drop(x)

        x = self.transformer(x)
        x = self.norm(x)

        cls_out = x[:, 0]
        return self.head(cls_out)


def load_effnetv2_vit_checkpoint(
    checkpoint_path: str, device: str = "cpu"
) -> Tuple[EffNetV2_ViT_Hybrid, Dict[str, Any]]:
    """Create EffNetV2_ViT_Hybrid and load weights from the saved training checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_absolute():
        resolved = Path(__file__).resolve().parent / ckpt_path
        if resolved.exists():
            checkpoint_path = str(resolved)

    model = EffNetV2_ViT_Hybrid(
        num_classes=2,
        embed_dim=256,
        num_heads=8,
        num_layers=4,
        mlp_dim=512,
        dropout=0.25,
        pretrained_backbone=False,
    ).to(device)

    try:
        raw_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        raw_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["model_state_dict"]
        metadata = raw_ckpt
    else:
        state_dict = raw_ckpt
        metadata = {"format": "state_dict", "num_keys": len(state_dict)}

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, metadata
