# ==============================================================================
# cnn_model.py
# ADBNet architecture for the trained binary BreaKHis classifier.
# Keep layer names and dimensions unchanged to match the Kaggle checkpoint.
# ==============================================================================

from typing import Optional

import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        downsample: bool = True,
    ):
        super().__init__()
        self.downsample = downsample
        self.conv1 = SeparableConv2d(
            in_channels, out_channels, kernel_size=kernel_size
        )
        self.gelu1 = nn.GELU()
        self.conv2 = SeparableConv2d(
            out_channels, out_channels, kernel_size=kernel_size
        )
        self.gelu2 = nn.GELU()

        if downsample:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.pool_gelu = nn.GELU()
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=1, bias=False
                ),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
        else:
            self.pool = nn.Identity()
            self.pool_gelu = nn.Identity()
            self.shortcut = (
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=1, bias=False
                )
                if in_channels != out_channels
                else nn.Identity()
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.gelu1(self.conv1(x))
        out = self.gelu2(self.conv2(out))
        if self.downsample:
            out = self.pool_gelu(self.pool(out))
        return out + residual


class DeepBroadBlock(nn.Module):
    def __init__(self, channels: int = 1024, dropout_rate: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.gelu1 = nn.GELU()

        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.gelu2 = nn.GELU()

        self.conv3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.gelu3 = nn.GELU()

        self.conv4 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.gelu4 = nn.GELU()

        self.drop = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, channels), nn.GELU())
        self.fuse_conv = nn.Conv2d(
            channels * 2, channels, kernel_size=1, bias=False
        )
        self.fuse_gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z1 = self.drop(self.gelu1(self.conv1(x)))
        z2 = self.drop(self.gelu2(self.conv2(z1)))
        z3 = self.drop(self.gelu3(self.conv3(z2)))
        h = self.gelu4(self.conv4(z3))

        b, c, height, width = x.shape
        pooled = self.gap(h).view(b, c)
        w = self.fc(pooled)
        w_spatial = w.view(b, c, 1, 1).expand(-1, -1, height, width)

        y = torch.cat([x, w_spatial], dim=1)
        fused = self.fuse_gelu(self.fuse_conv(y))
        return fused

    def print_weight_diagnostics(self):
        print("\n===== DeepBroadBlock Weight Diagnostics =====")

        layers = [
            ("conv1", self.conv1),
            ("conv2", self.conv2),
            ("conv3", self.conv3),
            ("conv4", self.conv4),
            ("fuse_conv", self.fuse_conv),
        ]

        for name, layer in layers:
            weights = layer.weight.detach()
            print(
                f"{name}: "
                f"min={weights.min().item():.6f}, "
                f"max={weights.max().item():.6f}, "
                f"mean_abs={weights.abs().mean().item():.6f}"
            )

            if layer.bias is not None:
                bias = layer.bias.detach()
                print(
                    f"  bias min={bias.min().item():.6f}, "
                    f"max={bias.max().item():.6f}"
                )

        print("=============================================\n")



class ModifiedChannelAttention(nn.Module):
    def __init__(self, channels: int = 1024, reduction: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction, 32)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(
                channels * 2, mid_channels, kernel_size=1, stride=1, bias=False
            ),
            LayerNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(
                mid_channels, channels, kernel_size=1, stride=1, bias=True
            ),
            nn.Sigmoid(),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        avg_out = self.avg_pool(f)
        max_out = self.max_pool(f)
        pooled = torch.cat([avg_out, max_out], dim=1)
        return f * self.mlp(pooled)



class ModifiedSpatialAttention(nn.Module):
    def __init__(self, channels: int = 1024):
        super().__init__()
        mid_channels = 32

        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(
                channels, mid_channels,
                kernel_size=1, stride=1, bias=False
            ),
            LayerNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(
                mid_channels, 1,
                kernel_size=1, stride=1, bias=True
            ),
        )

        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(
                channels, mid_channels,
                kernel_size=3, stride=1,
                padding=1, bias=False
            ),
            LayerNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(
                mid_channels, 1,
                kernel_size=1, stride=1, bias=True
            ),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, f_prime: torch.Tensor) -> torch.Tensor:
        m1 = self.branch_1x1(f_prime)
        m2 = self.branch_3x3(f_prime)

        attention_logits = m1 * m2
        attention_mask = self.sigmoid(attention_logits)
        output = f_prime * attention_mask

        return output

class ModifiedCBAM(nn.Module):
    def __init__(self, channels: int = 1024, reduction: int = 16):
        super().__init__()
        self.channel_attention = ModifiedChannelAttention(
            channels=channels, reduction=reduction
        )
        self.spatial_attention = ModifiedSpatialAttention(channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_attention(self.channel_attention(x))


class ADBNet(nn.Module):
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.40):
        super().__init__()
        self.num_classes = num_classes

        # Initial convolutional layers
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, padding=1, bias=False
        )
        self.gelu1 = nn.GELU()

        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=1, bias=False
        )
        self.gelu2 = nn.GELU()

        self.bn_init = nn.BatchNorm2d(64)
        self.maxpool_init = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool_gelu = nn.GELU()

        # Three residual blocks
        self.res_block1 = ResidualBlock(
            in_channels=64, out_channels=128, kernel_size=3, downsample=True
        )
        self.res_block2 = ResidualBlock(
            in_channels=128, out_channels=256, kernel_size=5, downsample=True
        )
        self.res_block3 = ResidualBlock(
            in_channels=256, out_channels=512, kernel_size=7, downsample=True
        )

        # Transition separable convolution
        self.sep_conv_1024 = SeparableConv2d(
            in_channels=512, out_channels=1024, kernel_size=3
        )
        self.sep_conv_gelu = nn.GELU()

        # Deep Broad block
        self.db_block = DeepBroadBlock(channels=1024, dropout_rate=0.15)

        # Modified CBAM attention
        self.cbam = ModifiedCBAM(channels=1024, reduction=16)

        # Binary classification head
        self.head_bn = nn.BatchNorm2d(1024)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(1024, 100),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(100, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.gelu1(self.conv1(x))
        out = self.gelu2(self.conv2(out))
        out = self.bn_init(out)
        out = self.pool_gelu(self.maxpool_init(out))

        out = self.res_block1(out)
        out = self.res_block2(out)
        out = self.res_block3(out)

        out = self.sep_conv_1024(out)
        out = self.sep_conv_gelu(out)

        out = self.db_block(out)

        out = self.cbam(out)

        out = self.head_bn(out)
        out = self.gap(out)
        out = torch.flatten(out, 1)
        return self.head(out)


from pathlib import Path

def load_adbnet_checkpoint(checkpoint_path: str, device: str = "cpu"):
    """Create ADBNet and load the model weights from the saved training checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_absolute():
        resolved = Path(__file__).resolve().parent / ckpt_path
        if resolved.exists():
            checkpoint_path = str(resolved)

    model = ADBNet(num_classes=2, dropout_rate=0.40).to(device)

    # This checkpoint is the user's own training output and stores weights under
    # the 'model_state_dict' key, alongside optimizer state and metrics.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, checkpoint
