"""
preprocessing.py
Color-preserving CLAHE (LAB color space) preprocessing and inference transforms
matching the EffNetV2-ViT training and evaluation pipeline.
"""

import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms


def apply_clahe_lab(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
) -> np.ndarray:
    """
    Applies CLAHE on the L (Luminance) channel in LAB color space.
    Enhances micro-contrast while preserving H&E (Hematoxylin & Eosin) stain hue.
    """
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l_chan)
    lab_clahe = cv2.merge((l_clahe, a_chan, b_chan))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)


class ClaheLabEnhancement:
    """PIL-compatible LAB-space CLAHE transform matching EffNetV2-ViT training preprocessing."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        img_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        enhanced = apply_clahe_lab(
            img_rgb,
            clip_limit=self.clip_limit,
            tile_grid_size=self.tile_grid_size,
        )
        return Image.fromarray(enhanced)


def get_effnetv2_vit_transform(image_size: int = 224, use_clahe: bool = True):
    """Inference transform matching EffNetV2-ViT training (LAB CLAHE + 224x224 ImageNet norm)."""
    transform_list = []
    if use_clahe:
        transform_list.append(ClaheLabEnhancement(clip_limit=2.0, tile_grid_size=(8, 8)))

    transform_list.extend([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return transforms.Compose(transform_list)
