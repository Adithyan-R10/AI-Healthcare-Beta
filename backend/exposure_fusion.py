
import math
from typing import Optional, Union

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


class ExposureFusionEnhancement:
    def __init__(
        self,
        a: float = -0.3293,
        b: float = 1.1258,
        sigma: float = 5.0,
        mu: float = 1.0,
        k: Optional[float] = 2.2,
        strength: float = 1.2,
        enhance_contrast: bool = True,
    ):
        self.a, self.b, self.sigma, self.mu = a, b, sigma, mu
        self.k = k
        self.strength = strength
        self.enhance_contrast = enhance_contrast

    def _estimate_illumination(self, img_np: np.ndarray) -> np.ndarray:
        L = np.max(img_np, axis=2)

        try:
            import cv2
            smoothed = cv2.GaussianBlur(
                L, (0, 0), sigmaX=self.sigma, sigmaY=self.sigma
            )
        except ImportError:
            ksize = int(2 * math.ceil(2 * self.sigma) + 1)
            x = np.arange(ksize) - (ksize - 1) / 2.0
            kernel = np.exp(-0.5 * (x / self.sigma) ** 2)
            kernel /= kernel.sum()

            smoothed_h = np.apply_along_axis(
                lambda row: np.convolve(row, kernel, mode="same"),
                axis=1,
                arr=L,
            )
            smoothed = np.apply_along_axis(
                lambda col: np.convolve(col, kernel, mode="same"),
                axis=0,
                arr=smoothed_h,
            )

        return np.clip(smoothed, 1e-4, 1.0)

    def _camera_response_model(self, I: np.ndarray, k: float) -> np.ndarray:
        ka = k ** self.a
        beta = math.exp(self.b * (1.0 - ka))
        I_safe = np.clip(I, 1e-6, 1.0)
        return np.clip(beta * np.power(I_safe, ka), 0.0, 1.0)

    def _calculate_exposure_ratio(self, T: np.ndarray) -> float:
        if self.k is not None:
            return float(self.k)

        tissue_mask = T < 0.75
        target_t = (
            float(np.mean(T[tissue_mask]))
            if np.sum(tissue_mask) > 100
            else float(np.percentile(T, 40))
        )
        k = ((0.5 / max(target_t, 0.05)) ** 0.5) * self.strength
        return float(np.clip(k, 1.8, 3.5))

    def enhance(self, img: Union[Image.Image, np.ndarray]) -> Image.Image:
        if isinstance(img, Image.Image):
            img_np = np.asarray(
                img.convert("RGB"), dtype=np.float32
            ) / 255.0
        else:
            img_np = img.astype(np.float32)
            if img_np.max() > 1.0:
                img_np /= 255.0

        T = self._estimate_illumination(img_np)
        k = self._calculate_exposure_ratio(T)
        I_exposed = self._camera_response_model(img_np, k)

        W = np.expand_dims(np.power(T, self.mu), axis=2)
        enh_weight = (
            np.clip((1.0 - W) * self.strength, 0.0, 1.0)
            if self.strength != 1.0
            else (1.0 - W)
        )
        orig_weight = 1.0 - enh_weight

        E = orig_weight * img_np + enh_weight * I_exposed

        if self.enhance_contrast:
            p_low, p_high = np.percentile(E, 2), np.percentile(E, 98)
            if p_high > p_low + 1e-4:
                stretched = np.clip(
                    (E - p_low) / (p_high - p_low), 0.0, 1.0
                )
                E = 0.7 * stretched + 0.3 * E

        result = np.round(
            np.clip(E, 0.0, 1.0) * 255.0
        ).astype(np.uint8)

        return Image.fromarray(result)

    def __call__(self, img: Image.Image) -> Image.Image:
        return self.enhance(img)


def get_inference_transform(
    image_size: int = 128,
    use_exposure_fusion: bool = True,
):
    transform_list = []

    if use_exposure_fusion:
        transform_list.append(ExposureFusionEnhancement())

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
