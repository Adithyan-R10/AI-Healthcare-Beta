"""
gradcam.py
Explainability Module for Hybrid EffNetV2-ViT Histopathology Classifier (BreaKHis).
Supports:
- Standard Grad-CAM (Selvaraju et al., ICCV 2017)
- LayerCAM (Jiang et al., IEEE TIP 2021)
- Grad-CAM++ (Chattopadhyay et al., WACV 2018)
"""

from typing import Tuple, Dict, Any, Optional, Union
import io
import base64
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


class EffNetV2ViTCAMExplainer:
    """
    Explainability engine for Hybrid EfficientNetV2-S + Vision Transformer (EffNetV2-ViT).
    Extracts class-discriminative saliency maps for breast histopathology.
    """

    def __init__(self, model: nn.Module, default_layer_name: str = "backbone[-1]"):
        self.model = model
        self.default_layer_name = default_layer_name

        self.available_layers = {
            "backbone[-1]": self.model.backbone[-1],
            "backbone[-2]": self.model.backbone[-2],
            "backbone[-3]": self.model.backbone[-3],
            "patch_embed": self.model.patch_embed.proj,
        }

    def _get_target_layer(self, layer_name: Optional[str] = None) -> Tuple[str, nn.Module]:
        target_name = (layer_name or self.default_layer_name).lower().strip()
        if target_name not in self.available_layers:
            target_name = self.default_layer_name
        return target_name, self.available_layers[target_name]

    def generate_explanation(
        self,
        image_tensor: torch.Tensor,
        original_image: Image.Image,
        target_layer_name: Optional[str] = None,
        method: str = "gradcam",
        target_class: Union[str, int] = "predicted",
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> Dict[str, Any]:
        """
        Generate visual explanation for a single 224x224 image tensor.
        """
        layer_name, target_layer = self._get_target_layer(target_layer_name)
        method = (method or "gradcam").lower().strip()
        if method not in ("gradcam", "layercam", "gradcampp"):
            method = "gradcam"

        activations = {}
        gradients = {}

        def forward_hook(module, inp, output):
            activations["feat"] = output
            output.register_hook(lambda grad: gradients.__setitem__("grad", grad))

        h_feat = target_layer.register_forward_hook(forward_hook)

        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(image_tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_class = int(logits.argmax(dim=1).item())

            if isinstance(target_class, str):
                tc_str = target_class.lower()
                if tc_str in ("malignant", "1", "mal"):
                    chosen_class = 1
                elif tc_str in ("benign", "0", "ben"):
                    chosen_class = 0
                else:
                    chosen_class = pred_class
            else:
                chosen_class = int(target_class)

            target_score = logits[0, chosen_class]
            target_score.backward()

        finally:
            h_feat.remove()
            self.model.zero_grad(set_to_none=True)

        feat_tensor = activations.get("feat")
        grad_tensor = gradients.get("grad")

        if feat_tensor is None or grad_tensor is None:
            return {
                "success": False,
                "error": "Failed to capture activations or gradients.",
                "prediction": "Malignant" if pred_class == 1 else "Benign",
                "pred_class": pred_class,
                "confidence": float(probs[pred_class].item()),
                "prob_benign": float(probs[0].item()),
                "prob_malignant": float(probs[1].item()),
            }

        A = feat_tensor[0].detach()
        dY = grad_tensor[0].detach()

        if method == "gradcam":
            weights = dY.mean(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * A).sum(dim=0))
        elif method == "layercam":
            weights = F.relu(dY)
            cam = F.relu((weights * A).sum(dim=0))
        else:
            dY_pos = F.relu(dY)
            d2 = dY.pow(2)
            d3 = dY.pow(3)
            denom = 2 * d2 + (A * d3).sum(dim=(1, 2), keepdim=True)
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
            alpha_weights = d2 / denom
            weights = (alpha_weights * dY_pos).sum(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * A).sum(dim=0))

        cam_np = cam.cpu().numpy()
        cam_max = float(cam_np.max())
        cam_min = float(cam_np.min())
        cam_mean = float(cam_np.mean())
        cam_std = float(cam_np.std())

        if cam_max <= 1e-8 or not np.isfinite(cam_max) or cam_std <= 1e-8:
            status_note = (
                f"Saliency map for {layer_name} contains near-zero spatial variance. "
                "The target class features did not activate discriminative receptive fields."
            )
            return {
                "success": False,
                "error": status_note,
                "prediction": "Malignant" if pred_class == 1 else "Benign",
                "pred_class": pred_class,
                "confidence": float(probs[pred_class].item()),
                "prob_benign": float(probs[0].item()),
                "prob_malignant": float(probs[1].item()),
            }

        cam_norm = (cam_np - cam_min) / (cam_max - cam_min + 1e-8)
        cam_resized = cv2.resize(cam_norm, (224, 224), interpolation=cv2.INTER_LINEAR)

        heatmap_uint8 = np.uint8(cam_resized * 255.0)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        base_np = np.array(original_image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
        overlay = cv2.addWeighted(base_np, 1.0 - alpha, heatmap_rgb, alpha, 0)

        buf_overlay = io.BytesIO()
        Image.fromarray(overlay).save(buf_overlay, format="PNG")
        overlay_b64 = base64.b64encode(buf_overlay.getvalue()).decode("utf-8")
        data_uri_overlay = f"data:image/png;base64,{overlay_b64}"

        buf_heatmap = io.BytesIO()
        Image.fromarray(heatmap_rgb).save(buf_heatmap, format="PNG")
        heatmap_b64 = base64.b64encode(buf_heatmap.getvalue()).decode("utf-8")
        data_uri_heatmap = f"data:image/png;base64,{heatmap_b64}"

        buf_base = io.BytesIO()
        Image.fromarray(base_np).save(buf_base, format="PNG")
        base_b64 = base64.b64encode(buf_base.getvalue()).decode("utf-8")
        data_uri_base = f"data:image/png;base64,{base_b64}"

        active_ratio = float(np.mean(cam_resized > 0.5))
        target_class_label = "Malignant" if chosen_class == 1 else "Benign"
        pred_label = "Malignant" if pred_class == 1 else "Benign"

        status_msg = (
            f"Successfully generated {method.upper()} visualization for class '{target_class_label}' "
            f"using target layer '{layer_name}' (grid: {cam_np.shape[0]}x{cam_np.shape[1]})."
        )

        return {
            "success": True,
            "prediction": pred_label,
            "pred_class": pred_class,
            "confidence": float(probs[pred_class].item()),
            "prob_benign": float(probs[0].item()),
            "prob_malignant": float(probs[1].item()),
            "target_class": chosen_class,
            "target_class_label": target_class_label,
            "method": method,
            "target_layer": layer_name,
            "layer_shape": list(A.shape),
            "cam_stats": {
                "min": round(cam_min, 6),
                "max": round(cam_max, 6),
                "mean": round(cam_mean, 6),
                "std": round(cam_std, 6),
                "active_area_fraction": round(active_ratio, 4),
            },
            "status": status_msg,
            "gradcam_image": data_uri_overlay,
            "gradcam_overlay_base64": overlay_b64,
            "heatmap_only_image": data_uri_heatmap,
            "aligned_base_image": data_uri_base,
            "cam_raw": cam_resized,
        }


ADBNetCAMExplainer = EffNetV2ViTCAMExplainer
