"""
evaluate_gradcam.py
Quantitative & Qualitative Evaluation of Grad-CAM, LayerCAM, and Grad-CAM++
for Hybrid EffNetV2-ViT BreaKHis Breast Cancer Histopathology Classifier.

Evaluates:
1. Representative BreaKHis specimens across all 4 magnifications (40X, 100X, 200X, 400X)
2. Candidate layers: backbone[-1] vs backbone[-2]
3. Methods: Grad-CAM, LayerCAM, and Grad-CAM++
4. Objective evaluation metrics:
   - Deletion Test AUC (Faithfulness: drop in target probability as top salient pixels are removed)
   - Insertion Test AUC (Faithfulness: rise in target probability as top salient pixels are revealed)
   - Adebayo Model Parameter Randomization Sanity Check (Pearson correlation)
   - Class Sensitivity Contrast (Correlation between Malignant and Benign CAMs)
   - Saliency dispersion statistics (std, active area ratio)
"""

import copy
import csv
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from cnn_model import load_effnetv2_vit_checkpoint
from preprocessing import get_effnetv2_vit_transform
from gradcam import EffNetV2ViTCAMExplainer


OUTPUT_DIR = Path(__file__).resolve().parent / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = OUTPUT_DIR / "sample_overlays"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


BREAKHIS_ROOT = Path(
    r"C:\Users\dell\Desktop\AI Healthcare data\CNN\BreaKHis_v1\BreaKHis_v1\histology_slides\breast"
)
TEST_FOLDER = Path(r"C:\Users\dell\Desktop\AI Healthcare data\CNN\Test")

REPRESENTATIVE_SAMPLES = [
    {
        "category": "Malignant 40X",
        "true_label": "Malignant",
        "mag": "40X",
        "path": str(TEST_FOLDER / "test_patient_SOB_M_MC-14-18842_malignant_SOB_M_MC-14-18842-40-010.png"),
    },
    {
        "category": "Malignant 100X",
        "true_label": "Malignant",
        "mag": "100X",
        "path": str(BREAKHIS_ROOT / "malignant" / "SOB" / "mucinous_carcinoma" / "SOB_M_MC_14-13413" / "100X" / "SOB_M_MC-14-13413-100-006.png"),
    },
    {
        "category": "Malignant 200X",
        "true_label": "Malignant",
        "mag": "200X",
        "path": str(BREAKHIS_ROOT / "malignant" / "SOB" / "ductal_carcinoma" / "SOB_M_DC_14-11951" / "200X" / "SOB_M_DC-14-11951-200-011.png"),
    },
    {
        "category": "Malignant 400X",
        "true_label": "Malignant",
        "mag": "400X",
        "path": str(TEST_FOLDER / "SOB_M_MC-14-10147-400-005_malligant.png"),
    },
    {
        "category": "Benign 40X",
        "true_label": "Benign",
        "mag": "40X",
        "path": str(TEST_FOLDER / "SOB_B_A-14-22549AB-40-002-benign.png"),
    },
    {
        "category": "Benign 100X",
        "true_label": "Benign",
        "mag": "100X",
        "path": str(TEST_FOLDER / "test_patient_SOB_B_TA-14-16184_benign_SOB_B_TA-14-16184-100-023.png"),
    },
    {
        "category": "Benign 200X",
        "true_label": "Benign",
        "mag": "200X",
        "path": str(BREAKHIS_ROOT / "benign" / "SOB" / "fibroadenoma" / "SOB_B_F_14-21998CD" / "200X" / "SOB_B_F-14-21998CD-200-004.png"),
    },
    {
        "category": "Benign 400X",
        "true_label": "Benign",
        "mag": "400X",
        "path": str(TEST_FOLDER / "test_patient_SOB_B_F-14-21998CD_benign_SOB_B_F-14-21998CD-400-028.png"),
    },
    {
        "category": "Benign PT 40X",
        "true_label": "Benign",
        "mag": "40X",
        "path": str(BREAKHIS_ROOT / "benign" / "SOB" / "phyllodes_tumor" / "SOB_B_PT_14-21998AB" / "40X" / "SOB_B_PT-14-21998AB-40-034.png"),
    },
    {
        "category": "Benign TA 100X",
        "true_label": "Benign",
        "mag": "100X",
        "path": str(BREAKHIS_ROOT / "benign" / "SOB" / "tubular_adenoma" / "SOB_B_TA_14-13200" / "100X" / "SOB_B_TA-14-13200-100-005.png"),
    },
    {
        "category": "Benign F 400X",
        "true_label": "Benign",
        "mag": "400X",
        "path": str(BREAKHIS_ROOT / "benign" / "SOB" / "fibroadenoma" / "SOB_B_F_14-25197" / "400X" / "SOB_B_F-14-25197-400-058.png"),
    },
    {
        "category": "Malignant DC 40X",
        "true_label": "Malignant",
        "mag": "40X",
        "path": str(BREAKHIS_ROOT / "malignant" / "SOB" / "ductal_carcinoma" / "SOB_M_DC_14-3909" / "40X" / "SOB_M_DC-14-3909-40-005.png"),
    },
    {
        "category": "Malignant LC 100X",
        "true_label": "Malignant",
        "mag": "100X",
        "path": str(BREAKHIS_ROOT / "malignant" / "SOB" / "lobular_carcinoma" / "SOB_M_LC_14-15570" / "100X" / "SOB_M_LC-14-15570-100-006.png"),
    },
    {
        "category": "Malignant DC 200X",
        "true_label": "Malignant",
        "mag": "200X",
        "path": str(BREAKHIS_ROOT / "malignant" / "SOB" / "ductal_carcinoma" / "SOB_M_DC_14-12312" / "200X" / "SOB_M_DC-14-12312-200-021.png"),
    },
]


def run_deletion_insertion_test(
    model: nn.Module,
    tensor: torch.Tensor,
    cam_raw: np.ndarray,
    target_class: int,
    num_steps: int = 5,
) -> Tuple[float, float]:
    """
    Measures explanation faithfulness via perturbation:
    1. Deletion test: progressively zero out highest-saliency pixels (lower AUC is better).
    2. Insertion test: progressively reveal highest-saliency pixels onto blurred image (higher AUC is better).
    """
    h, w = cam_raw.shape
    total_pixels = h * w
    sorted_idx = np.argsort(cam_raw.flatten())[::-1].copy()
    step_size = total_pixels // num_steps

    with torch.no_grad():
        base_prob = float(torch.softmax(model(tensor), dim=1)[0, target_class].item())

    # Deletion curve
    del_probs = [base_prob]
    del_flat = tensor.clone().view(1, 3, total_pixels)
    for step in range(1, num_steps + 1):
        idx_slice = torch.from_numpy(sorted_idx[: step * step_size]).long()
        del_flat[0, :, idx_slice] = 0.0
        with torch.no_grad():
            p_step = float(
                torch.softmax(model(del_flat.view_as(tensor)), dim=1)[0, target_class].item()
            )
        del_probs.append(p_step)
    deletion_auc = float(np.mean(del_probs))

    # Insertion curve (starting from a blurred image baseline)
    ins_base = cv2.GaussianBlur(tensor[0].permute(1, 2, 0).cpu().numpy(), (15, 15), 0)
    ins_tensor = torch.from_numpy(ins_base).permute(2, 0, 1).unsqueeze(0).to(tensor.device).float()
    with torch.no_grad():
        ins_start_prob = float(torch.softmax(model(ins_tensor), dim=1)[0, target_class].item())
    ins_probs = [ins_start_prob]

    orig_flat = tensor.view(1, 3, total_pixels)
    for step in range(1, num_steps + 1):
        idx_slice = torch.from_numpy(sorted_idx[: step * step_size]).long()
        curr_flat = ins_tensor.clone().view(1, 3, total_pixels)
        curr_flat[0, :, idx_slice] = orig_flat[0, :, idx_slice]
        with torch.no_grad():
            p_step = float(
                torch.softmax(model(curr_flat.view_as(tensor)), dim=1)[0, target_class].item()
            )
        ins_probs.append(p_step)
    insertion_auc = float(np.mean(ins_probs))

    return round(deletion_auc, 4), round(insertion_auc, 4)


def compute_adebayo_correlation(
    model: nn.Module,
    tensor: torch.Tensor,
    target_class: int,
    trained_cam: np.ndarray,
) -> float:
    """
    Adebayo Model Parameter Randomization Check:
    Randomizes the EffNetV2-ViT classification head weights (head[0], head[3])
    and measures Pearson correlation against the trained model's Grad-CAM map.
    """
    rand_model = copy.deepcopy(model)
    torch.nn.init.normal_(rand_model.head[0].weight)
    torch.nn.init.normal_(rand_model.head[3].weight)
    rand_explainer = EffNetV2ViTCAMExplainer(rand_model, default_layer_name="backbone[-1]")

    orig_img_dummy = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    rand_res = rand_explainer.generate_explanation(
        tensor,
        orig_img_dummy,
        target_layer_name="backbone[-1]",
        method="gradcam",
        target_class=target_class,
    )
    if not rand_res["success"]:
        return 0.0

    rand_cam = rand_res["cam_raw"]
    corr = np.corrcoef(trained_cam.flatten(), rand_cam.flatten())[0, 1]
    return float(corr) if np.isfinite(corr) else 0.0


def _make_overlay(base_rgb: np.ndarray, cam_arr: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if cam_arr is None:
        return base_rgb
    h_c = cv2.applyColorMap(np.uint8(cam_arr * 255), cv2.COLORMAP_JET)
    h_rgb = cv2.cvtColor(h_c, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base_rgb, 1.0 - alpha, h_rgb, alpha, 0)


def main():
    print("=" * 80)
    print("EffNetV2-ViT Grad-CAM / LayerCAM Evaluation Suite (BreaKHis Histopathology)")
    print("=" * 80)

    device = torch.device("cpu")
    ckpt_path = Path(__file__).resolve().parent / "effnetv2_vit_binary_best.pth"
    print(f"[*] Loading EffNetV2-ViT model from: {ckpt_path}")
    model, ckpt_meta = load_effnetv2_vit_checkpoint(str(ckpt_path), device=str(device))
    model.eval()
    print(f"[*] Loaded checkpoint ({ckpt_meta.get('num_keys', 'N/A')} tensors).")

    transform = get_effnetv2_vit_transform(image_size=224, use_clahe=True)
    explainer = EffNetV2ViTCAMExplainer(model, default_layer_name="backbone[-1]")

    metrics_list = []
    comparison_cards = []

    print(f"[*] Commencing evaluation across {len(REPRESENTATIVE_SAMPLES)} selected test specimens...\n")

    for idx, sample in enumerate(REPRESENTATIVE_SAMPLES, 1):
        p = Path(sample["path"])
        if not p.exists():
            print(f"[!] Warning: File not found: {p}")
            continue

        fname = p.name
        mag = sample["mag"]
        category = sample["category"]
        true_label = sample["true_label"]

        pil_img = Image.open(p).convert("RGB")
        tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(logits.argmax(dim=1).item())
            pred_label = "Malignant" if pred_idx == 1 else "Benign"
            conf = float(probs[pred_idx].item())
            p_ben = float(probs[0].item())
            p_mal = float(probs[1].item())

        is_correct = pred_label == true_label

        exp_last_gradcam = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-1]", method="gradcam", target_class="predicted"
        )
        exp_last_layercam = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-1]", method="layercam", target_class="predicted"
        )
        exp_last_gradcampp = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-1]", method="gradcampp", target_class="predicted"
        )
        exp_prev_gradcam = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-2]", method="gradcam", target_class="predicted"
        )

        # Class discrimination (Malignant vs Benign CAMs)
        exp_mal = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-1]", method="gradcam", target_class="malignant"
        )
        exp_ben = explainer.generate_explanation(
            tensor, pil_img, target_layer_name="backbone[-1]", method="gradcam", target_class="benign"
        )
        if exp_mal["success"] and exp_ben["success"]:
            class_corr = float(np.corrcoef(exp_mal["cam_raw"].flatten(), exp_ben["cam_raw"].flatten())[0, 1])
        else:
            class_corr = 0.0

        primary_cam = exp_last_gradcam.get("cam_raw")
        if primary_cam is not None:
            del_auc, ins_auc = run_deletion_insertion_test(
                model, tensor, primary_cam, target_class=pred_idx, num_steps=5
            )
            adebayo_corr = compute_adebayo_correlation(
                model, tensor, target_class=pred_idx, trained_cam=primary_cam
            )
        else:
            del_auc, ins_auc, adebayo_corr = 0.0, 0.0, 0.0

        base_resized = np.array(pil_img.resize((224, 224), Image.Resampling.BILINEAR))

        # Save individual sample overlay
        overlay_img = _make_overlay(base_resized, primary_cam)
        Image.fromarray(overlay_img).save(PLOTS_DIR / f"sample_{idx:02d}_{pred_label.lower()}_{mag}.png")

        comparison_cards.append({
            "base_img": base_resized,
            "last_gradcam": exp_last_gradcam.get("cam_raw"),
            "last_layercam": exp_last_layercam.get("cam_raw"),
            "last_gradcampp": exp_last_gradcampp.get("cam_raw"),
            "prev_gradcam": exp_prev_gradcam.get("cam_raw"),
        })

        stats = exp_last_gradcam.get("cam_stats", {})
        rec = {
            "index": idx,
            "filename": fname,
            "magnification": mag,
            "category": category,
            "model": "EffNetV2-ViT",
            "input_size": "224x224",
            "true_label": true_label,
            "pred_label": pred_label,
            "is_correct": is_correct,
            "confidence": round(conf, 4),
            "prob_benign": round(p_ben, 4),
            "prob_malignant": round(p_mal, 4),
            "gradcam_available": bool(exp_last_gradcam.get("success", False)),
            "backbone_last_gradcam_max": stats.get("max", 0.0),
            "backbone_last_gradcam_std": stats.get("std", 0.0),
            "active_area_fraction": stats.get("active_area_fraction", 0.0),
            "class_discrimination_correlation": round(class_corr, 4),
            "adebayo_sanity_correlation": round(adebayo_corr, 4),
            "deletion_test_auc": del_auc,
            "insertion_test_auc": ins_auc,
        }
        metrics_list.append(rec)

        print(
            f"[{idx:2d}/{len(REPRESENTATIVE_SAMPLES)}] {mag:4s} | True: {true_label:9s} | "
            f"Pred: {pred_label:9s} ({conf * 100:.1f}%) | "
            f"CAM std: {rec['backbone_last_gradcam_std']:.3f} | "
            f"Del AUC: {del_auc:.3f} | Ins AUC: {ins_auc:.3f} | Adebayo r: {adebayo_corr:.3f}"
        )

    if not metrics_list:
        print("[!] No evaluation samples were found on disk. Exiting without writing empty results.")
        return

    # Render Comparison Grid: [Original | backbone[-1] Grad-CAM | backbone[-1] LayerCAM | backbone[-1] Grad-CAM++ | backbone[-2] Grad-CAM]
    print("\n[*] Assembling visual comparison grid image...")
    tile_h, tile_w = 224, 224
    rows = len(comparison_cards)
    cols = 5
    grid_img = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for r_idx, card in enumerate(comparison_cards):
        base = card["base_img"]
        row_tiles = [
            base,
            _make_overlay(base, card["last_gradcam"]),
            _make_overlay(base, card["last_layercam"]),
            _make_overlay(base, card["last_gradcampp"]),
            _make_overlay(base, card["prev_gradcam"]),
        ]
        for c_idx, tile in enumerate(row_tiles):
            grid_img[r_idx * tile_h : (r_idx + 1) * tile_h, c_idx * tile_w : (c_idx + 1) * tile_w] = tile

    grid_path = OUTPUT_DIR / "comparison_grid_evaluation.png"
    Image.fromarray(grid_img).save(grid_path)
    print(f"[*] Visual comparison grid saved to: {grid_path}")

    json_path = OUTPUT_DIR / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(metrics_list, jf, indent=2)

    csv_path = OUTPUT_DIR / "evaluation_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(metrics_list[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_list)

    print(f"[*] Quantitative metrics saved to: {json_path}")
    print(f"[*] Quantitative summary table saved to: {csv_path}")

    correct_count = sum(1 for m in metrics_list if m["is_correct"])
    cam_success_count = sum(1 for m in metrics_list if m["gradcam_available"])
    avg_del = float(np.mean([m["deletion_test_auc"] for m in metrics_list]))
    avg_ins = float(np.mean([m["insertion_test_auc"] for m in metrics_list]))
    avg_adebayo = float(np.mean([abs(m["adebayo_sanity_correlation"]) for m in metrics_list]))

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY (EffNetV2-ViT, 224x224 LAB CLAHE):")
    print(f"  Evaluated specimens       : {len(metrics_list)}")
    print(f"  Correct predictions       : {correct_count}/{len(metrics_list)} ({correct_count / len(metrics_list) * 100:.1f}%)")
    print(f"  Grad-CAM success rate     : {cam_success_count}/{len(metrics_list)} ({cam_success_count / len(metrics_list) * 100:.1f}%)")
    print(f"  Average Deletion Test AUC : {avg_del:.4f} (lower is more faithful)")
    print(f"  Average Insertion Test AUC: {avg_ins:.4f} (higher is more faithful)")
    print(f"  Average |Adebayo r|       : {avg_adebayo:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
