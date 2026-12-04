"""
main.py
FastAPI Backend for OncoExplain: Explainable Breast Cancer Detection.
Multimodal support:
1. Tabular ANN classification (30 WDBC features) + LIME, SHAP, and Decision Tree surrogate rules.
2. Breast histopathology image classification (Hybrid EffNetV2-ViT) + Grad-CAM explanation.
3. PDF report generation for both pipelines.
"""

from pathlib import Path
import io
import base64
import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from tensorflow import keras
import joblib

from sklearn.datasets import load_breast_cancer
from lime.lime_tabular import LimeTabularExplainer
import shap

from report_generator import generate_tabular_pdf, generate_image_pdf


# =========================================================
# Application setup & Base directory resolution
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(
    title="OncoExplain Multimodal Medical AI API",
    description="Multimodal Explainable AI for Breast Cancer Detection (Tabular ANN & Histopathology CNN)",
    version="2.1.0",
)

# Enable CORS for local development (Live Server port 5500, Vite port 5173, Next.js port 3000, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional static mount for standalone frontend access via FastAPI
if FRONTEND_DIR.exists() and (FRONTEND_DIR / "index.html").exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


# =========================================================
# 1. Load Tabular ANN Model, Scaler, and Surrogate Decision Tree
# =========================================================

MODEL_PATH = BASE_DIR / "breast_cancer_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
TREE_PATH = BASE_DIR / "decision_tree.pkl"

try:
    ann_model = keras.models.load_model(str(MODEL_PATH))
    scaler = joblib.load(str(SCALER_PATH))
    decision_tree = joblib.load(str(TREE_PATH))
    print("[*] Tabular ANN Model loaded successfully.")
    print("[*] StandardScaler loaded successfully.")
    print("[*] Decision Tree surrogate loaded successfully.")
except Exception as e:
    raise RuntimeError(f"Critical error loading tabular models: {e}")


# =========================================================
# 2. Load Dataset & Pre-build Explainers (LIME & Fast SHAP)
# =========================================================

data = load_breast_cancer()
X_raw = data.data
feature_names = list(data.feature_names)

# LIME Explainer (operates on unscaled raw feature space with a scaled predictor)
lime_explainer = LimeTabularExplainer(
    X_raw,
    feature_names=feature_names,
    class_names=["Malignant", "Benign"],
    mode="classification",
    random_state=42,
)

def fast_ann_predict_raw(x_raw):
    """Prediction function for LIME: scales inputs and computes probabilities."""
    x_scaled = scaler.transform(x_raw)
    preds = ann_model(x_scaled, training=False).numpy()
    p_benign = preds[:, 0]
    p_malignant = 1.0 - p_benign
    return np.column_stack([p_malignant, p_benign])

# Fast SHAP Explainer (operates in scaled feature space using direct model call)
def fast_ann_predict_scaled(x_scaled):
    return ann_model(x_scaled, training=False).numpy().flatten()

X_scaled_bg = scaler.transform(X_raw[:100])
shap_bg_sample = shap.sample(X_scaled_bg, 25, random_state=42)
shap_explainer = shap.KernelExplainer(fast_ann_predict_scaled, shap_bg_sample)
print("[*] LIME and Fast SHAP explainers initialized successfully.")


# =========================================================
# 3. Load Histopathology Image Model (EffNetV2-ViT Hybrid)
# =========================================================

CNN_CHECKPOINT_PATH = BASE_DIR / "effnetv2_vit_binary_best.pth"
CNN_DEVICE = torch.device("cpu")
cnn_model = None
cnn_transform = None
cnn_load_error = None

try:
    from cnn_model import load_effnetv2_vit_checkpoint
    from exposure_fusion import get_effnetv2_vit_transform

    if CNN_CHECKPOINT_PATH.exists():
        cnn_model, cnn_checkpoint = load_effnetv2_vit_checkpoint(
            str(CNN_CHECKPOINT_PATH), device=str(CNN_DEVICE)
        )
        cnn_model.eval()
        cnn_transform = get_effnetv2_vit_transform(image_size=224, use_clahe=True)
        print(f"[*] EffNetV2-ViT image model loaded successfully ({cnn_checkpoint.get('num_keys', 'N/A')} tensors).")
    else:
        cnn_load_error = f"Checkpoint file not found at {CNN_CHECKPOINT_PATH}"
        print(f"[!] WARNING: {cnn_load_error}. Tabular endpoints remain operational.")
except Exception as exc:
    cnn_model = None
    cnn_transform = None
    cnn_load_error = str(exc)
    print(f"[!] WARNING: EffNetV2-ViT could not be loaded: {exc}. Tabular endpoints remain operational.")


# =========================================================
# Request / Response Schemas
# =========================================================

class PatientData(BaseModel):
    features: list[float] = Field(
        ...,
        description="30 numerical cell nucleus measurements in Wisconsin Diagnostic order."
    )


class TabularReportRequest(BaseModel):
    prediction: str
    confidence: float
    probability_of_benign: float
    probability_of_malignant: float
    features: list[float]
    shap_explanation: Optional[list] = Field(default_factory=list)
    lime_explanation: Optional[list] = Field(default_factory=list)
    rules: Optional[list] = Field(default_factory=list)


# =========================================================
# Core Logic: Tabular Prediction & Explainability
# =========================================================

def extract_decision_tree_path(tree, patient_unscaled, names):
    """Extract human-interpretable IF-THEN conditions traversed by the sample."""
    tree_struct = tree.tree_
    node_indicator = tree.decision_path(patient_unscaled)
    leaf_id = tree.apply(patient_unscaled)[0]
    node_indices = node_indicator.indices[
        node_indicator.indptr[0]: node_indicator.indptr[1]
    ]

    conditions = []
    for node_id in node_indices:
        if node_id == leaf_id:
            continue
        feat_idx = tree_struct.feature[node_id]
        thresh = tree_struct.threshold[node_id]
        val = patient_unscaled[0][feat_idx]
        op = "<=" if val <= thresh else ">"
        conditions.append(f"{names[feat_idx]} {op} {thresh:.4f}")

    leaf_pred_idx = int(np.argmax(tree_struct.value[leaf_id][0]))
    leaf_pred = "Benign" if leaf_pred_idx == 1 else "Malignant"
    return conditions, leaf_pred


def predict_tabular_internal(features: list[float]):
    if len(features) != 30:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 30 Wisconsin Diagnostic clinical features, received {len(features)}."
        )

    patient_arr = np.array([features], dtype=np.float32)
    patient_scaled = scaler.transform(patient_arr)

    # 1. ANN Inference
    raw_pred = ann_model(patient_scaled, training=False).numpy()
    p_benign = float(raw_pred[0][0])
    p_malignant = float(1.0 - p_benign)

    if p_benign >= 0.5:
        predicted_class = "Benign"
        confidence = p_benign
    else:
        predicted_class = "Malignant"
        confidence = p_malignant

    # 2. Surrogate Decision Tree Prediction & Path
    tree_rules, tree_pred = extract_decision_tree_path(decision_tree, patient_arr, feature_names)

    # 3. LIME Local Explanation
    lime_exp = lime_explainer.explain_instance(
        patient_arr[0],
        fast_ann_predict_raw,
        num_features=10,
    )
    lime_list = []
    for feat_desc, weight in lime_exp.as_list():
        w_val = float(weight)
        direction = "towards_benign" if w_val > 0 else "towards_malignant"
        lime_list.append({
            "feature": feat_desc,
            "contribution": round(w_val, 4),
            "value": round(w_val, 4),
            "direction": direction,
        })

    # 4. Fast SHAP Attributions (L1-regularized top features)
    try:
        shap_vals = shap_explainer.shap_values(patient_scaled, nsamples=60, l1_reg="num_features(10)")
        shap_arr = np.squeeze(shap_vals)
        top_shap_idx = np.argsort(np.abs(shap_arr))[-10:][::-1]
        shap_list = []
        for idx in top_shap_idx:
            c_val = float(shap_arr[idx])
            direction = "towards_benign" if c_val > 0 else "towards_malignant"
            shap_list.append({
                "feature": feature_names[idx],
                "contribution": round(c_val, 4),
                "value": round(c_val, 4),
                "direction": direction,
            })
    except Exception as exc:
        shap_list = [{"feature": "SHAP calculation note", "contribution": 0.0, "value": 0.0, "direction": str(exc)}]

    # Return unified response schema compatible with both original backend & frontend
    return {
        "prediction": predicted_class,
        "confidence": round(confidence, 4),
        "probability_of_benign": round(p_benign, 4),
        "probability_of_malignant": round(p_malignant, 4),
        "decision_tree_prediction": tree_pred,
        "decision_tree_rule": tree_rules,
        "rules": tree_rules,
        "lime_explanation": lime_list,
        "lime": lime_list,
        "shap_explanation": shap_list,
        "shap": shap_list,
    }


# =========================================================
# Core Logic: CNN Histopathology & Grad-CAM Visualization
# =========================================================

def generate_gradcam(image_tensor: torch.Tensor, original_image: Image.Image):
    """
    Generate a Grad-CAM explanation targeting the final convolutional stage of
    the EfficientNetV2-S backbone 'cnn_model.backbone[-1]' (1280 channels, 7x7 spatial resolution).
    """
    activations = {}
    gradients = {}

    def forward_hook(module, inp, output):
        activations["val"] = output
        output.register_hook(lambda grad: gradients.__setitem__("val", grad))

    target_layer = cnn_model.backbone[-1]
    hook = target_layer.register_forward_hook(forward_hook)

    try:
        cnn_model.zero_grad(set_to_none=True)
        logits = cnn_model(image_tensor)
        predicted_class = int(torch.argmax(logits, dim=1).item())

        score = logits[0, predicted_class]
        score.backward()
    finally:
        hook.remove()
        cnn_model.zero_grad(set_to_none=True)

    feature_maps = activations.get("val")
    grads = gradients.get("val")

    if feature_maps is None or grads is None:
        return (
            logits.detach(),
            None,
            None,
            predicted_class,
            False,
            "Could not capture activations or gradients from the target convolutional layer."
        )

    feature_maps = feature_maps[0].detach()  # [1280, 7, 7]
    grads = grads[0].detach()                # [1280, 7, 7]

    # Global Average Pooling of gradients to compute channel importance weights
    weights = grads.mean(dim=(1, 2), keepdim=True)  # [1280, 1, 1]
    cam = torch.sum(weights * feature_maps, dim=0)  # [7, 7]
    cam = F.relu(cam)
    cam_min = cam.min().item()
    cam = cam - cam_min
    cam_max = cam.max().item()

    if cam_max <= 1e-8 or not np.isfinite(cam_max):
        status_msg = (
            "Grad-CAM could not be generated for this image because target layer gradients "
            "did not produce non-zero spatial activation."
        )
        return (
            logits.detach(),
            None,
            None,
            predicted_class,
            False,
            status_msg
        )

    # Normalize CAM to [0, 1]
    cam_normalized = cam / cam_max
    cam_resized = F.interpolate(
        cam_normalized.unsqueeze(0).unsqueeze(0),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )[0, 0].cpu().numpy()

    # Colorize heatmap with JET colormap and blend with resized original image
    heatmap_uint8 = np.uint8(cam_resized * 255)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    base_image = np.array(original_image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    overlay = cv2.addWeighted(base_image, 0.55, heatmap_rgb, 0.45, 0)

    # Encode as Base64 PNG
    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="PNG")
    raw_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    data_uri = f"data:image/png;base64,{raw_b64}"

    success_msg = "Grad-CAM saliency map successfully generated using target layer backbone[-1]."
    return logits.detach(), data_uri, raw_b64, predicted_class, True, success_msg


def process_image_bytes(contents: bytes, filename: str):
    if cnn_model is None or cnn_transform is None:
        raise HTTPException(
            status_code=503,
            detail=f"CNN image model is unavailable: {cnn_load_error or 'Weights not loaded'}."
        )

    allowed_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    fname = (filename or "").lower()
    if not fname.endswith(allowed_exts):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Upload a PNG, JPG, JPEG, BMP, or TIFF file."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")

    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid or readable image.")

    try:
        img_tensor = cnn_transform(pil_img).unsqueeze(0).to(CNN_DEVICE)
        logits, data_uri, raw_b64, pred_class, cam_avail, cam_status = generate_gradcam(img_tensor, pil_img)

        probs = torch.softmax(logits, dim=1)[0]
        p_benign = float(probs[0].item())
        p_malignant = float(probs[1].item())

        result = "Benign" if pred_class == 0 else "Malignant"
        confidence = p_benign if pred_class == 0 else p_malignant

        return {
            "prediction": result,
            "confidence": round(confidence, 4),
            "probability_of_benign": round(p_benign, 4),
            "probability_of_malignant": round(p_malignant, 4),
            "class_scores_are_calibrated_probabilities": False,
            "model": "EffNetV2-ViT (Hybrid EfficientNetV2-S + Vision Transformer)",
            "input_size": "224x224",
            "gradcam_target_layer": "backbone[-1]",
            "gradcam_available": cam_avail,
            "gradcam_status": cam_status,
            "gradcam_image": data_uri,
            "gradcam_overlay_base64": raw_b64,
            "gradcam_explanation": (
                "Heatmap highlights influential receptive fields contributing to the predicted class. "
                "It is a research saliency map, not a clinical tumor segmentation margin."
            ),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"CNN inference failed: {type(exc).__name__}: {exc}"
        )


async def predict_image_internal(file: UploadFile):
    contents = await file.read(10 * 1024 * 1024 + 1)
    await file.close()
    return process_image_bytes(contents, file.filename or "")


# =========================================================
# API Endpoints
# =========================================================

@app.get("/")
@app.get("/health")
def health():
    """Healthcheck endpoint reporting server and model status."""
    return {
        "status": "ok",
        "message": "OncoExplain Multimodal AI Backend is Running!",
        "tabular_ann": "loaded",
        "cnn_image_model": "loaded" if cnn_model is not None else f"unavailable ({cnn_load_error})",
        "timestamp": datetime.datetime.now().isoformat(),
    }


# Tabular prediction: dual routes for backwards compatibility and frontend integration
@app.post("/predict")
@app.post("/predict/tabular")
def predict_tabular(patient: PatientData):
    return predict_tabular_internal(patient.features)


# Image prediction: dual routes for backwards compatibility and frontend integration
@app.post("/predict-image")
@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    return await predict_image_internal(file)


# =========================================================
# PDF Report Generation Endpoints
# =========================================================

@app.post("/report/tabular")
@app.post("/report/tabular-pdf")
def report_tabular(req: TabularReportRequest):
    """Generate and download a comprehensive clinical AI report for Tabular ANN predictions."""
    try:
        feat_dict = {feature_names[i]: req.features[i] for i in range(min(len(feature_names), len(req.features)))}
        pdf_bytes = generate_tabular_pdf(
            prediction=req.prediction,
            confidence=req.confidence,
            probability_benign=req.probability_of_benign,
            probability_malignant=req.probability_of_malignant,
            feature_dict=feat_dict,
            shap_explanation=req.shap_explanation or [],
            lime_explanation=req.lime_explanation or [],
            rules=req.rules or [],
        )
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=OncoExplain_Tabular_Report.pdf"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate tabular PDF: {exc}")


@app.post("/report/image")
@app.post("/report/image-pdf")
async def report_image(file: UploadFile = File(...)):
    """Generate and download a comprehensive clinical AI report for Image CNN predictions."""
    try:
        contents = await file.read(10 * 1024 * 1024 + 1)
        await file.close()

        # Run CNN inference and Grad-CAM
        pred_res = process_image_bytes(contents, file.filename or "")

        pdf_bytes = generate_image_pdf(
            prediction=pred_res["prediction"],
            confidence=pred_res["confidence"],
            probability_benign=pred_res["probability_of_benign"],
            probability_malignant=pred_res["probability_of_malignant"],
            filename=file.filename or "Specimen",
            original_image_bytes=contents,
            gradcam_data_uri=pred_res.get("gradcam_image"),
            gradcam_available=pred_res.get("gradcam_available", False),
            gradcam_note=pred_res.get("gradcam_status"),
        )
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=OncoExplain_Image_Report.pdf"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate image PDF: {exc}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
