import requests
import json
import sys
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"

print("=" * 60)
print("RUNNING END-TO-END VERIFICATION SUITE")
print("=" * 60)

results = []

def record(test_name, passed, message=""):
    results.append((test_name, passed, message))
    status_str = "PASS" if passed else "FAIL"
    print(f"[{status_str}] {test_name}: {message}")

# 1. Healthcheck / GET /
try:
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    data = r.json()
    assert r.status_code == 200
    assert data["status"] == "ok"
    assert data["tabular_ann"] == "loaded"
    assert data["cnn_image_model"] == "loaded"
    record("1. GET /health", True, f"Status ok, ANN & CNN loaded: {data['message']}")
except Exception as e:
    record("1. GET /health", False, str(e))

# 2. GET / (root)
try:
    r = requests.get(f"{BASE_URL}/", timeout=10)
    data = r.json()
    assert r.status_code == 200
    assert data["status"] == "ok"
    record("2. GET /", True, "Root endpoint returned 200 OK")
except Exception as e:
    record("2. GET /", False, str(e))

# Sample 30 Wisconsin features (Benign sample)
benign_sample = [
    13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766,
    0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023,
    15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259
]

# 3. POST /predict/tabular
try:
    r = requests.post(f"{BASE_URL}/predict/tabular", json={"features": benign_sample}, timeout=30)
    assert r.status_code == 200
    res = r.json()
    assert res["prediction"] in ["Benign", "Malignant"]
    assert "confidence" in res
    assert "lime" in res and len(res["lime"]) > 0
    assert "shap" in res and len(res["shap"]) > 0
    assert "rules" in res and len(res["rules"]) > 0
    record("3. POST /predict/tabular", True,
           f"Pred: {res['prediction']} ({res['confidence']:.2%}), LIME items: {len(res['lime'])}, SHAP items: {len(res['shap'])}, Rules: {len(res['rules'])}")
except Exception as e:
    record("3. POST /predict/tabular", False, str(e))

# 4. POST /predict (alias)
try:
    r = requests.post(f"{BASE_URL}/predict", json={"features": benign_sample}, timeout=30)
    assert r.status_code == 200
    res = r.json()
    assert res["prediction"] == "Benign"
    record("4. POST /predict (alias)", True, "Backwards compatibility verified")
except Exception as e:
    record("4. POST /predict (alias)", False, str(e))

# 5. POST /report/tabular PDF generation
try:
    report_payload = {
        "prediction": "Benign",
        "confidence": 0.985,
        "probability_of_benign": 0.985,
        "probability_of_malignant": 0.015,
        "features": benign_sample,
        "shap_explanation": [{"feature": "mean concave points", "contribution": 0.15, "direction": "towards_benign"}],
        "lime_explanation": [{"feature": "worst radius <= 16.8", "contribution": 0.25, "direction": "towards_benign"}],
        "rules": ["worst perimeter <= 106.0", "worst concave points <= 0.15"]
    }
    r = requests.post(f"{BASE_URL}/report/tabular", json=report_payload, timeout=20)
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF-")
    assert len(r.content) > 1000
    record("5. POST /report/tabular (PDF)", True, f"Generated valid PDF ({len(r.content)} bytes)")
except Exception as e:
    record("5. POST /report/tabular (PDF)", False, str(e))

# Test images
benign_img_path = r"C:\Users\dell\Desktop\AI Healthcare data\CNN\Test\test_patient_SOB_B_F-14-21998CD_benign_SOB_B_F-14-21998CD-400-028.png"
malignant_img_path = r"C:\Users\dell\Desktop\AI Healthcare data\CNN\Test\test_patient_SOB_M_MC-14-10147_malignant_SOB_M_MC-14-10147-400-003.png"

# 6. POST /predict/image (Benign image)
try:
    with open(benign_img_path, "rb") as f:
        r = requests.post(f"{BASE_URL}/predict/image", files={"file": ("benign.png", f, "image/png")}, timeout=30)
    assert r.status_code == 200
    res = r.json()
    assert res["prediction"] in ["Benign", "Malignant"]
    assert "confidence" in res
    assert "gradcam_available" in res
    assert res["gradcam_available"] is True
    assert res["gradcam_image"].startswith("data:image/png;base64,")
    record("6. POST /predict/image (Benign)", True,
           f"Pred: {res['prediction']} ({res['confidence']:.2%}), Grad-CAM Available: {res['gradcam_available']}")
except Exception as e:
    record("6. POST /predict/image (Benign)", False, str(e))

# 7. POST /predict-image (alias)
try:
    with open(benign_img_path, "rb") as f:
        r = requests.post(f"{BASE_URL}/predict-image", files={"file": ("benign.png", f, "image/png")}, timeout=30)
    assert r.status_code == 200
    record("7. POST /predict-image (alias)", True, "Backwards compatibility verified")
except Exception as e:
    record("7. POST /predict-image (alias)", False, str(e))

# 8. POST /predict/image (Malignant image)
try:
    with open(malignant_img_path, "rb") as f:
        r = requests.post(f"{BASE_URL}/predict/image", files={"file": ("malignant.png", f, "image/png")}, timeout=30)
    assert r.status_code == 200
    res = r.json()
    assert res["prediction"] == "Malignant"
    assert res["gradcam_available"] is True
    record("8. POST /predict/image (Malignant)", True,
           f"Pred: {res['prediction']} ({res['confidence']:.2%}), Grad-CAM Available: {res['gradcam_available']}")
except Exception as e:
    record("8. POST /predict/image (Malignant)", False, str(e))

# 9. POST /report/image (PDF)
try:
    with open(benign_img_path, "rb") as f:
        r = requests.post(f"{BASE_URL}/report/image", files={"file": ("benign.png", f, "image/png")}, timeout=30)
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF-")
    assert len(r.content) > 1000
    record("9. POST /report/image (PDF)", True, f"Generated valid image report PDF ({len(r.content)} bytes)")
except Exception as e:
    record("9. POST /report/image (PDF)", False, str(e))

# 10. Invalid upload handling (Text file rejected)
try:
    r = requests.post(f"{BASE_URL}/predict/image", files={"file": ("test.txt", b"not an image", "text/plain")}, timeout=10)
    assert r.status_code == 400
    record("10. Invalid file format validation", True, f"Correctly returned HTTP 400: {r.json().get('detail')}")
except Exception as e:
    record("10. Invalid file format validation", False, str(e))

# 11. Static frontend hosted at /app/index.html
try:
    r = requests.get(f"{BASE_URL}/app/index.html", timeout=10)
    assert r.status_code == 200
    assert "<title>OncoExplain" in r.text
    record("11. Static Frontend at /app/index.html", True, f"Served index.html successfully ({len(r.text)} chars)")
except Exception as e:
    record("11. Static Frontend at /app/index.html", False, str(e))

print("=" * 60)
passed_count = sum(1 for _, p, _ in results if p)
print(f"SUMMARY: {passed_count}/{len(results)} TESTS PASSED")
print("=" * 60)
