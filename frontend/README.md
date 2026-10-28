# OncoExplain — Frontend for Cancer Detection Using Explainable AI

A static HTML/CSS/JavaScript frontend for the Group 14 research project. The frontend does **not** contain trained ML models. It does not fabricate predictions.

## Open in VS Code
1. Extract the ZIP and open the `cancer_xai_frontend` folder in VS Code.
2. Install the **Live Server** VS Code extension.
3. Right-click `index.html` and choose **Open with Live Server**.
4. The site should open at `http://127.0.0.1:5500` (or the port shown by Live Server).
5. Edit `style.css` for design, `index.html` for page structure, `script.js` for API integration.

## Backend connection
Change `API_BASE` near the top of `script.js` if your FastAPI backend uses another URL. Default: `http://127.0.0.1:8000`.

Expected backend routes:

- `GET /health` -> `{"status":"ok"}`
- `POST /predict/tabular` -> JSON request `{"features":[30 numbers in the exact order listed below]}`
- `POST /predict/image` -> multipart/form-data field `file` (PNG or JPEG)

Expected successful tabular response:
```json
{
  "prediction": "Benign",
  "confidence": 0.93,
  "shap": [{"feature":"radius mean", "value":0.14}],
  "lime": [{"feature":"texture mean", "value":-0.08}],
  "rules": ["IF radius mean <= ... THEN ..."]
}
```

Expected successful image response:
```json
{
  "prediction": "Malignant",
  "confidence": 0.88,
  "gradcam_image": "data:image/png;base64,<BASE64_ENCODED_PNG>"
}
```

**Examples above describe API structure, not actual predictions.** Backend must use actual model outputs and actual Grad-CAM overlays. Confidence is a numeric fraction in [0,1] for the predicted class; verify its calibration before interpreting it as a probability.

### Tabular feature order (WDBC / scikit-learn)
All **mean** measurements first, then **standard error (se)**, then **worst** measurements. Each group contains:
`radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension`.

**Important:** This frontend assumes your ANN was trained with all 30 WDBC features in this order. If your ANN uses a selected 15-feature subset or another order, adapt the form and request to match your saved model and scaler. Do not reorder features arbitrarily. The input values must be transformed by the backend with the **same fitted preprocessing/scaler** used during training.

### FastAPI CORS
If using Live Server, allow its origin in FastAPI:
```python
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### Limitations
- ANN and CNN endpoints must be implemented separately in Python; frontend cannot run Python ML models directly.
- SHAP/LIME scores and tree rules are rendered only when returned by the backend.
- Grad-CAM image is displayed only if backend returns a base64 data URI.
- No personal identifiers are collected by the frontend. For real deployment, add privacy, security, authorization and clinical validation safeguards.
- Academic prototype only; not a medical device or diagnostic tool.
