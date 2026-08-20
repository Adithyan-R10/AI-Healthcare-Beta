from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tensorflow import keras
import joblib
import numpy as np

from sklearn.datasets import load_breast_cancer
from lime.lime_tabular import LimeTabularExplainer
import shap


app = FastAPI()


# =========================================================
# Load trained model and scaler
# =========================================================

model = keras.models.load_model("breast_cancer_model.keras")
scaler = joblib.load("scaler.pkl")

print("Model Loaded!")
print("Scaler Loaded!")


# =========================================================
# Load dataset
# =========================================================

data = load_breast_cancer()

X = data.data
feature_names = data.feature_names


# =========================================================
# Create LIME explainer
# =========================================================

lime_explainer = LimeTabularExplainer(
    X,
    feature_names=feature_names,
    class_names=["Malignant", "Benign"],
    mode="classification",
    random_state=42
)

print("LIME Explainer Loaded!")


# =========================================================
# Create SHAP explainer
# =========================================================

background_data = scaler.transform(X[:100])

print("Background data shape:", background_data.shape)

shap_explainer = shap.Explainer(
    model.predict,
    background_data
)

print("SHAP Explainer Loaded!")


# =========================================================
# LIME prediction function
# =========================================================

def predict_proba_for_lime(x):

    x_scaled = scaler.transform(x)

    predictions = model.predict(
        x_scaled,
        verbose=0
    )

    # Model output = probability of Benign
    probability_benign = predictions[:, 0]

    # Probability of Malignant
    probability_malignant = 1 - probability_benign

    # LIME expects:
    # column 0 = probability of Malignant
    # column 1 = probability of Benign

    return np.column_stack([
        probability_malignant,
        probability_benign
    ])


# =========================================================
# Request body
# =========================================================

class PatientData(BaseModel):
    features: list[float]


# =========================================================
# Home endpoint
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Breast Cancer Prediction API is Running!"
    }


# =========================================================
# Prediction endpoint
# =========================================================

@app.post("/predict")
def predict(patient: PatientData):

    # -----------------------------------------------------
    # Check that exactly 30 features were provided
    # -----------------------------------------------------

    if len(patient.features) != 30:

        raise HTTPException(
            status_code=400,
            detail=f"Expected 30 features, but received {len(patient.features)}"
        )


    # -----------------------------------------------------
    # Convert input to NumPy array
    # -----------------------------------------------------

    new_patient = np.array([patient.features])


    # -----------------------------------------------------
    # Scale input using the same scaler used during training
    # -----------------------------------------------------

    new_patient_scaled = scaler.transform(new_patient)


    # =====================================================
    # ANN prediction
    # =====================================================

    prediction = model.predict(
        new_patient_scaled,
        verbose=0
    )

    # Model output = probability of Benign
    probability_benign = float(prediction[0][0])

    # Probability of Malignant
    probability_malignant = 1 - probability_benign


    # -----------------------------------------------------
    # Classification
    # -----------------------------------------------------

    predicted_class = 1 if probability_benign >= 0.5 else 0

    if predicted_class == 1:
        result = "Benign"
    else:
        result = "Malignant"


    # =====================================================
    # LIME explanation
    # =====================================================

    explanation = lime_explainer.explain_instance(
        new_patient[0],
        predict_proba_for_lime,
        num_features=10
    )

    lime_explanation = []


    for feature, contribution in explanation.as_list():

        direction = (
            "towards_benign"
            if contribution > 0
            else "towards_malignant"
        )

        lime_explanation.append({
            "feature": feature,
            "contribution": float(contribution),
            "direction": direction
        })


    # =====================================================
    # SHAP explanation
    # =====================================================

    shap_values = shap_explainer(
        new_patient_scaled
    )

    shap_values_patient = np.squeeze(
        shap_values.values
    )


    # -----------------------------------------------------
    # Get indices of the 10 most important features
    # -----------------------------------------------------

    top_indices = np.argsort(
        np.abs(shap_values_patient)
    )[-10:][::-1]


    # -----------------------------------------------------
    # Create fresh SHAP explanation list
    # -----------------------------------------------------

    shap_explanation = []


    for index in top_indices:

        feature = feature_names[index]

        contribution = float(
            shap_values_patient[index]
        )

        if contribution > 0:
            direction = "towards_benign"
        else:
            direction = "towards_malignant"


        shap_explanation.append({
            "feature": feature,
            "contribution": contribution,
            "direction": direction
        })


    # =====================================================
    # Final response
    # =====================================================

    return {
        "prediction": result,
        "probability_of_benign": probability_benign,
        "probability_of_malignant": probability_malignant,
        "lime_explanation": lime_explanation,
        "shap_explanation": shap_explanation
    }