from tensorflow import keras
import joblib
import numpy as np
import shap

from sklearn.datasets import load_breast_cancer


model = keras.models.load_model("breast_cancer_model.keras")
scaler = joblib.load("scaler.pkl")

print("Model loaded!")
print("Scaler loaded!")


data = load_breast_cancer()

X = data.data
feature_names = data.feature_names

print("Number of features:", len(feature_names))
print("Feature names:")
print(feature_names)


background = X[:100]

background_scaled = scaler.transform(background)

print("Background data shape:", background_scaled.shape)

explainer = shap.KernelExplainer(
    model.predict,
    background_scaled
)

print("SHAP explainer created!")

new_patient = np.array([
    [
        17.99, 10.38, 122.8, 1001.0,
        0.1184, 0.2776, 0.3001, 0.1471,
        0.2419, 0.0787, 1.095, 0.9053,
        8.589, 153.4, 0.006399, 0.04904,
        0.05373, 0.01587, 0.03003, 0.006193,
        25.38, 17.33, 184.6, 2019.0,
        0.1622, 0.6656, 0.7119, 0.2654,
        0.4601, 0.1189
    ]
])

new_patient_scaled = scaler.transform(new_patient)

print("Patient shape:", new_patient_scaled.shape)

shap_values = explainer.shap_values(
    new_patient_scaled,
    nsamples=100
)

print("SHAP values calculated!")

# Get SHAP values for the patient
shap_values_patient = shap_values[0].flatten()

# Get feature importance
feature_importance = list(zip(feature_names, shap_values_patient))

# Sort by absolute SHAP value
feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)

print("\n## SHAP Explanation:")

for feature, value in feature_importance[:10]:
    print(f"{feature}: {value:.4f}")