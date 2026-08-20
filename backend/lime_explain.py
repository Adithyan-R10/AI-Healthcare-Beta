from tensorflow import keras
import joblib
import numpy as np

from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer


# Load model and scaler
model = keras.models.load_model("breast_cancer_model.keras")
scaler = joblib.load("scaler.pkl")


# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target


# Scale the dataset
X_scaled = scaler.transform(X)


# Create LIME explainer
explainer = LimeTabularExplainer(
    X_scaled,
    feature_names=data.feature_names,
    class_names=["Malignant", "Benign"],
    mode="classification"
)


# Sample patient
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


# Scale patient using the SAME scaler
new_patient_scaled = scaler.transform(new_patient)


# Function that LIME will call to get predictions
def predict_probability(input_data):

    probability_benign = model.predict(input_data, verbose=0).flatten()

    probability_malignant = 1 - probability_benign

    return np.column_stack([
        probability_malignant,
        probability_benign
    ])


# Generate explanation
explanation = explainer.explain_instance(
    new_patient_scaled[0],
    predict_probability,
    num_features=10,
    labels=[0] #--> tells lime to explain the malignant class (label 0)
)


# Print explanation
print("\nLIME Explanation for Malignant:")
print("--------------------------------")

for feature, weight in explanation.as_list(label=0):
    print(f"{feature}: {weight:.4f}")