from tensorflow import keras
import joblib
import numpy as np



model = keras.models.load_model("breast_cancer_model.keras")

scaler = joblib.load("scaler.pkl")

print("Model Loaded Successfully!")
print("Scaler Loaded Successfully!")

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

# Scale the input
new_patient_scaled = scaler.transform(new_patient)

# Predict
prediction = model.predict(new_patient_scaled, verbose=0)
probability = prediction[0][0]

print(f"Prediction Probability: {probability:.4f}")

predicted_class = 1 if probability >= 0.5 else 0

if predicted_class == 1:
    print("Prediction: Benign")
else:
    print("Prediction: Malignant")