import numpy as np
import joblib
from tensorflow import keras


# -----------------------------
# Load trained ANN
# -----------------------------

model = keras.models.load_model("breast_cancer_model.keras")

print("Model loaded!")


# -----------------------------
# Load scaler
# -----------------------------

scaler = joblib.load("scaler.pkl")

print("Scaler loaded!")


# -----------------------------
# Load synthetic data
# -----------------------------

synthetic_X = np.load("synthetic_X.npy")

print("Synthetic data shape:", synthetic_X.shape)


# -----------------------------
# Scale synthetic data
# -----------------------------

synthetic_X_scaled = scaler.transform(synthetic_X)

print("Synthetic data scaled.")


# -----------------------------
# Get ANN predictions
# -----------------------------

probabilities = model.predict(
    synthetic_X_scaled,
    verbose=0
).flatten()


# -----------------------------
# Convert probabilities to classes
# -----------------------------

predicted_classes = (probabilities > 0.5).astype(int)


# -----------------------------
# Display results
# -----------------------------

print("\nFirst 10 ANN predictions:")

for i in range(10):
    print(
        f"Sample {i}: "
        f"Probability = {probabilities[i]:.4f}, "
        f"Class = {predicted_classes[i]}"
    )


# -----------------------------
# Class distribution
# -----------------------------

benign_count = np.sum(predicted_classes == 0)
malignant_count = np.sum(predicted_classes == 1)

print("\nANN predicted class distribution:")
print("Class 0:", benign_count)
print("Class 1:", malignant_count)


# -----------------------------
# Save predictions
# -----------------------------

np.save("synthetic_y.npy", predicted_classes)

print("\nANN predictions saved as synthetic_y.npy")