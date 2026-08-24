import numpy as np
from sklearn.datasets import load_breast_cancer
import joblib


# -----------------------------
# Settings
# -----------------------------

NUM_SYNTHETIC_SAMPLES = 1000
PERTURBATION_SCALE = 0.05

np.random.seed(42)


# -----------------------------
# Load original dataset
# -----------------------------

data = load_breast_cancer()

X = data.data
feature_names = data.feature_names

print("Original dataset shape:", X.shape)


# -----------------------------
# Calculate feature standard deviation
# -----------------------------

feature_std = np.std(X, axis=0)

print("Feature standard deviations calculated.")


# -----------------------------
# Bootstrap sampling
# -----------------------------

indices = np.random.choice(
    len(X),
    size=NUM_SYNTHETIC_SAMPLES,
    replace=True
)

bootstrap_samples = X[indices]


# -----------------------------
# Controlled perturbation
# -----------------------------

noise = np.random.normal(
    loc=0,
    scale=PERTURBATION_SCALE * feature_std,
    size=bootstrap_samples.shape
)

synthetic_X = bootstrap_samples + noise


# -----------------------------
# Display information
# -----------------------------

print("\nSynthetic dataset shape:", synthetic_X.shape)

print("\nFirst synthetic sample:")
print(synthetic_X[0])

print("\nFirst original bootstrap sample:")
print(bootstrap_samples[0])


# -----------------------------
# Save synthetic features
# -----------------------------

np.save("synthetic_X.npy", synthetic_X)

print("\nSynthetic dataset saved as synthetic_X.npy")

print("\nComparing original and synthetic feature statistics:")

for i in range(len(feature_names)):
    original_mean = np.mean(X[:, i])
    synthetic_mean = np.mean(synthetic_X[:, i])

    original_std = np.std(X[:, i])
    synthetic_std = np.std(synthetic_X[:, i])

    print(
        f"{feature_names[i]:30s} "
        f"Original mean: {original_mean:.4f}, "
        f"Synthetic mean: {synthetic_mean:.4f}, "
        f"Original std: {original_std:.4f}, "
        f"Synthetic std: {synthetic_std:.4f}"
    )