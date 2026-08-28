import numpy as np
import joblib

from tensorflow import keras
from sklearn.datasets import load_breast_cancer


# ============================================================
# Load models
# ============================================================

model = keras.models.load_model("breast_cancer_model.keras")
scaler = joblib.load("scaler.pkl")
tree = joblib.load("decision_tree.pkl")

print("ANN loaded!")
print("Scaler loaded!")
print("Decision tree loaded!")


# ============================================================
# Load feature names
# ============================================================

data = load_breast_cancer()

feature_names = data.feature_names


# ============================================================
# New patient
# ============================================================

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


# ============================================================
# ANN prediction
# ============================================================

new_patient_scaled = scaler.transform(new_patient)

ann_probability_class_1 = model.predict(
    new_patient_scaled,
    verbose=0
)[0][0]

# Dataset mapping:
# Class 0 = Malignant
# Class 1 = Benign

benign_probability = float(ann_probability_class_1)
malignant_probability = float(1 - benign_probability)

ann_prediction = int(benign_probability > 0.5)

if ann_prediction == 0:
    ann_class = "Malignant"
else:
    ann_class = "Benign"


# ============================================================
# Display ANN prediction
# ============================================================

print("\n" + "=" * 60)
print("ANN PREDICTION")
print("=" * 60)

print(
    f"Malignant probability: "
    f"{malignant_probability:.8f} "
    f"({malignant_probability * 100:.6f}%)"
)

print(
    f"Benign probability:    "
    f"{benign_probability:.8f} "
    f"({benign_probability * 100:.6f}%)"
)

print(f"Prediction: {ann_class}")


# ============================================================
# Decision Tree prediction
# ============================================================

tree_prediction = int(tree.predict(new_patient)[0])

if tree_prediction == 0:
    tree_class = "Malignant"
else:
    tree_class = "Benign"


# ============================================================
# Compare ANN and Tree
# ============================================================

models_agree = ann_prediction == tree_prediction


print("\n" + "=" * 60)
print("DECISION TREE")
print("=" * 60)

print(f"Prediction: {tree_class}")

if models_agree:
    print("ANN and Decision Tree agree: YES")
else:
    print("ANN and Decision Tree agree: NO")


# ============================================================
# Find patient's path through the tree
# ============================================================

decision_path = tree.decision_path(new_patient)

node_indices = decision_path.indices[
    decision_path.indptr[0]:
    decision_path.indptr[1]
]


# ============================================================
# Extract conditions
# ============================================================

conditions = []


print("\n" + "=" * 60)
print("DECISION PATH")
print("=" * 60)


step = 1

for node_id in node_indices:

    # Ignore leaf node
    if (
        tree.tree_.children_left[node_id]
        == tree.tree_.children_right[node_id]
    ):
        continue

    feature_index = tree.tree_.feature[node_id]
    threshold = tree.tree_.threshold[node_id]

    feature = feature_names[feature_index]
    patient_value = new_patient[0][feature_index]


    # Determine branch followed by patient

    if patient_value <= threshold:

        operator = "<="

    else:

        operator = ">"


    condition = (
        f"{feature} {operator} {threshold:.4f}"
    )

    conditions.append(condition)


    print(
        f"{step}. "
        f"{feature} = {patient_value:.4f} "
        f"{operator} {threshold:.4f}"
    )

    step += 1


# ============================================================
# Final rule
# ============================================================

print("\n" + "=" * 60)
print("FINAL EXTRACTED RULE")
print("=" * 60)

for i, condition in enumerate(conditions):

    if i == 0:
        print(f"IF {condition}")
    else:
        print(f"AND {condition}")


print(f"\nTHEN → {tree_class}")