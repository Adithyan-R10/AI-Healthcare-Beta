import numpy as np
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from tensorflow import keras


# ============================================================
# LOAD DATA
# ============================================================

data = load_breast_cancer()

X = data.data
y = data.target


# ============================================================
# SAME TRAIN/TEST SPLIT USED BY ANN
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# LOAD SCALER
# ============================================================

scaler = joblib.load("scaler.pkl")

X_test_scaled = scaler.transform(X_test)


# ============================================================
# LOAD ANN
# ============================================================

ann = keras.models.load_model(
    "breast_cancer_model.keras"
)

print("ANN loaded!")


# ============================================================
# LOAD EXTRACTED DECISION TREE
# ============================================================

tree = joblib.load("decision_tree.pkl")

print("Decision tree loaded!")


# ============================================================
# ANN PREDICTIONS
# ============================================================

ann_probabilities = ann.predict(
    X_test_scaled,
    verbose=0
).flatten()

ann_predictions = (
    ann_probabilities > 0.5
).astype(int)


# ============================================================
# DECISION TREE PREDICTIONS
# ============================================================

tree_predictions = tree.predict(X_test)


# ============================================================
# FIDELITY
# ============================================================

fidelity = np.mean(
    ann_predictions == tree_predictions
)

print("\n" + "=" * 60)
print("TREE FIDELITY")
print("=" * 60)

print(
    f"Tree vs ANN fidelity: {fidelity:.4f}"
)


# ============================================================
# ACCURACY
# ============================================================

ann_accuracy = accuracy_score(
    y_test,
    ann_predictions
)

tree_accuracy = accuracy_score(
    y_test,
    tree_predictions
)

print("\n" + "=" * 60)
print("ACCURACY")
print("=" * 60)

print(f"ANN accuracy:  {ann_accuracy:.4f}")
print(f"Tree accuracy: {tree_accuracy:.4f}")


# ============================================================
# PRECISION
# ============================================================

ann_precision = precision_score(
    y_test,
    ann_predictions
)

tree_precision = precision_score(
    y_test,
    tree_predictions
)

print("\n" + "=" * 60)
print("PRECISION")
print("=" * 60)

print(f"ANN precision:  {ann_precision:.4f}")
print(f"Tree precision: {tree_precision:.4f}")


# ============================================================
# RECALL
# ============================================================

ann_recall = recall_score(
    y_test,
    ann_predictions
)

tree_recall = recall_score(
    y_test,
    tree_predictions
)

print("\n" + "=" * 60)
print("RECALL")
print("=" * 60)

print(f"ANN recall:  {ann_recall:.4f}")
print(f"Tree recall: {tree_recall:.4f}")


# ============================================================
# F1 SCORE
# ============================================================

ann_f1 = f1_score(
    y_test,
    ann_predictions
)

tree_f1 = f1_score(
    y_test,
    tree_predictions
)

print("\n" + "=" * 60)
print("F1 SCORE")
print("=" * 60)

print(f"ANN F1:  {ann_f1:.4f}")
print(f"Tree F1: {tree_f1:.4f}")


# ============================================================
# CONFUSION MATRICES
# ============================================================

ann_cm = confusion_matrix(
    y_test,
    ann_predictions
)

tree_cm = confusion_matrix(
    y_test,
    tree_predictions
)

print("\n" + "=" * 60)
print("ANN CONFUSION MATRIX")
print("=" * 60)

print(ann_cm)


print("\n" + "=" * 60)
print("TREE CONFUSION MATRIX")
print("=" * 60)

print(tree_cm)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)

print(f"ANN accuracy:       {ann_accuracy:.4f}")
print(f"Tree accuracy:      {tree_accuracy:.4f}")
print(f"Tree fidelity:      {fidelity:.4f}")
print(f"ANN F1:             {ann_f1:.4f}")
print(f"Tree F1:            {tree_f1:.4f}")

print("\nValidation completed!")