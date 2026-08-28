import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

import joblib

# --------------------------------
# Load synthetic dataset
# --------------------------------

X_synthetic = np.load("synthetic_X.npy")
y_synthetic = np.load("synthetic_y.npy")

print("Synthetic X shape:", X_synthetic.shape)
print("Synthetic y shape:", y_synthetic.shape)


# --------------------------------
# Load feature names
# --------------------------------

data = load_breast_cancer()

feature_names = data.feature_names


# --------------------------------
# Create decision tree
# --------------------------------

tree = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)


# --------------------------------
# Train tree on ANN predictions
# --------------------------------

tree.fit(X_synthetic, y_synthetic)

print("\nDecision tree trained successfully!")

# --------------------------------
# Save trained decision tree
# --------------------------------


joblib.dump(tree, "decision_tree.pkl")

print("Decision tree saved as decision_tree.pkl")

# --------------------------------
# Evaluate fidelity
# --------------------------------

tree_predictions = tree.predict(X_synthetic)

fidelity = np.mean(tree_predictions == y_synthetic)

print(f"\nTree fidelity to ANN: {fidelity:.4f}")


# --------------------------------
# Test tree against ANN
# --------------------------------

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------
# Load the same scaler used by ANN
# --------------------------------

import joblib

scaler = joblib.load("scaler.pkl")

X_test_scaled = scaler.transform(X_test)


# --------------------------------
# Load ANN
# --------------------------------

from tensorflow import keras

model = keras.models.load_model(
    "breast_cancer_model.keras"
)


# --------------------------------
# ANN predictions
# --------------------------------

ann_probabilities = model.predict(
    X_test_scaled,
    verbose=0
).flatten()

ann_predictions = (
    ann_probabilities > 0.5
).astype(int)


# --------------------------------
# Decision Tree predictions
# --------------------------------

tree_test_predictions = tree.predict(X_test)


# --------------------------------
# Compare ANN vs Tree
# --------------------------------

test_fidelity = np.mean(
    ann_predictions == tree_test_predictions
)

print(
    f"\nTest fidelity (Tree vs ANN): "
    f"{test_fidelity:.4f}"
)


# --------------------------------
# Compare with actual labels
# --------------------------------

ann_accuracy = np.mean(
    ann_predictions == y_test
)

tree_accuracy = np.mean(
    tree_test_predictions == y_test
)

print(
    f"ANN test accuracy: "
    f"{ann_accuracy:.4f}"
)

print(
    f"Tree test accuracy: "
    f"{tree_accuracy:.4f}"
)

# --------------------------------
# Tree information
# --------------------------------

print("\nTree depth:", tree.get_depth())
print("Number of leaves:", tree.get_n_leaves())
print("Number of nodes:", tree.tree_.node_count)


# --------------------------------
# Feature importance
# --------------------------------

print("\nFeature importance:")

importances = tree.feature_importances_

feature_importance = list(
    zip(feature_names, importances)
)

feature_importance.sort(
    key=lambda x: x[1],
    reverse=True
)

for feature, importance in feature_importance:
    if importance > 0:
        print(f"{feature}: {importance:.4f}")






# --------------------------------
# Visualize decision tree
# --------------------------------

plt.figure(figsize=(24, 12))

plot_tree(
    tree,
    feature_names=feature_names,
    class_names=["Class 0", "Class 1"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Extracted Decision Tree")

plt.tight_layout()

plt.savefig(
    "extracted_decision_tree.png",
    dpi=300
)

plt.show()

# --------------------------------
# Extract root-to-leaf rules
# --------------------------------

print("\n" + "=" * 60)
print("EXTRACTED DECISION TREE RULES")
print("=" * 60)


def extract_rules(tree, feature_names):
    rules = []

    children_left = tree.tree_.children_left
    children_right = tree.tree_.children_right
    features = tree.tree_.feature
    thresholds = tree.tree_.threshold
    values = tree.tree_.value

    def traverse(node, conditions):

        # --------------------------------
        # Check if this is a leaf
        # --------------------------------

        if children_left[node] == children_right[node]:

            class_index = np.argmax(values[node][0])

            rules.append({
                "conditions": conditions.copy(),
                "class": int(class_index),
                "samples": int(tree.tree_.n_node_samples[node])
            })

            return

        # --------------------------------
        # Current feature and threshold
        # --------------------------------

        feature = feature_names[features[node]]
        threshold = thresholds[node]

        # --------------------------------
        # Left branch: feature <= threshold
        # --------------------------------

        conditions.append(
            f"{feature} <= {threshold:.4f}"
        )

        traverse(
            children_left[node],
            conditions
        )

        conditions.pop()

        # --------------------------------
        # Right branch: feature > threshold
        # --------------------------------

        conditions.append(
            f"{feature} > {threshold:.4f}"
        )

        traverse(
            children_right[node],
            conditions
        )

        conditions.pop()


    # Start from root node
    traverse(0, [])

    return rules


rules = extract_rules(
    tree,
    feature_names
)


# --------------------------------
# Print all rules
# --------------------------------

for i, rule in enumerate(rules, start=1):

    print(f"\nRule {i}:")

    for condition in rule["conditions"]:
        print(f"    IF {condition}")

    class_name = (
        "Malignant"
        if rule["class"] == 0
        else "Benign"
    )

    print(f"    THEN Class {rule['class']} ({class_name})")
    print(f"    Samples reaching leaf: {rule['samples']}")


print("\nTotal rules:", len(rules))