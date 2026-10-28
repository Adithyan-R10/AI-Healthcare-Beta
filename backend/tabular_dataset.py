from sklearn.datasets import load_breast_cancer
import pandas as pd
import numpy as np
import pandas as pd


data = load_breast_cancer()


# Load synthetic data
X_synthetic = np.load("synthetic_X.npy")
y_synthetic = np.load("synthetic_y.npy")

# Get feature names
data = load_breast_cancer()

# Convert to DataFrame
df = pd.DataFrame(X_synthetic, columns=data.feature_names)

# Add ANN-generated labels
df["ANN_prediction"] = y_synthetic

df.to_csv("synthetic_dataset.csv", index=False)
print("Synthetic dataset saved!")