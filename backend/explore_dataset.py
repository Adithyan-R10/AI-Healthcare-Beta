from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load the dataset
data = load_breast_cancer()

# Convert to a DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add the diagnosis column
df["Diagnosis"] = data.target

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nFeature Names:")
print(df.columns)

print("\nDiagnosis Counts:")
print(df["Diagnosis"].value_counts())