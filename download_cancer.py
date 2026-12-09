
import pandas as pd
from sklearn.datasets import load_breast_cancer

print("Downloading Breast Cancer Dataset...")

# Load Wisconsin Diagnostic Breast Cancer dataset
cancer = load_breast_cancer()

# Create feature dataframe
X = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

# Convert target:
# Original 0 = malignant, 1 = benign
# We keep 0 = malignant, 1 = benign
y = pd.Series(cancer.target, name="diagnosis")

df = pd.concat([X, y], axis=1)

# Save dataset
df.to_csv("datasets/cancer.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)

print("\nTarget distribution:")
print(df["diagnosis"].value_counts())

print("\nFirst five records:")
print(df.head())

print("\nCancer dataset saved successfully!")
