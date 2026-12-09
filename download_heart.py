
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Downloading UCI Heart Disease Dataset...")

# Fetch dataset from UCI
heart_disease = fetch_ucirepo(id=45)

# Get input features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Combine features and target
df = pd.concat([X, y], axis=1)

# Replace missing-value markers
df = df.replace("?", pd.NA)

# Save dataset
df.to_csv("datasets/heart.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())
