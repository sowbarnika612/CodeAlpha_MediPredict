
# ==========================================
# MEDIPREDICT - HEART DISEASE EDA
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("datasets/heart.csv")

print("=" * 50)
print("MEDIPREDICT - HEART DISEASE DATA ANALYSIS")
print("=" * 50)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print(df.shape)

# 2. Dataset information
print("\n2. DATASET INFORMATION")
df.info()

# 3. First five records
print("\n3. FIRST FIVE RECORDS")
print(df.head())

# 4. Missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum())

# 5. Duplicate records
print("\n5. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 6. Statistical summary
print("\n6. STATISTICAL SUMMARY")
print(df.describe())

# 7. Target distribution
print("\n7. HEART DISEASE DISTRIBUTION")
print(df["num"].value_counts().sort_index())

# Convert target into binary classes for analysis
df["disease_status"] = (df["num"] > 0).astype(int)

print("\nBinary Target Distribution:")
print(df["disease_status"].value_counts())

# ==========================================
# VISUALIZATION
# ==========================================

sns.set_theme(style="whitegrid")

# 8. Target distribution chart
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="disease_status"
)

plt.title("Heart Disease Distribution")
plt.xlabel("Disease Status (0 = Absent, 1 = Present)")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.show()

# 9. Age distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="age",
    bins=20,
    kde=True
)

plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 10. Correlation heatmap
plt.figure(figsize=(12, 8))

correlation = df.drop(
    columns=["disease_status"]
).corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Heart Disease Dataset Correlation")
plt.tight_layout()
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
