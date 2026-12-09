
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("datasets/cancer.csv")

print("=" * 50)
print("MEDIPREDICT - BREAST CANCER DATASET")
print("=" * 50)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nDiagnosis Distribution:")
print(df["diagnosis"].value_counts())

# --------------------------------
# 1. Diagnosis Distribution
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="diagnosis"
)

plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis (0 = Malignant, 1 = Benign)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("assets/cancer_diagnosis_distribution.png")
plt.show()

# --------------------------------
# 2. Feature Correlation Heatmap
# --------------------------------

plt.figure(figsize=(16, 12))

correlation = df.corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Breast Cancer Feature Correlation")

plt.tight_layout()
plt.savefig("assets/cancer_correlation.png")
plt.show()

# --------------------------------
# 3. Mean Radius Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="mean radius",
    hue="diagnosis",
    kde=True,
    element="step"
)

plt.title("Mean Radius Distribution by Diagnosis")
plt.xlabel("Mean Radius")

plt.tight_layout()
plt.savefig("assets/cancer_radius_distribution.png")
plt.show()

print("\nCANCER DATASET ANALYSIS COMPLETED!")
print("\nEDA visualizations saved successfully!")
