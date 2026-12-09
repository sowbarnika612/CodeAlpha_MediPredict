
import pandas as pd

print("Starting Diabetes Dataset Analysis...")

# Load dataset
df = pd.read_csv("datasets/diabetes.csv")

print("=" * 45)
print("MEDIPREDICT - DIABETES DATASET")
print("=" * 45)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nDiabetes Distribution:")
print(df["Outcome"].value_counts())

print("\nDATASET VERIFICATION COMPLETED!")
