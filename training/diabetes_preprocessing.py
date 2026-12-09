
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

print("Starting Diabetes Data Preprocessing...")

# Load dataset
df = pd.read_csv("datasets/diabetes.csv")

# Separate input features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Columns where zero represents an invalid measurement
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Count invalid zero values before replacement
print("\nZero values before preprocessing:")
print((X[zero_columns] == 0).sum())

# Replace invalid zeros with NaN
X[zero_columns] = X[zero_columns].replace(0, np.nan)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create preprocessing pipeline
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Save preprocessed data and pipeline
joblib.dump({
    "preprocessor": preprocessor,
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train,
    "y_test": y_test,
    "feature_names": X.columns.tolist()
}, "models/diabetes_preprocessed.pkl")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")

print("\nOriginal dataset shape:", df.shape)
print("Training records:", X_train_processed.shape[0])
print("Testing records:", X_test_processed.shape[0])

print("\nTraining features:", X_train_processed.shape[1])
print("Testing features:", X_test_processed.shape[1])

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nPreprocessed data saved successfully!")
