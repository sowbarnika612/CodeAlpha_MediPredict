
# ==========================================
# MEDIPREDICT - HEART DISEASE PREPROCESSING
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

print("Starting Heart Disease Preprocessing...")

# 1. Load dataset
df = pd.read_csv("datasets/heart.csv")

# 2. Convert target into binary classification
df["num"] = (df["num"] > 0).astype(int)

# 3. Separate features and target
X = df.drop("num", axis=1)
y = df["num"]

# 4. Define numerical and categorical columns
numerical_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# 5. Create numerical preprocessing pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Create categorical preprocessing pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Combine both pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 8. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 9. Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# 10. Save preprocessing results
joblib.dump({
    "preprocessor": preprocessor,
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train,
    "y_test": y_test
}, "models/heart_preprocessed.pkl")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")

print("\nOriginal dataset shape:", X.shape)
print("Training records:", X_train_processed.shape[0])
print("Testing records:", X_test_processed.shape[0])

print("\nTraining features:", X_train_processed.shape[1])
print("Testing features:", X_test_processed.shape[1])

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nPreprocessed data saved successfully!")
