
# ==========================================
# MEDIPREDICT - HEART DISEASE MODEL TRAINING
# ==========================================

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("MEDIPREDICT - HEART DISEASE MODEL TRAINING")
print("=" * 55)

# 1. Load preprocessed data
data = joblib.load("models/heart_preprocessed.pkl")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("\nDataset loaded successfully!")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 2. Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    )
}

# 3. Store model evaluation results
results = []
trained_models = {}

# 4. Train and evaluate each model
for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)
    print("=" * 45)

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    # Save individual trained model
    filename = (
        "models/heart_"
        + name.lower().replace(" ", "_")
        + ".pkl"
    )

    joblib.dump(model, filename)

    print("\nModel saved:", filename)

# 5. Compare all models
results_df = pd.DataFrame(results)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(
    results_df.sort_values(
        by="F1 Score", ascending=False
    ).to_string(index=False)
)

# 6. Select model with highest F1 score
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Model"
]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "models/heart_best_model.pkl"
)

# Save comparison results
results_df.to_csv(
    "models/heart_model_comparison.csv",
    index=False
)

print("\nBest model by F1 score:", best_model_name)
print("Best model saved successfully!")
print("\nHEART DISEASE MODEL TRAINING COMPLETED!")
