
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

print("=" * 50)
print("MEDIPREDICT - BREAST CANCER MODEL TRAINING")
print("=" * 50)

# Load preprocessed data
data = joblib.load("models/cancer_preprocessed.pkl")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# Define machine learning models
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

results = []
best_model = None
best_f1 = -1
best_model_name = ""

# Train and evaluate models
for name, model in models.items():

    print("\nTraining", name, "...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n", name, "Results")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save individual model
    model_filename = (
        "models/cancer_"
        + name.lower().replace(" ", "_")
        + ".pkl"
    )

    joblib.dump(model, model_filename)

    # Select best model using F1 score
    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# Save best model
joblib.dump(
    best_model,
    "models/cancer_best_model.pkl"
)

# Save model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

results_df.to_csv(
    "models/cancer_model_comparison.csv",
    index=False
)

print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nBest Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))

print("\nAll cancer models trained and saved successfully!")
