
# ==========================================
# MEDIPREDICT - MODEL VISUALIZATION
# ==========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

# Load model comparison results
results = pd.read_csv("models/heart_model_comparison.csv")

# Load test data
data = joblib.load("models/heart_preprocessed.pkl")
X_test = data["X_test"]
y_test = data["y_test"]

sns.set_theme(style="whitegrid")

# Create assets folder if needed
import os
os.makedirs("assets", exist_ok=True)

# 1. Accuracy comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="Accuracy"
)

plt.title("Heart Disease - Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Algorithm")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("assets/heart_accuracy.png")
plt.show()

# 2. Compare all evaluation metrics
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

comparison = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=comparison,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Heart Disease - Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("assets/heart_metrics.png")
plt.show()

# 3. Select the best model by F1 score
best_row = results.loc[results["F1 Score"].idxmax()]
best_model_name = best_row["Model"]

best_model = joblib.load(
    "models/heart_best_model.pkl"
)

predictions = best_model.predict(X_test)

# 4. Confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig("assets/heart_confusion_matrix.png")
plt.show()

print("\nVISUALIZATION COMPLETED!")
print("Best model:", best_model_name)
print("\nSaved charts:")
print("1. assets/heart_accuracy.png")
print("2. assets/heart_metrics.png")
print("3. assets/heart_confusion_matrix.png")
