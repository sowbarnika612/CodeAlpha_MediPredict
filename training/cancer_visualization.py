
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

print("Creating Breast Cancer Model Visualizations...")

# Load model comparison results
results = pd.read_csv(
    "models/cancer_model_comparison.csv"
)

# Load preprocessed data
data = joblib.load(
    "models/cancer_preprocessed.pkl"
)

X_test = data["X_test"]
y_test = data["y_test"]

# Load best model
best_model = joblib.load(
    "models/cancer_best_model.pkl"
)

# Generate predictions
predictions = best_model.predict(X_test)

sns.set_style("whitegrid")

# --------------------------------
# 1. Accuracy Comparison
# --------------------------------

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results,
    x="Model",
    y="Accuracy"
)

plt.title("Breast Cancer Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("assets/cancer_accuracy.png")
plt.show()

# --------------------------------
# 2. Performance Metrics
# --------------------------------

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

results_melted = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Breast Cancer Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("assets/cancer_metrics.png")
plt.show()

# --------------------------------
# 3. Confusion Matrix
# --------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"]
)

plt.title("Breast Cancer Prediction Confusion Matrix")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")

plt.tight_layout()
plt.savefig("assets/cancer_confusion_matrix.png")
plt.show()

print("\nAll cancer visualizations created successfully!")

print("\nSaved files:")
print("1. assets/cancer_accuracy.png")
print("2. assets/cancer_metrics.png")
print("3. assets/cancer_confusion_matrix.png")
