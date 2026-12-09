# 🩺 MediPredict – AI-Powered Disease Prediction System

MediPredict is a machine learning-based health prediction application developed using Python and Streamlit. It explores disease classification through trained machine learning models and provides an interactive dashboard for predicting three health conditions: Heart Disease, Diabetes, and Breast Cancer.

The project also compares multiple machine learning algorithms using performance metrics such as Accuracy, Precision, Recall, and F1 Score.

## 🌟 Features

- **Three Disease Prediction Modules**
  - Heart Disease Prediction
  - Diabetes Prediction
  - Breast Cancer Prediction

- **Machine Learning Models**
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
  - XGBoost

- **Interactive Dashboard** with a professional user interface.
- **Model Performance Comparison** using evaluation metrics and visualizations.
- **Prediction History** to review predictions during the current session.
- **Downloadable Prediction History** in CSV format.
- **Data Analysis and Visualization** for exploring the datasets.
- **Data Preprocessing** including missing-value handling, encoding and feature scaling where appropriate.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting algorithm |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |

## 📂 Project Structure

```text
CodeAlpha_MediPredict/
│
├── assets/
│   ├── heart_accuracy.png
│   ├── heart_metrics.png
│   ├── heart_confusion_matrix.png
│   ├── diabetes_accuracy.png
│   ├── diabetes_metrics.png
│   ├── diabetes_confusion_matrix.png
│   ├── cancer_accuracy.png
│   ├── cancer_metrics.png
│   └── cancer_confusion_matrix.png
│
├── datasets/
│   ├── heart.csv
│   ├── diabetes.csv
│   └── cancer.csv
│
├── models/
│   ├── heart_best_model.pkl
│   ├── heart_preprocessed.pkl
│   ├── diabetes_best_model.pkl
│   ├── diabetes_preprocessed.pkl
│   ├── cancer_best_model.pkl
│   └── cancer_preprocessed.pkl
│
├── training/
│   ├── heart_eda.py
│   ├── heart_preprocessing.py
│   ├── heart_training.py
│   ├── heart_visualization.py
│   ├── diabetes_eda.py
│   ├── diabetes_preprocessing.py
│   ├── diabetes_training.py
│   ├── diabetes_visualization.py
│   ├── cancer_eda.py
│   ├── cancer_preprocessing.py
│   ├── cancer_training.py
│   └── cancer_visualization.py
│
├── app.py
├── requirements.txt
├── download_heart.py
└── download_cancer.py
```

## 📊 Datasets

The project uses three datasets:

1. **Heart Disease Dataset:** UCI Heart Disease dataset containing cardiovascular health measurements.
2. **Diabetes Dataset:** Pima Indians Diabetes dataset containing patient health measurements.
3. **Breast Cancer Dataset:** Wisconsin Breast Cancer dataset containing cell measurement features.

## 🤖 Machine Learning Workflow

The project follows these major stages:

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Handling Missing and Invalid Values
5. Feature Encoding and Scaling
6. Train-Test Splitting
7. Model Training
8. Model Evaluation and Comparison
9. Best Model Selection
10. Streamlit Application Development

## 📈 Model Evaluation

Four machine learning algorithms are compared for each disease prediction task.

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

The best-performing model is selected based on its F1 Score for each disease module.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd CodeAlpha_MediPredict
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Note:** The datasets and trained model files must be available in their respective folders before running the application.

## 🖥️ Application Modules

- Dashboard
- Heart Disease Prediction
- Diabetes Prediction
- Breast Cancer Prediction
- Model Performance
- Prediction History

## 🎯 Project Objective

The main objective of MediPredict is to understand and apply machine learning concepts to healthcare-related datasets, compare different classification algorithms, and develop an interactive application that demonstrates how predictive models can be integrated into a user-friendly interface.

## 🔮 Future Improvements

- Integration of additional disease prediction modules.
- Improved model optimization and validation.
- Persistent prediction history using a database.
- Deployment as an online web application.
- Enhanced explainability of machine learning predictions.

## ⚠️ Disclaimer

MediPredict is an educational machine learning project. It is not a clinically validated medical tool and must not be used for medical diagnosis, treatment decisions, or healthcare recommendations.

## 👩‍💻 Author

Developed as part of the CodeAlpha Machine Learning Internship.

**Project Name:** CodeAlpha_MediPredict

**Domain:** Artificial Intelligence and Machine Learning
