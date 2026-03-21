# 🚀 Customer Churn Prediction – End-to-End MLOps Pipeline

## 📌 Overview
This project is a **production-grade Machine Learning system** for predicting customer churn in a telecom company.

It implements a complete **MLOps pipeline** including data processing, model training, experiment tracking, automation, and deployment.

✔ Reproducible  
✔ Automated  
✔ Scalable  
✔ Production-ready  

---

## 🎯 Problem Statement

The goal is to predict whether a customer will churn based on:

Demographics  
Service usage  
Billing information  
Subscription details  

---

## 🧠 Models Used

Logistic Regression  
Random Forest  
XGBoost  

### 📊 Model Performance

| Model                | Accuracy | Precision | Recall | F1 Score |
|---------------------|---------|----------|--------|----------|
| Logistic Regression | 0.74    | 0.51     | 0.78   | 0.61     |
| Random Forest       | 0.75    | 0.51     | 0.81   | 0.63     |
| XGBoost             | 0.76    | 0.54     | 0.76   | 0.63     |

🏆 Best Model: **XGBoost**

---

## ⚙️ MLOps Architecture

Technologies used:

Git  
DVC  
MLflow  
Airflow  
DAGsHub  
FastAPI  
Docker  

---

## 🔄 DVC Pipeline

Pipeline stages:

1. Data Ingestion  
2. Preprocessing  
3. Training  
4. Evaluation  

Run:
```
dvc repro
```
---

## 🛠️ Airflow DAG

Automates:

✔ Data ingestion  
✔ Feature engineering  
✔ Model training  
✔ Model evaluation  
✔ Model registration  

---

📡 API Deployment

The trained model is deployed using FastAPI.
```
Endpoint:
POST /predict

Example Response:

{
  "churn_probability": 0.82,
  "prediction": "Yes"
}
```
---

## 🖥️ User Interface

📊 Churn Prediction Form

The form-based UI allows users to input customer details such as tenure, services, and billing information.
It provides a simple interface to interact with the prediction system.

![Churn Prediction Form](assets/form_ui.png)

---

📈 Prediction Result & LLM Output

After submission, the system displays:

✔ Churn probability score  
✔ Final prediction (Yes / No)  
✔ AI-generated retention message  

The UI communicates with the FastAPI backend and dynamically renders results.

---

🤖 LLM-Based Retention System

When a customer is predicted to churn, the system generates a personalized retention message using an LLM.

![Prediction Result UI](assets/result_ui.png)

💡 Example Output

"Stay with us and enjoy a 20% discount on your monthly charges for 3 months, plus a free upgrade to premium customer support!"

⚙️ Workflow
Model predicts churn
Customer features are passed to the LLM
Prompt engineering generates a contextual message
Output is displayed in the UI

---

## 🐳 Docker Support

This project is containerized using Docker for easy deployment and portability.

### 🔧 Build Docker Image
```bash
docker build -t churn-api .
```
Run
```
docker run -p 8000:8000 churn-api
```
---

## 📂 Project Structure
```
churn-mlops-project/
│
├── data/
│   ├── raw/
│   │   └── Churn_Prediction_DataSet.csv       # Source dataset (DVC tracked)
│   └── processed/
│       ├── X_train.csv                        # Scaled training features (DVC tracked)
│       ├── X_test.csv                         # Scaled test features (DVC tracked)
│       ├── y_train.csv                        # Training labels (DVC tracked)
│       └── y_test.csv                         # Test labels (DVC tracked)
│
├── src/
│   ├── data_ingestion.py                      # Stage 1: Load, validate, split
│   ├── preprocessing.py                       # Stage 2: Clean, encode, scale, save
│   ├── train.py                               # Stage 3: Train 6 models, MLflow logging
│   ├── evaluate.py                            # Stage 4: Metrics, plots, threshold tuning
│   └── Pipeline.py                            # Stage 5: Full pipeline runner
│
├── api/
│   └── main.py                                # FastAPI app with prediction + LLM endpoints
│
├── airflow/
│   ├── docker-compose.yaml                    # Airflow services configuration
│   └── dags/
│       └── churn_pipeline_dag.py              # Airflow DAG — 6 PythonOperator tasks
│
├── models/
│   ├── logistic_regression.pkl               # Tuned LR model (DVC tracked)
│   ├── random_forest.pkl                     # Tuned RF model (DVC tracked)
│   ├── xgboost.pkl                           # Tuned XGB model (DVC tracked)
│   ├── best_model.pkl                        # Best model (XGBoost) — used by API
│   ├── scaler.pkl                            # Fitted StandardScaler
│   └── feature_columns.json                  # Ordered feature column list
│
├── evaluate/
│   ├── *_confusion_matrix.png                # Per-model confusion matrices
│   ├── roc_curve_comparison.png              # Combined ROC curves
│   ├── precision_recall_comparison.png       # Combined PR curves
│   ├── accuracy_comparison.png               # Accuracy bar chart
│   ├── metrics_heatmap.png                   # All metrics heatmap
│   ├── f1_vs_threshold.png                   # F1 vs decision threshold
│   ├── churn_probability_distribution.png    # Predicted probability distribution
│   ├── feature_importance_rf.png             # RF top-15 feature importances
│   ├── feature_importance_xgb.png            # XGB top-15 feature importances
│   ├── model_metrics.csv                     # Summary metrics for all models
│   └── *_classification_report.txt           # Per-model classification reports
│
├── Dockerfile                                 # Docker container definition
├── dvc.lock                                   # DVC pipeline lock file
├── mlflow.db                                  # MLflow local tracking database
├── evaluate.dvc                               # DVC cache reference for evaluate/
├── dvc.yaml                                   # DVC pipeline stage definitions
├── requirements.txt                           # Python package dependencies
└── README.md                                  # Setup instructions and usage guide
```
---
## 📊 MLflow Tracking

Tracks:
Parameters
Metrics
Model artifacts

Used for experiment comparison and reproducibility.

---

🚀 How to Run

```bash
git clone <your-repo-url>
cd churn-mlops-project

pip install -r requirements.txt
dvc repro
airflow standalone
uvicorn api.main:app --reload
```

---

📌 Key Features

✔ End-to-End ML pipeline  
✔ Model comparison  
✔ MLflow experiment tracking  
✔ DVC pipeline automation  
✔ Airflow orchestration  
✔ REST API deployment  
✔ Dockerized application  
✔ LLM-based retention system  

---

👨‍💻 Author

**Ashoka B Chandrasiri**  
Data Science Student

---

⭐ Final Note

This project demonstrates a real-world MLOps architecture, integrating multiple tools into a unified and scalable machine learning system.
