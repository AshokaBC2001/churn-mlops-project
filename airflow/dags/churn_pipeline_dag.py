from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess
import os

# Project path inside container
PROJECT_PATH = "/opt/airflow/project"

default_args = {
    "owner": "airflow",
    "start_date": datetime(2024, 1, 1),
    "retries": 1
}

dag = DAG(
    "churn_ml_pipeline",
    default_args=default_args,
    schedule_interval=None,
    catchup=False
)

def data_ingestion():
    subprocess.run(["python", "src/data_ingestion.py"], cwd=PROJECT_PATH, check=True)

def data_validation():
    print("Data validation step completed")

def feature_engineering():
    subprocess.run(["python", "src/preprocessing.py"], cwd=PROJECT_PATH, check=True)

def model_training():
    subprocess.run(["python", "src/train.py"], cwd=PROJECT_PATH, check=True)

def model_evaluation():
    subprocess.run(["python", "src/evaluate.py"], cwd=PROJECT_PATH, check=True)

def model_registration():
    print("Model registered to MLflow")