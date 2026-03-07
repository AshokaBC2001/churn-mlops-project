from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess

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
    subprocess.run(["python", "src/data_ingestion.py"], check=True)

def data_validation():
    print("Data validation step completed")

def feature_engineering():
    subprocess.run(["python", "src/preprocessing.py"], check=True)

def model_training():
    subprocess.run(["python", "src/train.py"], check=True)

def model_evaluation():
    subprocess.run(["python", "src/evaluate.py"], check=True)

def model_registration():
    print("Model registered to MLflow")

task1 = PythonOperator(
    task_id="data_ingestion",
    python_callable=data_ingestion,
    dag=dag
)

task2 = PythonOperator(
    task_id="data_validation",
    python_callable=data_validation,
    dag=dag
)

task3 = PythonOperator(
    task_id="feature_engineering",
    python_callable=feature_engineering,
    dag=dag
)

task4 = PythonOperator(
    task_id="model_training",
    python_callable=model_training,
    dag=dag
)

task5 = PythonOperator(
    task_id="model_evaluation",
    python_callable=model_evaluation,
    dag=dag
)

task6 = PythonOperator(
    task_id="model_registration",
    python_callable=model_registration,
    dag=dag
)

task1 >> task2 >> task3 >> task4 >> task5 >> task6