import subprocess
import sys

def run_step(step_name, command):
    print(f"\n========== {step_name} STARTED ==========")

    result = subprocess.run(command, shell=True)

    if result.returncode != 0:
        print(f"{step_name} FAILED ❌")
        sys.exit(1)

    print(f"{step_name} COMPLETED ✅")


if __name__ == "__main__":

    print("\n🚀 STARTING CHURN ML PIPELINE 🚀")

    run_step("DATA PREPROCESSING", "python3 /opt/airflow/src/preprocessing.py")
    run_step("MODEL TRAINING", "python3 /opt/airflow/src/train.py")

    print("\n🎉 PIPELINE EXECUTED SUCCESSFULLY 🎉")