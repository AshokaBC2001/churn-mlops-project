import os
import pandas as pd
from sklearn.model_selection import train_test_split

print("\n📥 STARTING DATA INGESTION")

# --------------------------------------------------
# CREATE FOLDERS
# --------------------------------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# --------------------------------------------------
# LOAD RAW DATA
# --------------------------------------------------
raw_data_path = "data/raw/Churn Prediction DataSet.csv"

if not os.path.exists(raw_data_path):
    raise FileNotFoundError(f"Dataset not found at {raw_data_path}")

data = pd.read_csv(raw_data_path)

print(f"Raw dataset loaded: {data.shape}")

# --------------------------------------------------
# BASIC VALIDATION
# --------------------------------------------------
if "Churn" not in data.columns:
    raise ValueError("Target column 'Churn' not found")

# --------------------------------------------------
# SPLIT FEATURES & TARGET
# --------------------------------------------------
X = data.drop("Churn", axis=1)
y = data["Churn"]

# --------------------------------------------------
# TRAIN-TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train/Test split completed")

# --------------------------------------------------
# SAVE PROCESSED DATA
# --------------------------------------------------
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("Processed data saved to data/processed/")

print("✅ DATA INGESTION COMPLETED")