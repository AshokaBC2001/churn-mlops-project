import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# PATHS
# --------------------------------------------------
RAW_PATH = "data/raw/Churn Prediction DataSet.csv"
PROCESSED_PATH = "data/processed"
MODEL_PATH = "models"

os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
df = pd.read_csv(RAW_PATH)

print("Initial Shape:", df.shape)

# --------------------------------------------------
# CLEAN TEXT DATA (Handle Typos, Spaces, Casing)
# --------------------------------------------------
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip().str.lower()

# --------------------------------------------------
# FIX TOTALCHARGES COLUMN
# --------------------------------------------------
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# --------------------------------------------------
# EXPLICIT NUMERIC MAPPING (DOCUMENTED)
# --------------------------------------------------

# Binary Mapping Dictionary
binary_map = {
    "yes": 1,
    "no": 0,
    "male": 1,
    "female": 0
}

binary_columns = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn"
]

for col in binary_columns:
    df[col] = df[col].map(binary_map)

# SeniorCitizen already numeric (0/1)

print("\nBinary Encoding Applied:")
print("Male=1, Female=0")
print("Yes=1, No=0")

# --------------------------------------------------
# DROP CUSTOMER ID
# --------------------------------------------------
df.drop("customerID", axis=1, inplace=True)

# --------------------------------------------------
# HANDLE MULTI-CATEGORY FEATURES (One-Hot Encoding)
# --------------------------------------------------
df = pd.get_dummies(df, drop_first=True)

print("After One-Hot Encoding Shape:", df.shape)

# --------------------------------------------------
# SPLIT FEATURES & TARGET
# --------------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

# --------------------------------------------------
# SCALE NUMERIC FEATURES
# --------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, f"{MODEL_PATH}/scaler.pkl")

# Save feature column order
feature_columns = X.columns.tolist()
with open(f"{MODEL_PATH}/feature_columns.json", "w") as f:
    json.dump(feature_columns, f)

# --------------------------------------------------
# TRAIN TEST SPLIT (STRATIFIED FOR IMBALANCE)
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# --------------------------------------------------
# SAVE PROCESSED DATA
# --------------------------------------------------
pd.DataFrame(X_train).to_csv(f"{PROCESSED_PATH}/X_train.csv", index=False)
pd.DataFrame(X_test).to_csv(f"{PROCESSED_PATH}/X_test.csv", index=False)
pd.DataFrame(y_train).to_csv(f"{PROCESSED_PATH}/y_train.csv", index=False)
pd.DataFrame(y_test).to_csv(f"{PROCESSED_PATH}/y_test.csv", index=False)

print("\nPreprocessing Completed Successfully.")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)