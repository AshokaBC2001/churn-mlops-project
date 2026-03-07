import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay
)

# ----------------------------------------------------
# MLFLOW DAGSHUB CONFIGURATION
# ----------------------------------------------------
mlflow.set_tracking_uri("https://dagshub.com/ashokabc2001/churn-mlops-project.mlflow")

os.environ["MLFLOW_TRACKING_USERNAME"] = "ashokabc2001"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "1d4e8253d81af9813dbfac38eb08945107e127a6"

mlflow.set_experiment("Churn_Prediction_Experiment")

# ----------------------------------------------------
# LOAD DATA
# ----------------------------------------------------
X_train = pd.read_csv("data/processed/X_train.csv")
X_test  = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test  = pd.read_csv("data/processed/y_test.csv").values.ravel()

# ----------------------------------------------------
# HANDLE IMBALANCE
# ----------------------------------------------------
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ----------------------------------------------------
# HYPERPARAMETER GRIDS
# ----------------------------------------------------
param_grids = {
    "LogisticRegression": {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "solver": ["liblinear", "lbfgs"],
        "penalty": ["l1", "l2"],
        "max_iter": [1000]
    },
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced"]
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "gamma": [0, 0.1, 0.2]
    }
}

# ----------------------------------------------------
# STRATIFIED K-FOLD
# ----------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ----------------------------------------------------
# HELPER — EVALUATE AND LOG METRICS
# ----------------------------------------------------
def evaluate_and_log(model, model_name, phase):

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall    = recall_score(y_test, preds)
    f1        = f1_score(y_test, preds)
    roc_auc   = roc_auc_score(y_test, probs)

    # Log metrics
    mlflow.log_metric("accuracy",  accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall",    recall)
    mlflow.log_metric("f1_score",  f1)
    mlflow.log_metric("roc_auc",   roc_auc)

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{model_name} ({phase}) Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    plt.close()

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, probs)
    plt.savefig("roc_curve.png")
    mlflow.log_artifact("roc_curve.png")
    plt.close()

    # Log model
    signature = infer_signature(X_test, preds)
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=X_test.iloc[:5]
    )

    print(f"  [{phase}] {model_name} | Accuracy: {accuracy:.4f} | ROC-AUC: {roc_auc:.4f}")

    return roc_auc


# ====================================================
# PHASE 1 — BASELINE TRAINING (NO HYPERPARAMETER TUNING)
# ====================================================
print("\n" + "=" * 55)
print("PHASE 1: BASELINE TRAINING")
print("=" * 55)

baseline_models = [
    (
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LogisticRegression"
    ),
    (
        RandomForestClassifier(class_weight="balanced"),
        "RandomForest"
    ),
    (
        XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            use_label_encoder=False
        ),
        "XGBoost"
    )
]

baseline_results = {}

for model, name in baseline_models:

    with mlflow.start_run(run_name=f"{name}_baseline"):

        # Tags
        mlflow.set_tag("model", name)
        mlflow.set_tag("phase", "baseline")
        mlflow.set_tag("dataset", "Churn Prediction")
        mlflow.set_tag("tuning", "None")

        # Log default params
        mlflow.log_param("tuning_method", "None")

        # Train
        model.fit(X_train, y_train)

        # Evaluate and log
        score = evaluate_and_log(model, name, "baseline")
        baseline_results[name] = (model, score)


# ====================================================
# PHASE 2 — TUNED TRAINING (RandomizedSearchCV + StratifiedKFold)
# ====================================================
print("\n" + "=" * 55)
print("PHASE 2: TUNED TRAINING (RandomizedSearchCV)")
print("=" * 55)

tuned_models_list = [
    (
        LogisticRegression(class_weight="balanced"),
        "LogisticRegression"
    ),
    (
        RandomForestClassifier(class_weight="balanced"),
        "RandomForest"
    ),
    (
        XGBClassifier(
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            use_label_encoder=False
        ),
        "XGBoost"
    )
]

tuned_results = {}

for model, name in tuned_models_list:

    with mlflow.start_run(run_name=f"{name}_tuned"):

        # Tags
        mlflow.set_tag("model", name)
        mlflow.set_tag("phase", "tuned")
        mlflow.set_tag("dataset", "Churn Prediction")
        mlflow.set_tag("tuning", "RandomizedSearchCV + StratifiedKFold")

        # Hyperparameter tuning
        print(f"\n  Tuning {name}...")
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grids[name],
            n_iter=20,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            random_state=42
        )
        search.fit(X_train, y_train)

        best_estimator = search.best_estimator_
        best_params    = search.best_params_

        print(f"  Best Params: {best_params}")

        # Log best params
        mlflow.log_params(best_params)
        mlflow.log_param("tuning_method", "RandomizedSearchCV")
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("n_iter", 20)

        # Evaluate and log
        score = evaluate_and_log(best_estimator, name, "tuned")
        tuned_results[name] = (best_estimator, score)


# ====================================================
# PHASE 3 — SAVE ALL MODELS + BEST MODEL
# ====================================================
print("\n" + "=" * 55)
print("PHASE 3: SAVING MODELS")
print("=" * 55)

os.makedirs("models", exist_ok=True)

# Save tuned models (best versions)
joblib.dump(tuned_results["LogisticRegression"][0], "models/logistic_regression.pkl")
joblib.dump(tuned_results["RandomForest"][0],       "models/random_forest.pkl")
joblib.dump(tuned_results["XGBoost"][0],            "models/xgboost.pkl")

print("  Saved: logistic_regression.pkl")
print("  Saved: random_forest.pkl")
print("  Saved: xgboost.pkl")

# Select best model across all tuned models
best_model = None
best_score = 0
best_name  = ""

for name, (model, score) in tuned_results.items():
    if score > best_score:
        best_score = score
        best_model = model
        best_name  = name

joblib.dump(best_model, "models/best_model.pkl")

print(f"\n  Best Model  : {best_name}")
print(f"  Best ROC-AUC: {best_score:.4f}")
print("\nBest model saved successfully.")
