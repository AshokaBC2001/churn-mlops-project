import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# --------------------------------------------------
# CREATE EVALUATE FOLDER
# --------------------------------------------------
os.makedirs("evaluate", exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
models = {
    "Logistic Regression": joblib.load("models/logistic_regression.pkl"),
    "Random Forest":        joblib.load("models/random_forest.pkl"),
    "XGBoost":              joblib.load("models/xgboost.pkl")
}

best_model = joblib.load("models/best_model.pkl")
scaler     = joblib.load("models/scaler.pkl")

with open("models/feature_columns.json", "r") as f:
    feature_columns = json.load(f)

metrics_results = []

# --------------------------------------------------
# ROC & PR CURVES (COMBINED)
# --------------------------------------------------
plt.figure()
roc_fig = plt.gca()

plt.figure()
pr_fig = plt.gca()

# ==================================================
# SECTION 1 — MULTI-MODEL EVALUATION
# ==================================================
print("=" * 50)
print("SECTION 1: MULTI-MODEL EVALUATION")
print("=" * 50)

for name, model in models.items():

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall    = recall_score(y_test, preds)
    f1        = f1_score(y_test, preds)
    roc_auc   = roc_auc_score(y_test, probs)

    metrics_results.append([name, accuracy, precision, recall, f1, roc_auc])

    print(f"\n{name} RESULTS")
    print("-" * 35)
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")

    # Confusion matrix (per model)
    cm = confusion_matrix(y_test, preds)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"evaluate/{name}_confusion_matrix.png")
    plt.close()

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=roc_fig)

    # Precision-Recall curve
    PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=pr_fig)

    # Classification report
    report = classification_report(y_test, preds)
    with open(f"evaluate/{name}_classification_report.txt", "w") as f:
        f.write(report)

# Save combined ROC curve
roc_fig.set_title("ROC Curve Comparison")
roc_fig.figure.savefig("evaluate/roc_curve_comparison.png")

# Save combined PR curve
pr_fig.set_title("Precision-Recall Curve Comparison")
pr_fig.figure.savefig("evaluate/precision_recall_comparison.png")

# Save metrics table
results_df = pd.DataFrame(
    metrics_results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
)
results_df.to_csv("evaluate/model_metrics.csv", index=False)

# Accuracy comparison bar chart
plt.figure()
plt.bar(results_df["Model"], results_df["Accuracy"], color=["#4C72B0", "#DD8452", "#55A868"])
plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.savefig("evaluate/accuracy_comparison.png")
plt.close()

# --------------------------------------------------
# PLOT 1 — METRIC COMPARISON HEATMAP
# --------------------------------------------------
heatmap_df = results_df.set_index("Model")
plt.figure(figsize=(10, 4))
sns.heatmap(heatmap_df, annot=True, fmt=".4f", cmap="YlGnBu", linewidths=0.5, vmin=0, vmax=1)
plt.title("Model Metrics Heatmap")
plt.tight_layout()
plt.savefig("evaluate/metrics_heatmap.png")
plt.close()
print("\n✅ Metrics heatmap saved.")

print("\n✅ Multi-model evaluation completed. Results saved in 'evaluate/' folder.")

# ==================================================
# SECTION 2 — OPTIMAL THRESHOLD FINDING (BEST MODEL)
# ==================================================
print("\n" + "=" * 50)
print("SECTION 2: OPTIMAL THRESHOLD FINDING")
print("=" * 50)

probs_best = best_model.predict_proba(X_test)[:, 1]
thresholds = np.arange(0.1, 0.9, 0.01)

best_threshold = 0.5
best_f1        = 0
f1_scores      = []

for t in thresholds:
    preds_t = (probs_best >= t).astype(int)
    score   = f1_score(y_test, preds_t)
    f1_scores.append(score)
    if score > best_f1:
        best_f1        = score
        best_threshold = t

print(f"\n  Best Threshold : {round(best_threshold, 3)}")
print(f"  Best F1 Score  : {round(best_f1, 4)}")

optimized_preds = (probs_best >= best_threshold).astype(int)
print(f"\n  Optimized Predictions (first 30): {optimized_preds[:30]}")

# --------------------------------------------------
# PLOT 2 — F1 SCORE VS THRESHOLD
# --------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(thresholds, f1_scores, color="#4C72B0", linewidth=2)
plt.axvline(x=best_threshold, color="red",   linestyle="--", label=f"Best Threshold = {round(best_threshold, 3)}")
plt.axhline(y=best_f1,        color="green", linestyle="--", label=f"Best F1 = {round(best_f1, 4)}")
plt.title("F1 Score vs Decision Threshold")
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.legend()
plt.tight_layout()
plt.savefig("evaluate/f1_vs_threshold.png")
plt.close()
print("\n✅ F1 vs Threshold plot saved.")

# --------------------------------------------------
# PLOT 3 — CHURN PROBABILITY DISTRIBUTION
# --------------------------------------------------
plt.figure(figsize=(8, 5))
plt.hist(probs_best[y_test == 0], bins=30, alpha=0.6, color="green", label="No Churn (Actual)")
plt.hist(probs_best[y_test == 1], bins=30, alpha=0.6, color="red",   label="Churn (Actual)")
plt.axvline(x=best_threshold, color="black", linestyle="--", label=f"Threshold = {round(best_threshold, 3)}")
plt.title("Churn Probability Distribution")
plt.xlabel("Predicted Churn Probability")
plt.ylabel("Number of Customers")
plt.legend()
plt.tight_layout()
plt.savefig("evaluate/churn_probability_distribution.png")
plt.close()
print("✅ Churn probability distribution plot saved.")

# ==================================================
# SECTION 3 — FEATURE IMPORTANCE
# ==================================================
print("\n" + "=" * 50)
print("SECTION 3: FEATURE IMPORTANCE")
print("=" * 50)

# Random Forest feature importance
rf_model       = models["Random Forest"]
rf_importances = pd.Series(rf_model.feature_importances_, index=feature_columns)
rf_top         = rf_importances.nlargest(15).sort_values()

plt.figure(figsize=(9, 6))
rf_top.plot(kind="barh", color="#4C72B0")
plt.title("Random Forest — Top 15 Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("evaluate/feature_importance_rf.png")
plt.close()
print("✅ Random Forest feature importance plot saved.")

# XGBoost feature importance
xgb_model       = models["XGBoost"]
xgb_importances = pd.Series(xgb_model.feature_importances_, index=feature_columns)
xgb_top         = xgb_importances.nlargest(15).sort_values()

plt.figure(figsize=(9, 6))
xgb_top.plot(kind="barh", color="#DD8452")
plt.title("XGBoost — Top 15 Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("evaluate/feature_importance_xgb.png")
plt.close()
print("✅ XGBoost feature importance plot saved.")

# ==================================================
# SECTION 4 — REAL-WORLD CUSTOMER CHURN PREDICTION
# ==================================================
print("\n" + "=" * 50)
print("SECTION 4: REAL-WORLD CUSTOMER CHURN PREDICTION")
print("=" * 50)

# 10 sample customer records
test_data = pd.DataFrame([
    # 1 — Loyal customer (likely No churn)
    {"gender":"female","SeniorCitizen":0,"Partner":"yes","Dependents":"yes","tenure":60,"PhoneService":"yes","MultipleLines":"yes","InternetService":"dsl","OnlineSecurity":"yes","OnlineBackup":"yes","DeviceProtection":"yes","TechSupport":"yes","StreamingTV":"yes","StreamingMovies":"yes","Contract":"two year","PaperlessBilling":"no","PaymentMethod":"bank transfer (automatic)","MonthlyCharges":70,"TotalCharges":4200},
    # 2 — High risk (likely Yes churn)
    {"gender":"male","SeniorCitizen":1,"Partner":"no","Dependents":"no","tenure":2,"PhoneService":"yes","MultipleLines":"no","InternetService":"fiber optic","OnlineSecurity":"no","OnlineBackup":"no","DeviceProtection":"no","TechSupport":"no","StreamingTV":"yes","StreamingMovies":"yes","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"electronic check","MonthlyCharges":95,"TotalCharges":190},
    # 3
    {"gender":"female","SeniorCitizen":0,"Partner":"no","Dependents":"no","tenure":5,"PhoneService":"yes","MultipleLines":"no","InternetService":"fiber optic","OnlineSecurity":"no","OnlineBackup":"yes","DeviceProtection":"no","TechSupport":"no","StreamingTV":"yes","StreamingMovies":"yes","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"electronic check","MonthlyCharges":85,"TotalCharges":425},
    # 4
    {"gender":"male","SeniorCitizen":0,"Partner":"yes","Dependents":"yes","tenure":45,"PhoneService":"yes","MultipleLines":"yes","InternetService":"dsl","OnlineSecurity":"yes","OnlineBackup":"yes","DeviceProtection":"yes","TechSupport":"yes","StreamingTV":"no","StreamingMovies":"no","Contract":"one year","PaperlessBilling":"no","PaymentMethod":"credit card (automatic)","MonthlyCharges":65,"TotalCharges":2925},
    # 5
    {"gender":"female","SeniorCitizen":1,"Partner":"no","Dependents":"no","tenure":1,"PhoneService":"yes","MultipleLines":"no","InternetService":"fiber optic","OnlineSecurity":"no","OnlineBackup":"no","DeviceProtection":"no","TechSupport":"no","StreamingTV":"yes","StreamingMovies":"yes","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"electronic check","MonthlyCharges":99,"TotalCharges":99},
    # 6
    {"gender":"male","SeniorCitizen":0,"Partner":"yes","Dependents":"no","tenure":30,"PhoneService":"yes","MultipleLines":"yes","InternetService":"dsl","OnlineSecurity":"yes","OnlineBackup":"yes","DeviceProtection":"yes","TechSupport":"yes","StreamingTV":"yes","StreamingMovies":"no","Contract":"two year","PaperlessBilling":"no","PaymentMethod":"bank transfer (automatic)","MonthlyCharges":75,"TotalCharges":2250},
    # 7
    {"gender":"female","SeniorCitizen":0,"Partner":"no","Dependents":"no","tenure":12,"PhoneService":"yes","MultipleLines":"no","InternetService":"dsl","OnlineSecurity":"no","OnlineBackup":"no","DeviceProtection":"no","TechSupport":"no","StreamingTV":"no","StreamingMovies":"no","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"mailed check","MonthlyCharges":50,"TotalCharges":600},
    # 8
    {"gender":"male","SeniorCitizen":1,"Partner":"yes","Dependents":"no","tenure":8,"PhoneService":"yes","MultipleLines":"yes","InternetService":"fiber optic","OnlineSecurity":"no","OnlineBackup":"yes","DeviceProtection":"no","TechSupport":"no","StreamingTV":"yes","StreamingMovies":"yes","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"electronic check","MonthlyCharges":90,"TotalCharges":720},
    # 9
    {"gender":"female","SeniorCitizen":0,"Partner":"yes","Dependents":"yes","tenure":72,"PhoneService":"yes","MultipleLines":"yes","InternetService":"dsl","OnlineSecurity":"yes","OnlineBackup":"yes","DeviceProtection":"yes","TechSupport":"yes","StreamingTV":"yes","StreamingMovies":"yes","Contract":"two year","PaperlessBilling":"no","PaymentMethod":"credit card (automatic)","MonthlyCharges":80,"TotalCharges":5760},
    # 10
    {"gender":"male","SeniorCitizen":0,"Partner":"no","Dependents":"no","tenure":3,"PhoneService":"yes","MultipleLines":"no","InternetService":"fiber optic","OnlineSecurity":"no","OnlineBackup":"no","DeviceProtection":"no","TechSupport":"no","StreamingTV":"yes","StreamingMovies":"yes","Contract":"month-to-month","PaperlessBilling":"yes","PaymentMethod":"electronic check","MonthlyCharges":92,"TotalCharges":276}
])

# Binary encoding
binary_map     = {"yes": 1, "no": 0, "male": 1, "female": 0}
binary_columns = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_columns:
    test_data[col] = test_data[col].map(binary_map)

# One-hot encoding
test_data = pd.get_dummies(test_data)

# Align with training features
for col in feature_columns:
    if col not in test_data.columns:
        test_data[col] = 0
test_data = test_data[feature_columns]

# Scale and predict using optimal threshold
scaled        = scaler.transform(test_data)
probabilities = best_model.predict_proba(scaled)[:, 1]
predictions   = ["Yes" if p > best_threshold else "No" for p in probabilities]

# Print results
print()
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    risk = "🔴 HIGH RISK" if pred == "Yes" else "🟢 LOW RISK"
    print(f"  Customer {i+1:02d} | Churn: {pred} | Probability: {round(prob, 4)} | {risk}")

print("\n✅ All evaluations completed successfully.")
print("\n📊 Plots saved in 'evaluate/' folder:")
print("   - *_confusion_matrix.png        (per model)")
print("   - roc_curve_comparison.png")
print("   - precision_recall_comparison.png")
print("   - accuracy_comparison.png")
print("   - metrics_heatmap.png")
print("   - f1_vs_threshold.png")
print("   - churn_probability_distribution.png")
print("   - feature_importance_rf.png")
print("   - feature_importance_xgb.png")
