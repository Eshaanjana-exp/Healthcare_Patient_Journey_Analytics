
import os
import sqlite3
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "database", "healthcare.db")

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "machine_learning_outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

conn = sqlite3.connect(DB_PATH)

patients = pd.read_sql_query(
    "SELECT * FROM patients", conn
)

treatments = pd.read_sql_query(
    "SELECT * FROM treatments", conn
)

followups = pd.read_sql_query(
    "SELECT * FROM followups", conn
)

conn.close()

# --------------------------------------------------
# 3. AGGREGATE FOLLOW-UP DATA
# --------------------------------------------------

followup_patient = followups.groupby("patient_id").agg(
    mean_hba1c=("hba1c", "mean"),
    mean_adherence=("adherence_score", "mean"),
    completed_visits=(
        "visit_completed",
        lambda x: (x == "Yes").sum()
    ),
    total_visits=("visit_completed", "count")
).reset_index()

followup_patient["completion_rate"] = (
    followup_patient["completed_visits"]
    / followup_patient["total_visits"]
)

# --------------------------------------------------
# 4. MERGE DATASETS
# --------------------------------------------------

data = patients.merge(
    treatments,
    on="patient_id",
    how="inner"
)

data = data.merge(
    followup_patient,
    on="patient_id",
    how="left"
)

# --------------------------------------------------
# 5. CREATE TARGET VARIABLE
# --------------------------------------------------

# 1 = Discontinued treatment
# 0 = Ongoing treatment
#
# Patients who never started treatment are excluded
# because they cannot be labelled as discontinued.

data = data[
    data["treatment_status"].isin(["Ongoing", "Discontinued"])
].copy()

data["discontinued"] = (
    data["treatment_status"] == "Discontinued"
).astype(int)

print("\nTarget distribution:")
print(data["discontinued"].value_counts())

# --------------------------------------------------
# 6. FEATURE ENGINEERING
# --------------------------------------------------

data["diagnosis_date"] = pd.to_datetime(
    data["diagnosis_date"], errors="coerce"
)

data["treatment_start_date"] = pd.to_datetime(
    data["treatment_start_date"], errors="coerce"
)

data["treatment_delay_days"] = (
    data["treatment_start_date"] - data["diagnosis_date"]
).dt.days

# Use only features that could be known at or near
# treatment initiation.
#
# Do NOT use discontinuation_date or treatment_status
# as model inputs because they reveal the target.

feature_columns = [
    "age",
    "gender",
    "region",
    "risk_category",
    "treatment_type",
    "treatment_delay_days"
]

X = data[feature_columns].copy()
y = data["discontinued"]

# --------------------------------------------------
# 7. DEFINE NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

numeric_features = [
    "age",
    "treatment_delay_days"
]

categorical_features = [
    "gender",
    "region",
    "risk_category",
    "treatment_type"
]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)

# --------------------------------------------------
# 8. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 9. BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

# --------------------------------------------------
# 10. TRAIN MODEL
# --------------------------------------------------

model.fit(X_train, y_train)

print("\nModel training completed.")

# --------------------------------------------------
# 11. PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 12. EVALUATE MODEL
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

if len(np.unique(y_test)) == 2:
    auc = roc_auc_score(y_test, y_probability)
else:
    auc = np.nan

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        auc
    ]
})

print("\nMODEL PERFORMANCE")
print(metrics)

metrics.to_csv(
    os.path.join(OUTPUT_DIR, "model_metrics.csv"),
    index=False
)

# --------------------------------------------------
# 13. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ongoing", "Discontinued"]
)

disp.plot()
plt.title("Treatment Discontinuation - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 14. ROC CURVE
# --------------------------------------------------

if len(np.unique(y_test)) == 2:

    RocCurveDisplay.from_predictions(
        y_test,
        y_probability
    )

    plt.title("ROC Curve - Treatment Discontinuation")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "roc_curve.png"),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 15. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_test,
    y_pred,
    target_names=["Ongoing", "Discontinued"],
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w"
) as file:
    file.write(report)

# --------------------------------------------------
# 16. SAVE TEST PREDICTIONS
# --------------------------------------------------

prediction_results = X_test.copy()

prediction_results["actual_discontinued"] = y_test.values
prediction_results["predicted_discontinued"] = y_pred
prediction_results["discontinuation_probability"] = y_probability

prediction_results.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

# --------------------------------------------------
# 17. FINAL MESSAGE
# --------------------------------------------------

print("\nMachine learning analysis completed!")
print("Output folder:", OUTPUT_DIR)
