
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ----------------------------------
# 1. LOAD DATA
# ----------------------------------

patients = pd.read_csv(
    "data/processed/patients_clean.csv",
    parse_dates=["diagnosis_date"]
)

treatments = pd.read_csv(
    "data/processed/treatments_clean.csv",
    parse_dates=[
        "treatment_start_date",
        "discontinuation_date"
    ]
)

followups = pd.read_csv(
    "data/processed/followups_clean.csv",
    parse_dates=["followup_date"]
)

os.makedirs("data/processed/eda_outputs", exist_ok=True)

print("\nDATA LOADED SUCCESSFULLY")

# ----------------------------------
# 2. PATIENT DEMOGRAPHICS
# ----------------------------------

print("\nPATIENT DEMOGRAPHICS")

print("Total patients:", len(patients))

print("\nAge statistics:")
print(patients["age"].describe())

print("\nGender distribution:")
print(patients["gender"].value_counts())

print("\nRegional distribution:")
print(patients["region"].value_counts())

# Age groups
patients["age_group"] = pd.cut(
    patients["age"],
    bins=[24, 34, 44, 54, 64, 120],
    labels=["25-34", "35-44", "45-54", "55-64", "65+"]
)

# Age distribution chart
plt.figure(figsize=(8, 5))

sns.histplot(
    data=patients,
    x="age",
    bins=15,
    kde=True
)

plt.title("Patient Age Distribution")
plt.tight_layout()

plt.savefig(
    "data/processed/eda_outputs/age_distribution.png"
)

plt.close()

# ----------------------------------
# 3. TREATMENT ANALYSIS
# ----------------------------------

print("\nTREATMENT ANALYSIS")

status_counts = treatments[
    "treatment_status"
].value_counts()

print(status_counts)

total_patients = len(patients)

started = treatments[
    "treatment_status"
].isin(["Ongoing", "Discontinued"]).sum()

not_started = treatments[
    "treatment_status"
].eq("Not Started").sum()

discontinued = treatments[
    "treatment_status"
].eq("Discontinued").sum()

ongoing = treatments[
    "treatment_status"
].eq("Ongoing").sum()

adoption_rate = started / total_patients * 100

discontinuation_rate = (
    discontinued / started * 100 if started else 0
)

print("Adoption rate:", round(adoption_rate, 2), "%")

print(
    "Discontinuation rate:",
    round(discontinuation_rate, 2),
    "%"
)

# Treatment status chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=treatments,
    x="treatment_status",
    order=["Not Started", "Ongoing", "Discontinued"]
)

plt.title("Patient Treatment Status")
plt.tight_layout()

plt.savefig(
    "data/processed/eda_outputs/treatment_status.png"
)

plt.close()

# ----------------------------------
# 4. PATIENT JOURNEY
# ----------------------------------

journey = patients.merge(
    treatments,
    on="patient_id",
    how="left"
)

journey["treatment_delay_days"] = (
    journey["treatment_start_date"]
    - journey["diagnosis_date"]
).dt.days

initiated = journey[
    journey["treatment_start_date"].notna()
]

print("\nPATIENT JOURNEY")

print(
    "Average treatment delay:",
    round(initiated["treatment_delay_days"].mean(), 2),
    "days"
)

# ----------------------------------
# 5. FOLLOW-UP ANALYSIS
# ----------------------------------

completed = (
    followups["visit_completed"] == "Yes"
).sum()

total_visits = len(followups)

completion_rate = (
    completed / total_visits * 100 if total_visits else 0
)

print("\nFOLLOW-UP ANALYSIS")

print("Total visits:", total_visits)

print("Completed visits:", completed)

print(
    "Follow-up completion rate:",
    round(completion_rate, 2),
    "%"
)

print(
    "Average adherence:",
    round(followups["adherence_score"].mean(), 2)
)

# ----------------------------------
# 6. REGIONAL ANALYSIS
# ----------------------------------

regional = patients.merge(
    treatments[["patient_id", "treatment_status"]],
    on="patient_id",
    how="left"
)

regional["started"] = regional[
    "treatment_status"
].isin(["Ongoing", "Discontinued"]).astype(int)

regional_summary = regional.groupby("region").agg(
    total_patients=("patient_id", "count"),
    treated_patients=("started", "sum")
)

regional_summary["adoption_rate"] = (
    regional_summary["treated_patients"]
    / regional_summary["total_patients"] * 100
)

print("\nREGIONAL ADOPTION")

print(regional_summary)

# ----------------------------------
# 7. CORRELATION ANALYSIS
# ----------------------------------

correlation_data = followups[
    ["hba1c", "adherence_score", "visit_number"]
]

correlation = correlation_data.corr()

print("\nCORRELATION MATRIX")

print(correlation)

plt.figure(figsize=(7, 5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Healthcare Data Correlation")

plt.tight_layout()

plt.savefig(
    "data/processed/eda_outputs/correlation.png"
)

plt.close()

# ----------------------------------
# 8. BUSINESS SUMMARY
# ----------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Total Patients",
        "Treatment Adoption (%)",
        "Discontinuation (%)",
        "Average Treatment Delay (Days)",
        "Follow-up Completion (%)",
        "Average Adherence Score"
    ],

    "Value": [
        total_patients,
        round(adoption_rate, 2),
        round(discontinuation_rate, 2),
        round(initiated["treatment_delay_days"].mean(), 2),
        round(completion_rate, 2),
        round(followups["adherence_score"].mean(), 2)
    ]
})

summary.to_csv(
    "data/processed/eda_outputs/business_summary.csv",
    index=False
)

print("\nBUSINESS SUMMARY")

print(summary)

print("\nEDA COMPLETED SUCCESSFULLY!")
