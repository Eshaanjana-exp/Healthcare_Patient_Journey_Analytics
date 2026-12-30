
import pandas as pd
import numpy as np

# Load datasets
patients = pd.read_csv("data/raw/patients.csv")
treatments = pd.read_csv("data/raw/treatments.csv")
followups = pd.read_csv("data/raw/followups.csv")

# Inspect patient data
print("\nPATIENT DATA")
print("Shape:", patients.shape)
print(patients.info())
print("\nMissing values:")
print(patients.isnull().sum())

# Inspect treatment data
print("\nTREATMENT DATA")
print("Shape:", treatments.shape)
print(treatments.info())
print("\nMissing values:")
print(treatments.isnull().sum())

# Inspect follow-up data
print("\nFOLLOW-UP DATA")
print("Shape:", followups.shape)
print(followups.info())
print("\nMissing values:")
print(followups.isnull().sum())


# Check duplicate patient IDs
print("Duplicate patient records:",
      patients["patient_id"].duplicated().sum())

print("Duplicate treatment records:",
      treatments["patient_id"].duplicated().sum())

# Follow-up records can contain multiple visits.
# Therefore, check duplicates using patient ID + visit number.

print("Duplicate follow-up records:",
      followups.duplicated(
          subset=["patient_id", "visit_number"]
      ).sum())

# Remove exact duplicate records
patients = patients.drop_duplicates()

treatments = treatments.drop_duplicates()

followups = followups.drop_duplicates()

# Patient and treatment tables should have one row per patient.
patients = patients.drop_duplicates(
    subset="patient_id",
    keep="first"
)

treatments = treatments.drop_duplicates(
    subset="patient_id",
    keep="first"
)

print("Duplicates handled.")


# Patient dataset

patients["age"] = pd.to_numeric(
    patients["age"], errors="coerce"
)

patients["age"] = patients["age"].fillna(
    patients["age"].median()
)

patients["gender"] = patients["gender"].fillna(
    "Unknown"
)

patients["region"] = patients["region"].fillna(
    "Unknown"
)

# Treatment dataset

treatments["treatment_type"] = (
    treatments["treatment_type"].fillna("Unknown")
)

treatments["treatment_status"] = (
    treatments["treatment_status"].fillna("Unknown")
)

# Follow-up dataset

# Do not fill missing HbA1c with an arbitrary number.
# Keep it missing for transparent clinical analysis.

followups["visit_completed"] = (
    followups["visit_completed"].fillna("Unknown")
)

print("Missing-value handling completed.")


# Standardise gender
patients["gender"] = (
    patients["gender"]
    .astype(str)
    .str.strip()
    .str.title()
)

# Standardise region
patients["region"] = (
    patients["region"]
    .astype(str)
    .str.strip()
    .str.title()
)

# Standardise treatment status
treatments["treatment_status"] = (
    treatments["treatment_status"]
    .astype(str)
    .str.strip()
    .str.title()
)

# Standardise treatment type
treatments["treatment_type"] = (
    treatments["treatment_type"]
    .astype(str)
    .str.strip()
)

print("Standardisation completed.")

# Convert date columns

patients["diagnosis_date"] = pd.to_datetime(
    patients["diagnosis_date"], errors="coerce"
)

treatments["treatment_start_date"] = pd.to_datetime(
    treatments["treatment_start_date"], errors="coerce"
)

treatments["discontinuation_date"] = pd.to_datetime(
    treatments["discontinuation_date"], errors="coerce"
)

followups["followup_date"] = pd.to_datetime(
    followups["followup_date"], errors="coerce"
)

# Check invalid patient ages
invalid_age = ~patients["age"].between(0, 120)

print("Invalid ages:", invalid_age.sum())

# Check treatment start before diagnosis
treatment_check = treatments.merge(
    patients[["patient_id", "diagnosis_date"]],
    on="patient_id",
    how="left"
)

invalid_treatment_dates = (
    treatment_check["treatment_start_date"]
    < treatment_check["diagnosis_date"]
)

print(
    "Invalid treatment dates:",
    invalid_treatment_dates.sum()
)

# Check discontinuation before treatment start
invalid_discontinuation = (
    treatments["discontinuation_date"]
    < treatments["treatment_start_date"]
)

print(
    "Invalid discontinuation dates:",
    invalid_discontinuation.sum()
)

# Check follow-up dates before diagnosis
followup_check = followups.merge(
    patients[["patient_id", "diagnosis_date"]],
    on="patient_id",
    how="left"
)

invalid_followup_dates = (
    followup_check["followup_date"]
    < followup_check["diagnosis_date"]
)

print(
    "Invalid follow-up dates:",
    invalid_followup_dates.sum()
)

# Validate clinical measurements
print(
    "Invalid HbA1c:",
    (~followups["hba1c"].between(0, 20)).sum()
)

print(
    "Invalid adherence scores:",
    (~followups["adherence_score"].between(0, 100)).sum()
)

import os

# Create processed directory
os.makedirs("data/processed", exist_ok=True)

# Save cleaned datasets
patients.to_csv(
    "data/processed/patients_clean.csv",
    index=False
)

treatments.to_csv(
    "data/processed/treatments_clean.csv",
    index=False
)

followups.to_csv(
    "data/processed/followups_clean.csv",
    index=False
)

print("All cleaned datasets saved successfully!")

# Data quality report

datasets = {
    "Patients": patients,
    "Treatments": treatments,
    "Followups": followups
}

print("\n========== DATA QUALITY REPORT ==========")

for name, df in datasets.items():

    print(f"\nDataset: {name}")

    print("Total records:", len(df))

    print("Total columns:", len(df.columns))

    print("Missing values:", df.isnull().sum().sum())

    print("Duplicate rows:", df.duplicated().sum())

    print("Column names:", list(df.columns))

# Check patient ID relationships

patient_ids = set(patients["patient_id"])

treatment_ids = set(treatments["patient_id"])

followup_ids = set(followups["patient_id"])

print("\n========== RELATIONSHIP CHECK ==========")

print(
    "Treatment IDs without patient:",
    len(treatment_ids - patient_ids)
)

print(
    "Follow-up IDs without patient:",
    len(followup_ids - patient_ids)
)

print("\nData quality inspection completed.")
