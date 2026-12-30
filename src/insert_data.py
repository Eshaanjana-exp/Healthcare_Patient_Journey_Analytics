
import pandas as pd
import sqlite3

# Load processed CSV files
patients = pd.read_csv(
    "data/processed/patients_clean.csv"
)

treatments = pd.read_csv(
    "data/processed/treatments_clean.csv"
)

followups = pd.read_csv(
    "data/processed/followups_clean.csv"
)

# Convert missing values into Python None
patients = patients.astype(object).where(
    pd.notna(patients), None
)

treatments = treatments.astype(object).where(
    pd.notna(treatments), None
)

followups = followups.astype(object).where(
    pd.notna(followups), None
)

# Connect to SQLite
conn = sqlite3.connect(
    "database/healthcare.db"
)

# Enable foreign keys
conn.execute("PRAGMA foreign_keys = ON")

# Insert patient records
patients.to_sql(
    "patients",
    conn,
    if_exists="append",
    index=False
)

# Insert treatment records
treatments.to_sql(
    "treatments",
    conn,
    if_exists="append",
    index=False
)

# Insert follow-up records
followups.to_sql(
    "followups",
    conn,
    if_exists="append",
    index=False
)

conn.commit()

print("All datasets inserted successfully!")

conn.close()
