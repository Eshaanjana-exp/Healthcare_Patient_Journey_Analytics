
import sqlite3

conn = sqlite3.connect(
    "database/healthcare.db"
)

cursor = conn.cursor()

cursor.execute("PRAGMA foreign_keys = ON")

# PATIENTS TABLE
cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (

    patient_id TEXT PRIMARY KEY,

    age INTEGER,

    gender TEXT,

    region TEXT,

    diagnosis_date TEXT,

    disease TEXT,

    risk_category TEXT

)
""")

# TREATMENTS TABLE
cursor.execute("""
CREATE TABLE IF NOT EXISTS treatments (

    patient_id TEXT PRIMARY KEY,

    treatment_type TEXT,

    treatment_start_date TEXT,

    treatment_status TEXT,

    discontinuation_date TEXT,

    FOREIGN KEY(patient_id)
    REFERENCES patients(patient_id)

)
""")

# FOLLOWUPS TABLE
cursor.execute("""
CREATE TABLE IF NOT EXISTS followups (

    followup_id INTEGER PRIMARY KEY AUTOINCREMENT,

    patient_id TEXT,

    visit_number INTEGER,

    followup_date TEXT,

    hba1c REAL,

    adherence_score INTEGER,

    visit_completed TEXT,

    FOREIGN KEY(patient_id)
    REFERENCES patients(patient_id),

    UNIQUE(patient_id, visit_number)

)
""")

conn.commit()

print("All three tables created successfully!")

conn.close()
