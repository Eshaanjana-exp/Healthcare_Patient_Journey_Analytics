
import pandas as pd
import numpy as np
import random
import os

# Reproducible dataset
np.random.seed(42)
random.seed(42)

# Number of patients
N = 1000

# Create patient IDs
patient_ids = [
    f"P{i:04d}" for i in range(1, N + 1)
]

# Demographic information
patients = pd.DataFrame({
    "patient_id": patient_ids,

    "age": np.random.randint(25, 81, N),

    "gender": np.random.choice(
        ["Male", "Female"],
        N,
        p=[0.52, 0.48]
    ),

    "region": np.random.choice(
        ["North", "South", "East", "West"],
        N
    ),

    "diagnosis_date": pd.to_datetime(
        np.random.choice(
            pd.date_range("2023-01-01", "2025-06-30"),
            N
        )
    )
})

# Disease information
patients["disease"] = "Type 2 Diabetes"

# Risk category (illustrative synthetic classification)
patients["risk_category"] = np.where(
    patients["age"] >= 60,
    "High",
    np.where(patients["age"] >= 45, "Medium", "Low")
)

# Create output directory
os.makedirs("data/raw", exist_ok=True)

# Save dataset
patients.to_csv(
    "data/raw/patients.csv",
    index=False
)

print("Patient dataset generated successfully!")
print(patients.head())
print("Total patients:", len(patients))
