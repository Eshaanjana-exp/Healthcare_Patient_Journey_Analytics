
import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

# Load patient dataset
patients = pd.read_csv(
    "data/raw/patients.csv",
    parse_dates=["diagnosis_date"]
)

treatments = []

treatment_options = [
    "Metformin",
    "SGLT2 Inhibitor",
    "DPP-4 Inhibitor",
    "Combination Therapy"
]

for _, patient in patients.iterrows():

    # 65% of patients start treatment
    started = random.random() < 0.65

    if not started:
        treatments.append({
            "patient_id": patient["patient_id"],
            "treatment_type": "None",
            "treatment_start_date": pd.NaT,
            "treatment_status": "Not Started",
            "discontinuation_date": pd.NaT
        })
        continue

    treatment = random.choice(treatment_options)

    # Treatment begins 1–90 days after diagnosis
    delay = random.randint(1, 90)

    start_date = (
        patient["diagnosis_date"]
        + pd.Timedelta(days=delay)
    )

    # Some patients discontinue treatment
    discontinued = random.random() < 0.20

    if discontinued:
        status = "Discontinued"

        discontinuation_date = (
            start_date
            + pd.Timedelta(days=random.randint(30, 180))
        )

    else:
        status = "Ongoing"
        discontinuation_date = pd.NaT

    treatments.append({
        "patient_id": patient["patient_id"],
        "treatment_type": treatment,
        "treatment_start_date": start_date,
        "treatment_status": status,
        "discontinuation_date": discontinuation_date
    })

treatment_df = pd.DataFrame(treatments)

treatment_df.to_csv(
    "data/raw/treatments.csv",
    index=False
)

print("Treatment dataset generated!")
print(treatment_df.head())
