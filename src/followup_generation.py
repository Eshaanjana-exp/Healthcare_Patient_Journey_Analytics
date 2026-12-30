
import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

patients = pd.read_csv(
    "data/raw/patients.csv",
    parse_dates=["diagnosis_date"]
)

treatments = pd.read_csv(
    "data/raw/treatments.csv",
    parse_dates=["treatment_start_date"]
)

followups = []

for _, patient in patients.iterrows():

    # Generate 1–4 follow-up visits
    visits = random.randint(1, 4)

    for visit_no in range(1, visits + 1):

        visit_date = (
            patient["diagnosis_date"]
            + pd.Timedelta(days=90 * visit_no)
        )

        followups.append({

            "patient_id": patient["patient_id"],

            "visit_number": visit_no,

            "followup_date": visit_date,

            "hba1c": round(
                np.random.uniform(6.0, 11.0), 2
            ),

            "adherence_score": random.randint(40, 100),

            "visit_completed": random.choice(
                ["Yes", "Yes", "Yes", "No"]
            )
        })

followup_df = pd.DataFrame(followups)

followup_df.to_csv(
    "data/raw/followups.csv",
    index=False
)

print("Follow-up dataset generated!")
print(followup_df.head())
