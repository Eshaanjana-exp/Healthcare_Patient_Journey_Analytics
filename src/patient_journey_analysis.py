
import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "database", "healthcare.db")

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "patient_journey_outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATABASE TABLES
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
# 3. CREATE PATIENT-LEVEL FOLLOW-UP DATA
# --------------------------------------------------

followup_summary = followups.groupby("patient_id").agg(
    total_visits=("followup_id", "count"),
    completed_visits=(
        "visit_completed",
        lambda x: (x == "Yes").sum()
    ),
    average_adherence=("adherence_score", "mean"),
    average_hba1c=("hba1c", "mean")
).reset_index()

followup_summary["completion_rate"] = (
    followup_summary["completed_visits"]
    / followup_summary["total_visits"]
) * 100

# --------------------------------------------------
# 4. COMBINE ALL DATA
# --------------------------------------------------

data = patients.merge(
    treatments,
    on="patient_id",
    how="left"
)

data = data.merge(
    followup_summary,
    on="patient_id",
    how="left"
)

data["treatment_started"] = data[
    "treatment_status"
].isin(["Ongoing", "Discontinued"])

data["treatment_discontinued"] = (
    data["treatment_status"] == "Discontinued"
)

data["treatment_delay_days"] = (
    pd.to_datetime(data["treatment_start_date"])
    - pd.to_datetime(data["diagnosis_date"])
).dt.days

# --------------------------------------------------
# 5. PATIENT JOURNEY FUNNEL
# --------------------------------------------------

total_patients = len(data)

diagnosed_patients = data["diagnosis_date"].notna().sum()

treatment_started = data["treatment_started"].sum()

ongoing_treatment = (
    data["treatment_status"] == "Ongoing"
).sum()

discontinued_treatment = (
    data["treatment_status"] == "Discontinued"
).sum()

patients_with_followup = data[
    "total_visits"
].notna().sum()

patients_with_completed_visit = data[
    "completed_visits"
].fillna(0).gt(0).sum()

funnel = pd.DataFrame({
    "Journey Stage": [
        "Diagnosed Patients",
        "Started Treatment",
        "Ongoing Treatment",
        "Discontinued Treatment",
        "Patients with Follow-up",
        "Patients with Completed Follow-up"
    ],
    "Patient Count": [
        diagnosed_patients,
        treatment_started,
        ongoing_treatment,
        discontinued_treatment,
        patients_with_followup,
        patients_with_completed_visit
    ]
})

funnel["Percentage of Diagnosed Patients"] = (
    funnel["Patient Count"] / total_patients
) * 100

funnel.to_csv(
    os.path.join(OUTPUT_DIR, "patient_journey_funnel.csv"),
    index=False
)

print("\nPATIENT JOURNEY FUNNEL")
print(funnel)

# Funnel chart
plt.figure(figsize=(10, 6))

plt.barh(
    funnel["Journey Stage"],
    funnel["Patient Count"]
)

plt.xlabel("Number of Patients")
plt.title("Patient Journey Funnel")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "patient_journey_funnel.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 6. TREATMENT ADOPTION ANALYSIS
# --------------------------------------------------

treatment_distribution = (
    data["treatment_type"]
    .value_counts(dropna=False)
    .reset_index()
)

treatment_distribution.columns = [
    "Treatment Type",
    "Patient Count"
]

treatment_distribution["Percentage"] = (
    treatment_distribution["Patient Count"]
    / total_patients
) * 100

treatment_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "treatment_adoption.csv"),
    index=False
)

print("\nTREATMENT ADOPTION")
print(treatment_distribution)

# --------------------------------------------------
# 7. TREATMENT DISCONTINUATION ANALYSIS
# --------------------------------------------------

starters = data[data["treatment_started"]].copy()

if len(starters) > 0:

    discontinuation_rate = (
        starters["treatment_discontinued"].mean()
    ) * 100

else:
    discontinuation_rate = 0

discontinuation_by_treatment = (
    starters.groupby("treatment_type")
    .agg(
        patients=("patient_id", "count"),
        discontinued=("treatment_discontinued", "sum")
    )
    .reset_index()
)

discontinuation_by_treatment["discontinuation_rate"] = (
    discontinuation_by_treatment["discontinued"]
    / discontinuation_by_treatment["patients"]
) * 100

discontinuation_by_treatment.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "discontinuation_by_treatment.csv"
    ),
    index=False
)

print("\nTREATMENT DISCONTINUATION")
print("Overall discontinuation rate:", round(discontinuation_rate, 2))

print(discontinuation_by_treatment)

# --------------------------------------------------
# 8. REGIONAL ANALYSIS
# --------------------------------------------------

regional_analysis = data.groupby("region").agg(
    total_patients=("patient_id", "count"),
    treatment_started=("treatment_started", "sum"),
    discontinued=("treatment_discontinued", "sum"),
    patients_with_followup=("total_visits", "count")
).reset_index()

regional_analysis["treatment_adoption_rate"] = (
    regional_analysis["treatment_started"]
    / regional_analysis["total_patients"]
) * 100

regional_analysis["discontinuation_rate"] = np.where(
    regional_analysis["treatment_started"] > 0,
    regional_analysis["discontinued"]
    / regional_analysis["treatment_started"] * 100,
    0
)

regional_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "regional_analysis.csv"),
    index=False
)

print("\nREGIONAL ANALYSIS")
print(regional_analysis)

# Regional adoption chart
plt.figure(figsize=(8, 5))

plt.bar(
    regional_analysis["region"],
    regional_analysis["treatment_adoption_rate"]
)

plt.ylabel("Treatment Adoption Rate (%)")
plt.xlabel("Region")
plt.title("Regional Treatment Adoption")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "regional_adoption.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. FOLLOW-UP AND ADHERENCE ANALYSIS
# --------------------------------------------------

followup_data = data.dropna(
    subset=["total_visits"]
).copy()

followup_analysis = pd.DataFrame({
    "Metric": [
        "Patients with follow-up",
        "Average visits per patient",
        "Average follow-up completion rate (%)",
        "Average adherence score",
        "Average HbA1c"
    ],
    "Value": [
        len(followup_data),
        followup_data["total_visits"].mean(),
        followup_data["completion_rate"].mean(),
        followup_data["average_adherence"].mean(),
        followup_data["average_hba1c"].mean()
    ]
})

followup_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "followup_analysis.csv"),
    index=False
)

print("\nFOLLOW-UP ANALYSIS")
print(followup_analysis)

# --------------------------------------------------
# 10. PATIENT SEGMENTATION
# --------------------------------------------------

# Illustrative segmentation based on synthetic
# follow-up adherence and completion data.
# These are analytical categories, not clinical labels.

def segment_patient(row):

    if pd.isna(row["average_adherence"]):
        return "No Follow-up Data"

    if (
        row["average_adherence"] >= 80
        and row["completion_rate"] >= 75
    ):
        return "High Engagement"

    elif (
        row["average_adherence"] < 60
        or row["completion_rate"] < 50
    ):
        return "Low Engagement"

    else:
        return "Moderate Engagement"


data["patient_segment"] = data.apply(
    segment_patient,
    axis=1
)

segmentation = (
    data["patient_segment"]
    .value_counts()
    .reset_index()
)

segmentation.columns = [
    "Patient Segment",
    "Patient Count"
]

segmentation["Percentage"] = (
    segmentation["Patient Count"]
    / total_patients
) * 100

segmentation.to_csv(
    os.path.join(OUTPUT_DIR, "patient_segmentation.csv"),
    index=False
)

print("\nPATIENT SEGMENTATION")
print(segmentation)

# Segmentation chart
plt.figure(figsize=(8, 5))

plt.bar(
    segmentation["Patient Segment"],
    segmentation["Patient Count"]
)

plt.ylabel("Patient Count")
plt.title("Patient Engagement Segmentation")
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "patient_segmentation.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. GENERATE BUSINESS INSIGHTS
# --------------------------------------------------

insights = []

adoption_rate = (
    treatment_started / total_patients
) * 100 if total_patients else 0

insights.append(
    f"Treatment initiation: {adoption_rate:.2f}% "
    f"of diagnosed patients started treatment."
)

insights.append(
    f"Treatment discontinuation: {discontinuation_rate:.2f}% "
    f"of patients who started treatment discontinued."
)

if not regional_analysis.empty:

    best_region = regional_analysis.loc[
        regional_analysis["treatment_adoption_rate"].idxmax()
    ]

    lowest_region = regional_analysis.loc[
        regional_analysis["treatment_adoption_rate"].idxmin()
    ]

    insights.append(
        f"{best_region['region']} had the highest treatment "
        f"adoption rate ({best_region['treatment_adoption_rate']:.2f}%)."
    )

    insights.append(
        f"{lowest_region['region']} had the lowest treatment "
        f"adoption rate ({lowest_region['treatment_adoption_rate']:.2f}%)."
    )

if not segmentation.empty:

    largest_segment = segmentation.iloc[0]

    insights.append(
        f"The largest engagement segment was "
        f"{largest_segment['Patient Segment']} "
        f"({largest_segment['Patient Count']} patients)."
    )

insights.append(
    "These observations describe the synthetic dataset and "
    "should not be interpreted as real-world clinical evidence."
)

insight_df = pd.DataFrame({
    "Business Insight": insights
})

insight_df.to_csv(
    os.path.join(OUTPUT_DIR, "business_insights.csv"),
    index=False
)

print("\nGENERATED BUSINESS INSIGHTS")

for insight in insights:
    print("-", insight)

# --------------------------------------------------
# 12. SAVE MASTER ANALYSIS DATA
# --------------------------------------------------

data.to_csv(
    os.path.join(OUTPUT_DIR, "patient_journey_master.csv"),
    index=False
)

print("\n---------------------------------------")
print("PATIENT JOURNEY ANALYSIS COMPLETED")
print("Output folder:", OUTPUT_DIR)
print("---------------------------------------")
