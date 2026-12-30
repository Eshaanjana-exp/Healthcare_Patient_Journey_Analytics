
import pandas as pd
import numpy as np
import sqlite3
import os

from scipy import stats

# --------------------------------------------------
# 1. PATHS AND DATABASE CONNECTION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "database", "healthcare.db")

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "processed", "statistical_outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

conn = sqlite3.connect(DB_PATH)

# --------------------------------------------------
# 2. LOAD DATA FROM DATABASE
# --------------------------------------------------

patients = pd.read_sql_query("SELECT * FROM patients", conn)

treatments = pd.read_sql_query("SELECT * FROM treatments", conn)

followups = pd.read_sql_query("SELECT * FROM followups", conn)

conn.close()

print("\nData loaded successfully.")
print("Patients:", patients.shape)
print("Treatments:", treatments.shape)
print("Follow-ups:", followups.shape)

# --------------------------------------------------
# 3. PATIENT-LEVEL FOLLOW-UP DATA
# --------------------------------------------------

# Multiple visits per patient are aggregated so that
# each patient contributes only one row to comparisons.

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
) * 100

# --------------------------------------------------
# 4. COMBINE PATIENT, TREATMENT AND FOLLOW-UP DATA
# --------------------------------------------------

data = patients.merge(
    treatments,
    on="patient_id",
    how="left"
)

data = data.merge(
    followup_patient,
    on="patient_id",
    how="left"
)

data["started_treatment"] = data["treatment_status"].isin(
    ["Ongoing", "Discontinued"]
)

data["treatment_delay_days"] = (
    pd.to_datetime(data["treatment_start_date"])
    - pd.to_datetime(data["diagnosis_date"])
).dt.days

print("\nCombined patient-level dataset:")
print(data.head())

data.to_csv(
    os.path.join(OUTPUT_DIR, "patient_level_analysis.csv"),
    index=False
)

# --------------------------------------------------
# 5. DESCRIPTIVE STATISTICS
# --------------------------------------------------

numeric_columns = [
    "age",
    "mean_hba1c",
    "mean_adherence",
    "completion_rate",
    "treatment_delay_days"
]

descriptive = data[numeric_columns].describe().T

descriptive.to_csv(
    os.path.join(OUTPUT_DIR, "descriptive_statistics.csv")
)

print("\nDESCRIPTIVE STATISTICS")
print(descriptive)

# --------------------------------------------------
# 6. CONFIDENCE INTERVAL FOR TREATMENT DELAY
# --------------------------------------------------

delays = data.loc[
    data["started_treatment"],
    "treatment_delay_days"
].dropna()

confidence_results = []

if len(delays) > 1:
    mean_delay = delays.mean()
    standard_error = stats.sem(delays)

    lower, upper = stats.t.interval(
        confidence=0.95,
        df=len(delays) - 1,
        loc=mean_delay,
        scale=standard_error
    )

    confidence_results.append({
        "metric": "Mean treatment delay (days)",
        "sample_size": len(delays),
        "mean": mean_delay,
        "lower_95_CI": lower,
        "upper_95_CI": upper
    })

confidence_df = pd.DataFrame(confidence_results)

confidence_df.to_csv(
    os.path.join(OUTPUT_DIR, "confidence_intervals.csv"),
    index=False
)

print("\n95% CONFIDENCE INTERVAL")
print(confidence_df)

# --------------------------------------------------
# 7. HYPOTHESIS TEST 1:
# REGION VS TREATMENT INITIATION
# --------------------------------------------------

contingency_table = pd.crosstab(
    data["region"],
    data["started_treatment"]
)

chi2, p_value, dof, expected = stats.chi2_contingency(
    contingency_table
)

chi_square_result = {
    "test": "Chi-square test: Region vs Treatment Initiation",
    "chi_square_statistic": chi2,
    "degrees_of_freedom": dof,
    "p_value": p_value,
    "interpretation": (
        "Statistically significant association"
        if p_value < 0.05
        else "No statistically significant association"
    )
}

print("\nCHI-SQUARE TEST")
print(contingency_table)
print(chi_square_result)

# --------------------------------------------------
# 8. HYPOTHESIS TEST 2:
# ADHERENCE: ONGOING VS DISCONTINUED
# --------------------------------------------------

comparison_data = data[
    data["treatment_status"].isin(["Ongoing", "Discontinued"])
].dropna(subset=["mean_adherence"])

ongoing = comparison_data.loc[
    comparison_data["treatment_status"] == "Ongoing",
    "mean_adherence"
]

discontinued = comparison_data.loc[
    comparison_data["treatment_status"] == "Discontinued",
    "mean_adherence"
]

if len(ongoing) > 1 and len(discontinued) > 1:

    t_stat, t_p_value = stats.ttest_ind(
        ongoing,
        discontinued,
        equal_var=False
    )

    t_test_result = {
        "test": "Welch t-test: Adherence by Treatment Status",
        "ongoing_mean_adherence": ongoing.mean(),
        "discontinued_mean_adherence": discontinued.mean(),
        "t_statistic": t_stat,
        "p_value": t_p_value,
        "interpretation": (
            "Statistically significant difference"
            if t_p_value < 0.05
            else "No statistically significant difference"
        )
    }

else:
    t_test_result = {
        "test": "Welch t-test: Adherence by Treatment Status",
        "interpretation": "Insufficient observations for comparison"
    }

print("\nWELCH T-TEST")
print(t_test_result)

# --------------------------------------------------
# 9. CORRELATION:
# ADHERENCE VS HbA1c
# --------------------------------------------------

correlation_data = data[
    ["mean_adherence", "mean_hba1c"]
].dropna()

if len(correlation_data) > 1:

    correlation, correlation_p = stats.pearsonr(
        correlation_data["mean_adherence"],
        correlation_data["mean_hba1c"]
    )

    correlation_result = {
        "variables": "Mean adherence vs Mean HbA1c",
        "pearson_correlation": correlation,
        "p_value": correlation_p
    }

else:
    correlation_result = {
        "variables": "Mean adherence vs Mean HbA1c",
        "pearson_correlation": np.nan,
        "p_value": np.nan
    }

print("\nCORRELATION ANALYSIS")
print(correlation_result)

# --------------------------------------------------
# 10. SAVE ALL HYPOTHESIS TEST RESULTS
# --------------------------------------------------

hypothesis_results = pd.DataFrame([
    chi_square_result,
    t_test_result
])

hypothesis_results.to_csv(
    os.path.join(OUTPUT_DIR, "hypothesis_test_results.csv"),
    index=False
)

correlation_df = pd.DataFrame([correlation_result])

correlation_df.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_results.csv"),
    index=False
)

# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

summary = {
    "total_patients": len(data),
    "patients_started_treatment": int(data["started_treatment"].sum()),
    "treatment_initiation_percentage": round(
        data["started_treatment"].mean() * 100, 2
    ),
    "average_age": round(data["age"].mean(), 2),
    "average_treatment_delay_days": round(delays.mean(), 2),
    "average_hba1c": round(data["mean_hba1c"].mean(), 2),
    "average_adherence": round(data["mean_adherence"].mean(), 2)
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "statistical_summary.csv"),
    index=False
)

print("\nFINAL STATISTICAL SUMMARY")
print(summary_df)

print("\nStatistical analysis completed successfully!")
print("Output folder:", OUTPUT_DIR)
