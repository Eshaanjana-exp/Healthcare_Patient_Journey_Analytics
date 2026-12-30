
import os
import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Healthcare Patient Journey Analytics",
    page_icon="🏥",
    layout="wide"
)

st.title("Healthcare Patient Journey & Treatment Analytics")
st.caption(
    "Synthetic healthcare dataset | Patient journey, "
    "treatment patterns and engagement analytics"
)

# --------------------------------------------------
# 2. DATABASE CONNECTION
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_PATH = os.path.join(
    BASE_DIR, "database", "healthcare.db"
)

@st.cache_data
def load_data():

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

    return patients, treatments, followups


patients, treatments, followups = load_data()

# --------------------------------------------------
# 3. DATA PREPARATION
# --------------------------------------------------

data = patients.merge(
    treatments,
    on="patient_id",
    how="left"
)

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
# 4. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

regions = sorted(data["region"].dropna().unique())

selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions
)

treatment_types = sorted(
    data["treatment_type"].dropna().unique()
)

selected_treatments = st.sidebar.multiselect(
    "Select Treatment Type",
    treatment_types,
    default=treatment_types
)

age_min = int(data["age"].min())
age_max = int(data["age"].max())

selected_age = st.sidebar.slider(
    "Select Age Range",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max)
)

filtered = data[
    (data["region"].isin(selected_regions))
    & (data["treatment_type"].isin(selected_treatments))
    & (data["age"].between(
        selected_age[0],
        selected_age[1]
    ))
].copy()

# --------------------------------------------------
# 5. KPI METRICS
# --------------------------------------------------

total_patients = len(filtered)

treatment_started = filtered[
    "treatment_started"
].sum()

ongoing = (
    filtered["treatment_status"] == "Ongoing"
).sum()

discontinued = (
    filtered["treatment_status"] == "Discontinued"
).sum()

adoption_rate = (
    treatment_started / total_patients * 100
    if total_patients > 0 else 0
)

discontinuation_rate = (
    discontinued / treatment_started * 100
    if treatment_started > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Patients",
    f"{total_patients:,}"
)

col2.metric(
    "Treatment Initiation",
    f"{adoption_rate:.1f}%"
)

col3.metric(
    "Ongoing Treatment",
    f"{ongoing:,}"
)

col4.metric(
    "Discontinuation Rate",
    f"{discontinuation_rate:.1f}%"
)

st.divider()

# --------------------------------------------------
# 6. PATIENT DEMOGRAPHICS
# --------------------------------------------------

st.header("1. Patient Demographics")

col1, col2 = st.columns(2)

with col1:

    age_chart = px.histogram(
        filtered,
        x="age",
        nbins=15,
        title="Patient Age Distribution",
        labels={"age": "Age"}
    )

    st.plotly_chart(
        age_chart,
        use_container_width=True
    )

with col2:

    gender_data = (
        filtered["gender"]
        .value_counts()
        .reset_index()
    )

    gender_data.columns = ["Gender", "Patients"]

    gender_chart = px.pie(
        gender_data,
        names="Gender",
        values="Patients",
        title="Patient Gender Distribution"
    )

    st.plotly_chart(
        gender_chart,
        use_container_width=True
    )

# --------------------------------------------------
# 7. TREATMENT ANALYSIS
# --------------------------------------------------

st.header("2. Treatment Analytics")

col1, col2 = st.columns(2)

with col1:

    treatment_data = (
        filtered["treatment_type"]
        .value_counts()
        .reset_index()
    )

    treatment_data.columns = [
        "Treatment",
        "Patients"
    ]

    treatment_chart = px.bar(
        treatment_data,
        x="Treatment",
        y="Patients",
        title="Treatment Type Distribution",
        text="Patients"
    )

    st.plotly_chart(
        treatment_chart,
        use_container_width=True
    )

with col2:

    status_data = (
        filtered["treatment_status"]
        .value_counts()
        .reset_index()
    )

    status_data.columns = [
        "Treatment Status",
        "Patients"
    ]

    status_chart = px.pie(
        status_data,
        names="Treatment Status",
        values="Patients",
        title="Treatment Status Distribution"
    )

    st.plotly_chart(
        status_chart,
        use_container_width=True
    )

# --------------------------------------------------
# 8. REGIONAL ANALYSIS
# --------------------------------------------------

st.header("3. Regional Treatment Analysis")

regional = filtered.groupby("region").agg(
    total_patients=("patient_id", "count"),
    treatment_started=("treatment_started", "sum"),
    discontinued=("treatment_discontinued", "sum")
).reset_index()

regional["adoption_rate"] = (
    regional["treatment_started"]
    / regional["total_patients"]
) * 100

regional["discontinuation_rate"] = np.where(
    regional["treatment_started"] > 0,
    regional["discontinued"]
    / regional["treatment_started"] * 100,
    0
)

col1, col2 = st.columns(2)

with col1:

    regional_chart = px.bar(
        regional,
        x="region",
        y="adoption_rate",
        title="Regional Treatment Adoption (%)",
        text_auto=".1f"
    )

    st.plotly_chart(
        regional_chart,
        use_container_width=True
    )

with col2:

    discontinuation_chart = px.bar(
        regional,
        x="region",
        y="discontinuation_rate",
        title="Regional Discontinuation (%)",
        text_auto=".1f"
    )

    st.plotly_chart(
        discontinuation_chart,
        use_container_width=True
    )

st.dataframe(
    regional,
    use_container_width=True,
    hide_index=True
)

# --------------------------------------------------
# 9. FOLLOW-UP ANALYSIS
# --------------------------------------------------

st.header("4. Patient Follow-up and Engagement")

followup_filtered = filtered.dropna(
    subset=["total_visits"]
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Patients with Follow-up",
    len(followup_filtered)
)

col2.metric(
    "Average Adherence",
    f"{followup_filtered['average_adherence'].mean():.1f}"
    if len(followup_filtered) else "N/A"
)

col3.metric(
    "Average Follow-up Completion",
    f"{followup_filtered['completion_rate'].mean():.1f}%"
    if len(followup_filtered) else "N/A"
)

if len(followup_filtered):

    adherence_chart = px.histogram(
        followup_filtered,
        x="average_adherence",
        nbins=15,
        title="Distribution of Average Patient Adherence"
    )

    st.plotly_chart(
        adherence_chart,
        use_container_width=True
    )

# --------------------------------------------------
# 10. PATIENT SEGMENTATION
# --------------------------------------------------

st.header("5. Patient Engagement Segmentation")

def assign_segment(row):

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

    return "Moderate Engagement"


filtered["patient_segment"] = filtered.apply(
    assign_segment,
    axis=1
)

segment_data = (
    filtered["patient_segment"]
    .value_counts()
    .reset_index()
)

segment_data.columns = [
    "Patient Segment",
    "Patients"
]

segment_chart = px.pie(
    segment_data,
    names="Patient Segment",
    values="Patients",
    title="Patient Engagement Segments"
)

st.plotly_chart(
    segment_chart,
    use_container_width=True
)

# --------------------------------------------------
# 11. BUSINESS INSIGHTS
# --------------------------------------------------

st.header("6. Business Insights")

st.write(
    f"- The selected population contains {total_patients} patients."
)

st.write(
    f"- Treatment initiation rate is {adoption_rate:.2f}%."
)

st.write(
    f"- Treatment discontinuation rate among starters "
    f"is {discontinuation_rate:.2f}%."
)

if len(regional):

    highest = regional.loc[
        regional["adoption_rate"].idxmax()
    ]

    lowest = regional.loc[
        regional["adoption_rate"].idxmin()
    ]

    st.write(
        f"- {highest['region']} has the highest observed "
        f"treatment adoption rate ({highest['adoption_rate']:.2f}%)."
    )

    st.write(
        f"- {lowest['region']} has the lowest observed "
        f"treatment adoption rate ({lowest['adoption_rate']:.2f}%)."
    )

st.info(
    "These findings are based on synthetic data created for "
    "demonstration. They are not real-world clinical or "
    "treatment recommendations."
)

# --------------------------------------------------
# 12. DOWNLOAD FILTERED DATA
# --------------------------------------------------

st.header("7. Download Analysis Data")

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Patient Dataset",
    data=csv,
    file_name="filtered_patient_analysis.csv",
    mime="text/csv"
)

st.success("Healthcare analytics dashboard loaded successfully.")
