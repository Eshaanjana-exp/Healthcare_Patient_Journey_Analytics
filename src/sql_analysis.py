
import sqlite3
import pandas as pd
import os

# ==========================================
# 1. DATABASE CONNECTION
# ==========================================

DB_PATH = "database/healthcare.db"

OUTPUT_DIR = "data/processed/sql_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

conn = sqlite3.connect(DB_PATH)

conn.execute("PRAGMA foreign_keys = ON")

print("=" * 60)
print("HEALTHCARE PATIENT JOURNEY - SQL ANALYSIS")
print("=" * 60)


# ==========================================
# 2. DEFINE SQL QUERIES
# ==========================================

queries = {

    # QUERY 1: Total patients by region
    "regional_patients": """

    SELECT
        region,
        COUNT(patient_id) AS total_patients

    FROM patients

    GROUP BY region

    ORDER BY total_patients DESC;

    """,

    # QUERY 2: Patient treatment status
    "treatment_status": """

    SELECT
        treatment_status,
        COUNT(patient_id) AS total_patients

    FROM treatments

    GROUP BY treatment_status

    ORDER BY total_patients DESC;

    """,

    # QUERY 3: Treatment adoption rate
    "treatment_adoption": """

    SELECT

        COUNT(*) AS total_patients,

        SUM(
            CASE
                WHEN treatment_status IN (
                    'Ongoing',
                    'Discontinued'
                )
                THEN 1
                ELSE 0
            END
        ) AS treated_patients,

        ROUND(
            100.0 * SUM(
                CASE
                    WHEN treatment_status IN (
                        'Ongoing',
                        'Discontinued'
                    )
                    THEN 1
                    ELSE 0
                END
            ) / COUNT(*),
            2
        ) AS adoption_rate

    FROM treatments;

    """,

    # QUERY 4: Treatment type distribution
    "treatment_distribution": """

    SELECT

        treatment_type,

        COUNT(*) AS total_patients

    FROM treatments

    WHERE treatment_status IN (
        'Ongoing',
        'Discontinued'
    )

    GROUP BY treatment_type

    ORDER BY total_patients DESC;

    """,

    # QUERY 5: Treatment discontinuation rate
    "discontinuation_analysis": """

    SELECT

        COUNT(*) AS started_patients,

        SUM(
            CASE
                WHEN treatment_status = 'Discontinued'
                THEN 1
                ELSE 0
            END
        ) AS discontinued_patients,

        ROUND(
            100.0 * SUM(
                CASE
                    WHEN treatment_status = 'Discontinued'
                    THEN 1
                    ELSE 0
                END
            ) / COUNT(*),
            2
        ) AS discontinuation_rate

    FROM treatments

    WHERE treatment_status IN (
        'Ongoing',
        'Discontinued'
    );

    """,

    # QUERY 6: Regional treatment adoption
    "regional_adoption": """

    SELECT

        p.region,

        COUNT(p.patient_id) AS total_patients,

        SUM(
            CASE
                WHEN t.treatment_status IN (
                    'Ongoing',
                    'Discontinued'
                )
                THEN 1
                ELSE 0
            END
        ) AS treated_patients,

        ROUND(
            100.0 * SUM(
                CASE
                    WHEN t.treatment_status IN (
                        'Ongoing',
                        'Discontinued'
                    )
                    THEN 1
                    ELSE 0
                END
            ) / COUNT(p.patient_id),
            2
        ) AS adoption_rate

    FROM patients p

    LEFT JOIN treatments t

    ON p.patient_id = t.patient_id

    GROUP BY p.region

    ORDER BY adoption_rate DESC;

    """,

    # QUERY 7: Average patient age by region
    "age_by_region": """

    SELECT

        region,

        ROUND(AVG(age), 2) AS average_age,

        MIN(age) AS minimum_age,

        MAX(age) AS maximum_age,

        COUNT(*) AS patient_count

    FROM patients

    GROUP BY region;

    """,

    # QUERY 8: Treatment initiation delay
    "treatment_delay": """

    SELECT

        p.patient_id,

        p.region,

        p.age,

        t.treatment_type,

        CAST(
            julianday(t.treatment_start_date)
            - julianday(p.diagnosis_date)
            AS INTEGER
        ) AS treatment_delay_days

    FROM patients p

    INNER JOIN treatments t

    ON p.patient_id = t.patient_id

    WHERE t.treatment_start_date IS NOT NULL

    ORDER BY treatment_delay_days DESC;

    """,

    # QUERY 9: Average treatment delay by region
    "average_delay_by_region": """

    SELECT

        p.region,

        COUNT(*) AS treated_patients,

        ROUND(
            AVG(
                julianday(t.treatment_start_date)
                - julianday(p.diagnosis_date)
            ),
            2
        ) AS average_delay_days

    FROM patients p

    INNER JOIN treatments t

    ON p.patient_id = t.patient_id

    WHERE t.treatment_start_date IS NOT NULL

    GROUP BY p.region

    ORDER BY average_delay_days DESC;

    """,

    # QUERY 10: Follow-up analysis by region
    "followup_analysis": """

    SELECT

        p.region,

        COUNT(f.followup_id) AS total_visits,

        SUM(
            CASE
                WHEN f.visit_completed = 'Yes'
                THEN 1
                ELSE 0
            END
        ) AS completed_visits,

        ROUND(
            100.0 * SUM(
                CASE
                    WHEN f.visit_completed = 'Yes'
                    THEN 1
                    ELSE 0
                END
            ) / NULLIF(COUNT(f.followup_id), 0),
            2
        ) AS completion_rate,

        ROUND(
            AVG(f.adherence_score),
            2
        ) AS average_adherence

    FROM patients p

    LEFT JOIN followups f

    ON p.patient_id = f.patient_id

    GROUP BY p.region;

    """
}


# ==========================================
# 3. EXECUTE ALL QUERIES
# ==========================================

all_results = {}

for query_name, query in queries.items():

    print("\n" + "=" * 60)

    print("ANALYSIS:", query_name.upper())

    print("=" * 60)

    result = pd.read_sql_query(
        query,
        conn
    )

    all_results[query_name] = result

    print(result.to_string(index=False))

    # Export each result
    output_path = os.path.join(
        OUTPUT_DIR,
        query_name + ".csv"
    )

    result.to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)


# ==========================================
# 4. COMBINED BUSINESS SUMMARY
# ==========================================

adoption = all_results["treatment_adoption"]

discontinuation = all_results[
    "discontinuation_analysis"
]

delay = all_results[
    "average_delay_by_region"
]

followup = all_results[
    "followup_analysis"
]

summary = pd.DataFrame({

    "Metric": [

        "Total Patients",

        "Patients Started Treatment",

        "Treatment Adoption Rate (%)",

        "Discontinued Patients",

        "Discontinuation Rate (%)",

        "Average Treatment Delay (Days)",

        "Average Follow-up Completion (%)",

        "Average Adherence Score"

    ],

    "Value": [

        int(adoption.loc[0, "total_patients"]),

        int(adoption.loc[0, "treated_patients"]),

        adoption.loc[0, "adoption_rate"],

        int(discontinuation.loc[
            0, "discontinued_patients"
        ]),

        discontinuation.loc[
            0, "discontinuation_rate"
        ],

        round(
            delay["average_delay_days"].mean(),
            2
        ),

        round(
            followup["completion_rate"].mean(),
            2
        ),

        round(
            followup["average_adherence"].mean(),
            2
        )

    ]

})

print("\n" + "=" * 60)

print("FINAL BUSINESS SUMMARY")

print("=" * 60)

print(summary.to_string(index=False))

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_business_summary.csv"
    ),
    index=False
)


# ==========================================
# 5. CLOSE DATABASE
# ==========================================

conn.close()

print("\n" + "=" * 60)

print("ALL SQL ANALYSES COMPLETED SUCCESSFULLY!")

print("Output folder:", OUTPUT_DIR)

print("=" * 60)
