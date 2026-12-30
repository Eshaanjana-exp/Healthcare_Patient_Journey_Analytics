# Healthcare Patient Journey and Treatment Analytics Platform

## Project Overview

The Healthcare Patient Journey and Treatment Analytics Platform is an end-to-end healthcare analytics project designed to analyse patient demographics, treatment initiation, treatment discontinuation, follow-up engagement and regional treatment patterns.

The project uses a synthetic Type 2 Diabetes patient dataset to demonstrate how healthcare data can be transformed into meaningful analytical insights using Python, SQL, statistical analysis, machine learning and interactive dashboards.

## Business Problem

Healthcare organisations need to understand how patients move through different stages of their treatment journey.

Key analytical questions include:

- How many diagnosed patients initiate treatment?
- What proportion of patients discontinue treatment?
- Which treatment types are most commonly used?
- Are there differences in treatment adoption across regions?
- How consistently do patients attend follow-up visits?
- Can patient-level data be used to demonstrate a treatment discontinuation prediction workflow?

## Project Objectives

- Generate and preprocess structured patient-level data.
- Analyse treatment adoption and discontinuation patterns.
- Perform statistical analysis and hypothesis testing.
- Demonstrate a machine learning classification workflow.
- Segment patients based on synthetic engagement indicators.
- Build an interactive healthcare analytics dashboard.
- Translate analytical results into business-oriented insights.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | SQLite |
| SQL Analytics | SQL |
| Statistics | SciPy |
| Machine Learning | Scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Development | Visual Studio Code |

## Project Workflow

1. Synthetic patient, treatment and follow-up data generation.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis.
4. SQLite database creation and SQL analytics.
5. Statistical analysis and hypothesis testing.
6. Logistic Regression classification demonstration.
7. Patient journey analysis and engagement segmentation.
8. Interactive Streamlit dashboard development.

## Dashboard Features

- Patient demographic analysis.
- Treatment type distribution.
- Treatment initiation and discontinuation KPIs.
- Regional treatment adoption comparisons.
- Follow-up and adherence analysis.
- Patient engagement segmentation.
- Filtered patient data export.

## Project Structure

```text
Healthcare_Patient_Journey_Analytics/
├── data/
│   ├── raw/
│   └── processed/
├── database/
│   └── healthcare.db
├── src/
│   ├── data_generation.py
│   ├── treatment_generation.py
│   ├── followup_generation.py
│   ├── cleaning.py
│   ├── exploratory_analysis.py
│   ├── database_setup.py
│   ├── create_tables.py
│   ├── insert_data.py
│   ├── verify_database.py
│   ├── sql_analysis.py
│   ├── statistical_analysis.py
│   ├── machine_learning.py
│   └── patient_journey_analysis.py
├── dashboard/
│   └── app.py
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

## Important Limitations

- All patient records are synthetically generated.
- The dataset does not represent real patients or actual clinical outcomes.
- Statistical relationships are illustrative and cannot establish causality.
- The machine learning model is a demonstration, not a clinically validated prediction system.
- Treatment discontinuation and follow-up patterns should not be interpreted as real-world healthcare evidence.

## Conclusion

This project demonstrates an end-to-end healthcare analytics workflow, combining data preparation, SQL, statistical analysis, machine learning and interactive visualisation to explore patient journeys and communicate data-driven business insights.
