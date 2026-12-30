import pandas as pd

patients = pd.read_csv("data/raw/patients.csv")
treatments = pd.read_csv("data/raw/treatments.csv")
followups = pd.read_csv("data/raw/followups.csv")

print("\nPATIENT DATA")
print(patients.info())
print(patients.head())

print("\nTREATMENT DATA")
print(treatments.info())
print(treatments.head())

print("\nFOLLOW-UP DATA")
print(followups.info())
print(followups.head())

print("\nDATASET COUNTS")
print("Patients:", len(patients))
print("Treatments:", len(treatments))
print("Follow-ups:", len(followups))

print("\nUnique patient IDs:")
print(patients["patient_id"].nunique())