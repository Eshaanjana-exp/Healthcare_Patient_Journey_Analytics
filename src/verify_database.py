
import sqlite3

conn = sqlite3.connect(
    "database/healthcare.db"
)

cursor = conn.cursor()

tables = [
    "patients",
    "treatments",
    "followups"
]

for table in tables:

    cursor.execute(
        f"SELECT COUNT(*) FROM {table}"
    )

    count = cursor.fetchone()[0]

    print(f"{table}: {count} records")

# Display sample patient records
cursor.execute("""
SELECT *
FROM patients
LIMIT 5
""")

print("\nSample patient records:")

for row in cursor.fetchall():
    print(row)

# Check foreign key violations
cursor.execute("PRAGMA foreign_key_check")

print("\nForeign key violations:")
print(cursor.fetchall())

conn.close()
