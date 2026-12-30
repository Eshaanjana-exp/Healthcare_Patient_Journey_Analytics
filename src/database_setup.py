
import sqlite3
import os

# Create database directory
os.makedirs("database", exist_ok=True)

# Connect to database
conn = sqlite3.connect(
    "database/healthcare.db"
)

cursor = conn.cursor()

# Enable foreign key constraints
cursor.execute("PRAGMA foreign_keys = ON")

print("Healthcare database created successfully!")

conn.close()
