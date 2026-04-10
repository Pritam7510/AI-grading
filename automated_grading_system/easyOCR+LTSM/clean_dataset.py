#!/usr/bin/env python
"""Clean dataset - remove whitespace from questions only, preserve all content"""

import pandas as pd
import os

# Load the dataset
df = pd.read_csv('Dataset_Python_Question_Answer.csv')

print("=" * 80)
print("DATASET CLEANUP")
print("=" * 80)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Show sample before cleaning
print("\nBefore cleaning (first 3 questions):")
for i, q in enumerate(df['Question'].head(3)):
    print(f"  {i+1}. '{q}'")

# Clean questions - remove leading/trailing whitespace ONLY
df['Question'] = df['Question'].str.strip()

# Show sample after cleaning
print("\nAfter cleaning (first 3 questions):")
for i, q in enumerate(df['Question'].head(3)):
    print(f"  {i+1}. '{q}'")

# Verify answers are NOT modified
print(f"\nVerifying answers are intact...")
print(f"First answer length: {len(df['Answer'].iloc[0])} chars")
print(f"First answer starts with: {df['Answer'].iloc[0][:100]}...")

# Create backup of original
backup_path = 'Dataset_Python_Question_Answer_backup.csv'
if not os.path.exists(backup_path):
    pd.read_csv('Dataset_Python_Question_Answer.csv').to_csv(backup_path, index=False)
    print(f"\n✅ Backup created: {backup_path}")

# Save cleaned dataset to same file
df.to_csv('Dataset_Python_Question_Answer.csv', index=False)

print("\n" + "=" * 80)
print("✅ CLEANING COMPLETE")
print("=" * 80)
print(f"  • Rows: {len(df)}")
print(f"  • Columns: {len(df.columns)}")
print(f"  • Questions: Whitespace trimmed")
print(f"  • Answers: Content PRESERVED (not modified)")
print(f"  • Format: CSV")
print(f"  • Backup: {backup_path}")
print("=" * 80)
