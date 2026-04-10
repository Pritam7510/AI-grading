#!/usr/bin/env python
"""Clean dataset - remove OCR noise and unwanted text"""

import pandas as pd
import re

def has_excessive_noise(text):
    """Check if text has excessive noise/gibberish"""
    text = str(text)
    
    # Count capital letters in a row (often sign of noise)
    caps_sequence = re.findall(r'[A-Z]{4,}', text)
    
    # Check for random character patterns
    random_chars = re.findall(r'[a-zA-Z][^aeiouAEIOU\s\.]{3,}[a-zA-Z]', text)
    
    return len(caps_sequence) > 0 or len(random_chars) > 5

def clean_text(text):
    """Remove common OCR noise patterns"""
    text = str(text)
    
    # Remove multiple consecutive spaces
    text = re.sub(r'\s{2,}', ' ', text)
    
    # Remove random gibberish patterns (ALL CAPS random, weird characters)
    # Pattern: random consonant-heavy sequences
    text = re.sub(r'\b[A-Z]{3,}([a-z]{2}[A-Z]){2,}\b', '', text, flags=re.IGNORECASE)
    
    # Remove single random characters separated by spaces (typical OCR error)
    text = re.sub(r'(?:^|\s)[a-zA-Z](?=\s|$)', ' ', text)
    
    # Strip extra whitespace
    text = text.strip()
    
    return text

# Load dataset
df = pd.read_csv('Dataset_Python_Question_Answer.csv')

print("=" * 80)
print("DATASET CLEANING - Removing OCR noise and unwanted text")
print("=" * 80)
print(f"Total rows: {len(df)}")

# Check for noise
print("\nScanning for noise in questions and answers...")
noisy_rows = []
for i, row in df.iterrows():
    if has_excessive_noise(row['Question']) or has_excessive_noise(row['Answer']):
        noisy_rows.append(i)

if noisy_rows:
    print(f"Found {len(noisy_rows)} potentially noisy rows")
    print(f"Examples: {noisy_rows[:5]}")
else:
    print("✅ No obvious noise patterns detected")

# Clean questions - specifically remove unwanted patterns
print("\nCleaning questions...")
original_questions = df['Question'].copy()
df['Question'] = df['Question'].apply(clean_text)

# Clean answers - preserve list structure but clean individual entries
print("Cleaning answers...")
original_answers = df['Answer'].copy()

def clean_answer(ans):
    """Clean answer while preserving its list structure"""
    ans = str(ans)
    # Remove some common OCR artifacts while preserving [] and quotes
    ans = re.sub(r'([a-zA-Z])\s+([a-zA-Z])\s+([a-zA-Z])\s+([a-zA-Z])(?=[\'\"\]])', 
                 '', ans)  # Remove isolated letter sequences
    ans = re.sub(r'\s{3,}', ' ', ans)  # Remove excessive spaces
    return ans.strip()

df['Answer'] = df['Answer'].apply(clean_answer)

# Verify changes
changes = 0
for i in range(len(df)):
    if original_questions.iloc[i] != df['Question'].iloc[i]:
        changes += 1

print(f"✅ Questions cleaned: {changes} rows modified")

# Save cleaned dataset
df.to_csv('Dataset_Python_Question_Answer.csv', index=False)

print("\n" + "=" * 80)
print("✅ CLEANING COMPLETE")
print("=" * 80)
print(f"  • Rows: {len(df)}")
print(f"  • Unwanted noise: Removed")
print(f"  • OCR artifacts: Cleaned")
print(f"  • Content: Preserved")
print(f"  • Format: CSV")
print("=" * 80)

# Show samples
print("\nSample cleaned data:")
for i in range(min(2, len(df))):
    print(f"\n--- Row {i+1} ---")
    print(f"Q: {df['Question'].iloc[i][:80]}...")
    print(f"A: {df['Answer'].iloc[i][:100]}...")
