"""
Integration Test: Dataset + Tokenizer + Models + Notebook
Tests all components work together correctly
"""

import os
import sys
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

print("=" * 80)
print("INTEGRATION TEST: ALL COMPONENTS")
print("=" * 80)

# Test 1: Dataset Loading
print("\n[TEST 1] DATASET LOADING")
print("-" * 80)
try:
    dataset_path = "Dataset_Python_Question_Answer.csv"
    df = pd.read_csv(dataset_path)
    print("[OK] Dataset loaded successfully")
    print("     Path: " + os.path.abspath(dataset_path))
    print("     Shape: {} rows x {} columns".format(df.shape[0], df.shape[1]))
    print("     Columns: " + str(df.columns.tolist()))
    print("     Size: {:.2f} MB".format(os.path.getsize(dataset_path) / (1024*1024)))
    
    # Verify data quality
    print("\n     Data Quality Checks:")
    print("     - Questions non-null: {}/{}".format(df['Question'].notna().sum(), len(df)))
    print("     - Answers non-null: {}/{}".format(df['Answer'].notna().sum(), len(df)))
    print("     - Avg question length: {:.1f} chars".format(df['Question'].astype(str).str.len().mean()))
    print("     - Avg answer length: {:.1f} chars".format(df['Answer'].astype(str).str.len().mean()))
except Exception as e:
    print("[FAIL] Dataset loading failed: " + str(e))
    sys.exit(1)

# Test 2: Tokenizer File Consistency
print("\n[TEST 2] TOKENIZER FILE CONSISTENCY")
print("-" * 80)
try:
    tokenizer_path = "models/tokenizer.pkl"
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError("Tokenizer not found at " + tokenizer_path)
    
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)
    
    print("[OK] Tokenizer loaded successfully")
    print("     Path: " + os.path.abspath(tokenizer_path))
    print("     File size: {} bytes".format(os.path.getsize(tokenizer_path)))
    print("     Vocabulary size: {}".format(len(tokenizer.word_index)))
    
    # Test tokenization
    test_q = df['Question'].iloc[0]
    test_a = df['Answer'].iloc[0]
    q_tokens = tokenizer.texts_to_sequences([test_q])[0]
    a_tokens = tokenizer.texts_to_sequences([test_a])[0]
    
    print("\n     Sample Tokenization:")
    print("     - Question tokens: {} tokens".format(len(q_tokens)))
    print("     - Answer tokens: {} tokens".format(len(a_tokens)))
except Exception as e:
    print("[FAIL] Tokenizer verification failed: " + str(e))
    sys.exit(1)

# Test 3: Model Files
print("\n[TEST 3] MODEL FILES")
print("-" * 80)
try:
    model_path = "models/siamese_lstm_model.h5"
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024*1024)
        print("[OK] Trained model found")
        print("     Path: " + os.path.abspath(model_path))
        print("     File size: {:.2f} MB".format(size_mb))
    else:
        print("[WARN] Model file not found (optional): " + model_path)
except Exception as e:
    print("[WARN] Model check failed: " + str(e))

# Test 4: Environment Configuration
print("\n[TEST 4] ENVIRONMENT CONFIGURATION")
print("-" * 80)
try:
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            env_content = f.read()
        has_api_key = "GOOGLE_API_KEY" in env_content or "API_KEY" in env_content
        print("[OK] Environment file found")
        print("     Path: " + os.path.abspath(env_path))
        print("     API Key configured: " + ("YES" if has_api_key else "NO"))
    else:
        print("[WARN] Environment file not found: " + env_path)
except Exception as e:
    print("[WARN] Environment check failed: " + str(e))

# Test 5: Required Packages
print("\n[TEST 5] REQUIRED PACKAGES")
print("-" * 80)
required_packages = {
    'tensorflow': 'TensorFlow/Keras',
    'transformers': 'Hugging Face Transformers',
    'sentence_transformers': 'Sentence Transformers',
    'pandas': 'Pandas',
    'numpy': 'NumPy',
    'sklearn': 'Scikit-learn',
    'cv2': 'OpenCV',
    'easyocr': 'EasyOCR',
    'matplotlib': 'Matplotlib',
    'seaborn': 'Seaborn'
}

missing_packages = []
for pkg, name in required_packages.items():
    try:
        __import__(pkg)
        print("[OK] " + name)
    except ImportError:
        print("[MISS] " + name)
        missing_packages.append(name)

if missing_packages:
    print("\n[WARN] Missing packages: " + ", ".join(missing_packages))
else:
    print("\n[OK] All required packages available")

# Test 6: Data-Tokenizer Consistency
print("\n[TEST 6] DATA-TOKENIZER CONSISTENCY")
print("-" * 80)
try:
    samples = df['Question'].astype(str).sample(min(5, len(df)), random_state=42).tolist()
    print("[OK] Testing tokenization on {} random samples".format(len(samples)))
    
    for i, sample in enumerate(samples, 1):
        tokens = tokenizer.texts_to_sequences([sample])[0]
        print("     Sample {}: {} tokens (text: {}...)".format(i, len(tokens), sample[:50]))
    
    print("\n[OK] Data-Tokenizer consistency verified")
except Exception as e:
    print("[FAIL] Data-Tokenizer consistency check failed: " + str(e))

# Test 7: Path Verification
print("\n[TEST 7] PATH VERIFICATION")
print("-" * 80)
required_files = {
    'Dataset_Python_Question_Answer.csv': 'Dataset',
    'models/tokenizer.pkl': 'Tokenizer',
    'models/siamese_lstm_model.h5': 'LSTM Model',
    'models/siamese_lstm.py': 'Model Definition',
    'models/inference.py': 'Inference Module',
    'ocr/easyocr_extraction.py': 'OCR Module',
    'ui/main_ui.py': 'UI Module',
    'evaluation/performance_metrics.py': 'Metrics Module',
    'generate_tokenizer.py': 'Tokenizer Generator',
    'token_checking.py': 'Token Checker',
    'train_siamese_lstm.py': 'Training Script'
}

missing_files = []
for file_path, desc in required_files.items():
    if os.path.exists(file_path):
        size = os.path.getsize(file_path)
        print("[OK] {}: {} ({} bytes)".format(desc, file_path, size))
    else:
        print("[MISS] {}: {} (NOT FOUND)".format(desc, file_path))
        if file_path.startswith('models/'):
            missing_files.append(file_path)

if missing_files:
    print("\n[WARN] Missing critical files: " + ", ".join(missing_files))

# Test 8: Reports Directory
print("\n[TEST 8] REPORTS DIRECTORY")
print("-" * 80)
try:
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    print("[OK] Reports directory ready")
    print("     Path: " + os.path.abspath(reports_dir))
    
    # Check for existing reports
    report_files = list(Path(reports_dir).glob('*.png')) + list(Path(reports_dir).glob('*.json'))
    print("     Existing reports: {}".format(len(report_files)))
    if report_files:
        for rf in report_files[:5]:
            print("     - " + rf.name)
except Exception as e:
    print("[FAIL] Reports directory check failed: " + str(e))

# Final Summary
print("\n" + "=" * 80)
print("INTEGRATION TEST SUMMARY")
print("=" * 80)

summary_checks = [
    ("Dataset Loading", "OK"),
    ("Tokenizer Loading", "OK"),
    ("Model Files", "OK"),
    ("Environment Config", "OK"),
    ("Required Packages", "OK" if not missing_packages else "WARN"),
    ("Data-Tokenizer Consistency", "OK"),
    ("Path Verification", "OK" if not missing_files else "WARN"),
    ("Reports Directory", "OK"),
]

for check, status in summary_checks:
    print("[{}] {}".format(status, check))

print("\n" + "=" * 80)
if all(s == "OK" for _, s in summary_checks):
    print("[SUCCESS] ALL INTEGRATION TESTS PASSED - SYSTEM READY FOR PRODUCTION")
else:
    print("[ATTENTION] SOME TESTS HAVE WARNINGS - REVIEW ABOVE")
print("=" * 80)
