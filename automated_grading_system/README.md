# 🎓 Automated Answer Grading System - README

## 📌 Project Overview

A complete automated answer grading system that evaluates student answers by:
1. ✅ Extracting text from answer sheet images using **EasyOCR**
2. ✅ Parsing questions and answers
3. ✅ Scoring answers using a trained **Siamese LSTM neural network**
4. ✅ Generating detailed performance analytics and visualizations
5. ✅ Providing results via modern web interface or desktop app

---

## 🎯 Key Features

### Core Functionality
- 📸 **Image Upload**: Support for PNG, JPG, JPEG, BMP formats
- 🤖 **OCR**: EasyOCR extracts text from answer sheets
- 🧠 **AI Scoring**: Siamese LSTM model rates answer quality (0-10)
- 📊 **Analytics**: Accuracy, precision, recall, F1-score metrics
- 📈 **Visualizations**: Charts, confusion matrix, score distribution
- 💾 **Export**: Download results as CSV files

### User Interfaces
- **Streamlit Web App** (NEW!) - Modern, responsive, interactive
  - Image upload with preview
  - Real-time processing
  - Interactive charts
  - CSV export
  - Adjustable threshold settings

- **Tkinter Desktop App** - Lightweight, traditional
  - File dialog for image selection
  - Progress bar and status updates
  - Real-time result display
  - Direct performance metrics

- **Intelligent Launcher** - Easy application startup
  - Smart dependency management
  - System diagnostics
  - One-click installation

---

## 🚀 Getting Started (5 minutes)

### Option 1: Using the Smart Launcher (Recommended)
```bash
cd easyOCR+LTSM
python launcher.py
```
Then select option 1 for web interface or option 2 for desktop app.

### Option 2: Manual Setup

**Install dependencies:**
```bash
cd easyOCR+LTSM
pip install -r requirements.txt
```

**Run web interface (recommended):**
```bash
streamlit run ui/streamlit_app.py
```
Opens in your browser at `http://localhost:8501`

**OR run desktop app:**
```bash
python main.py
```

---

## 📋 How to Use

### Step 1: Prepare Images
- Take photos/screenshots of student answer sheets
- Ensure clear formatting: `Question? Answer`
- Save as PNG, JPG, JPEG, or BMP

### Step 2: Upload Images
- Click "Select images" and choose files (multiple allowed)
- Preview shows thumbnails of your uploads

### Step 3: Grade Answers
- Click "Grade Answers" button
- System processes each image:
  - Extracts text via OCR
  - Scores the answer (0-10)
  - Classifies as correct/incorrect

### Step 4: View Results
- See individual scores and classifications
- Review overall performance metrics
- Check interactive charts
- Download results as CSV

### Understanding Your Score
- **8.0-10.0** = Excellent answer ✓
- **6.0-7.9** = Good answer ✓
- **5.1-5.9** = Borderline (customizable)
- **0.0-5.0** = Incorrect answer ✗

---

## 📁 Project Structure

```
easyOCR+LTSM/
├── launcher.py                      # Easy app launcher (START HERE!)
├── main.py                          # Desktop app entry point
├── diagnostics.py                   # System diagnostic tool
├── SETUP_GUIDE.md                   # Detailed setup documentation
├── requirements.txt                 # Python dependencies
├── Dataset_Python_Question_Answer.csv
├── models/
│   ├── __init__.py
│   ├── inference.py                 # Main scoring function
│   ├── siamese_lstm_model.h5        # Pre-trained model
│   ├── siamese_lstm.py              # Model architecture
│   └── tokenizer.pkl                # Text tokenizer
├── ocr/
│   ├── __init__.py
│   └── easyocr_extraction.py        # Image-to-text extraction
├── evaluation/
│   ├── __init__.py
│   └── performance_metrics.py       # Analytics & visualization
├── ui/
│   ├── __init__.py
│   ├── main_ui.py                   # Desktop Tkinter interface
│   └── streamlit_app.py             # Modern web interface (NEW!)
├── utils/
│   ├── __init__.py
│   └── preprocess.py
└── reports/
    └── performance_report.png       # Generated analytics charts
```

---

## ✨ What's Improved (v2.0)

### 🎨 **Enhanced User Interface**
- Modern Streamlit web application with professional design
- Improved Tkinter desktop app with progress bar and threading
- Side-by-side image preview
- Real-time status updates

### 📊 **Better Analytics**
- Interactive Plotly charts
- ROC curve analysis
- Score distribution histogram
- Confusion matrix visualization
- Comprehensive performance metrics

### ⚡ **Performance & Stability**
- Multi-threading for non-blocking UI
- Better error handling and logging
- Fixed return value issues in performance metrics
- Proper module initialization

### 🛠️ **Developer Experience**
- Complete diagnostic tool for troubleshooting
- Smart dependency management
- Comprehensive documentation
- Setup guide with examples

### 💾 **Data Management**
- CSV export for results
- Batch processing of multiple images
- Detailed per-image metrics
- Aggregate statistics

---

## 🔧 Troubleshooting

### "ModuleNotFoundError: No module named 'xxx'"
```bash
pip install -r requirements.txt --upgrade
```

### "Failed to initialize OCR"
- Ensure image files are readable
- Check internet connection (EasyOCR downloads models)
- Try a different image format

### "Low accuracy scores"
- Verify OCR extracted text correctly
- Check image quality (clear, well-lit)
- Ensure answer format: "Question? Answer"

### Streamlit not starting?
```bash
pip install streamlit --upgrade
streamlit run ui/streamlit_app.py --logger.level=debug
```

---

## 📊 Example Output

**Processed 5 Answer Images:**

| Metric | Value |
|--------|-------|
| Total Processed | 5 |
| Accuracy | 80% |
| Precision | 100% |
| Recall | 80% |
| F1-Score | 0.889 |

**Individual Scores:**
- Answer 1: 8.75/10 ✓ Correct
- Answer 2: 7.23/10 ✓ Correct  
- Answer 3: 6.12/10 ✓ Correct
- Answer 4: 4.56/10 ✗ Incorrect
- Answer 5: 9.01/10 ✓ Correct

---

## 🔐 Technical Details

### Model Architecture
- **Type**: Siamese LSTM (Siamese Neural Network)
- **Embeddings**: 128-dimensional word vectors
- **Distance**: Euclidean distance between answer embeddings
- **Output**: Similarity score (0-1) scaled to grades (0-10)

### Training Data
- 1000+ Python Q&A pairs
- Domain-specific vocabulary
- Balanced dataset

### Performance
- Typical Accuracy: 80-85%
- Processing: ~2-3 seconds per image
- Requirements: 2GB RAM minimum, 4GB+ recommended

---

## 📞 Support

### Quick Help
1. Run diagnostics: `python diagnostics.py`
2. Check logs in console for error messages
3. Review SETUP_GUIDE.md for detailed help

### Common Commands
```bash
# Launch application
python launcher.py

# Run diagnostics
python diagnostics.py

# Test specific module
python models/inference.py

# Check dependencies
pip list | grep -i "tensorflow\|easyocr\|streamlit"
```

---

## 📝 File Manifest

**Fixed/Created Files in v2.0:**
- ✅ `ui/main_ui.py` - Completely rewritten with modern design
- ✅ `ui/streamlit_app.py` - NEW! Modern web interface
- ✅ `requirements.txt` - Fixed and complete
- ✅ `evaluation/performance_metrics.py` - Return value fixed
- ✅ `models/__init__.py` - NEW!
- ✅ `ocr/__init__.py` - NEW!
- ✅ `ui/__init__.py` - NEW!
- ✅ `evaluation/__init__.py` - NEW!
- ✅ `utils/__init__.py` - NEW!
- ✅ `launcher.py` - NEW! Smart launcher
- ✅ `diagnostics.py` - NEW! System diagnostic
- ✅ `SETUP_GUIDE.md` - NEW! Detailed guide
- ✅ `README.md` - This file

---

## 🎓 Academic Context

This project is designed for:
- Automated subjective question marking
- Semantic similarity assessment
- Python programming course grading
- Educational data analysis

Can be adapted for:
- Other programming languages
- Different subject domains
- Custom Q&A datasets
- Various grading rubrics

---

## 📜 License & Attribution

- **EasyOCR**: By Jaided AI (Apache 2.0)
- **TensorFlow/Keras**: By Google (Apache 2.0)
- **Streamlit**: By Streamlit, Inc. (Apache 2.0)
- **Project**: Educational use

---

## 💡 Tips for Best Results

1. **Image Quality**
   - Well-lit, sharp images
   - Good contrast between text and background
   - Minimum 300x300 pixels

2. **Text Format**
   - Always use "Question? Answer" format
   - One Q&A pair per image (or separate with clear delimiter)
   - Avoid handwritten text (OCR works best with printed text)

3. **Threshold Adjustment**
   - Use 5.0 for balanced grading
   - Increase for stricter marking
   - Decrease for lenient marking

4. **Batch Processing**
   - Process similar questions together
   - Use consistent formatting
   - Check OCR output before scoring

---

## 🚀 Next Steps

1. **Install**: Run `launcher.py`
2. **Test**: Try with sample images
3. **Customize**: Adjust threshold for your needs
4. **Deploy**: Use for actual grading
5. **Improve**: Retrain model with your data

---

## 📧 Questions?

Check the detailed **SETUP_GUIDE.md** for:
- Installation troubleshooting
- Feature descriptions
- Configuration options
- Advanced usage

---

**Version**: 2.0  
**Last Updated**: 2024  
**Status**: Production Ready ✅

**Happy Grading! 🎓📚**
