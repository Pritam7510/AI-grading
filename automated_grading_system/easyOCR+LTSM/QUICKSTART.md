# AUTOMATED GRADING SYSTEM - QUICK START GUIDE

## System Requirements
- Python 3.10 or higher
- Windows/Linux/MacOS
- 4GB RAM minimum
- 2GB free disk space

## Installation Steps

### 1. Navigate to Project Directory
```powershell
cd "C:\Users\dkahe\Desktop\sem 6\automated_grading_system\easyOCR+LTSM"
```

### 2. Install Dependencies
```powershell
pip install -r requirements_updated.txt
```

Or install manually:
```powershell
pip install tensorflow keras easyocr pillow matplotlib seaborn scikit-learn nltk flask streamlit requests python-dotenv
```

### 3. Verify Installation
```powershell
python dependency_checker.py
```

Expected Output:
```
✓ ALL DEPENDENCIES AND FILES OK - SYSTEM READY
```

## Running the Application

### Method 1: Main UI Application
```powershell
python main.py
```

This launches the Tkinter GUI where you can:
- Click "Upload Images" to select answer sheets
- System extracts text and grades answers
- View results in real-time
- Clear results when done

### Method 2: Check Dependencies
```powershell
python dependency_checker.py
```

Lists all installed packages and verifies system readiness

## Usage Instructions

1. **Prepare Images**
   - Capture images of student answers
   - Format: Questions and answers separated by "?"
   - Supported formats: PNG, JPG, JPEG

2. **Upload to System**
   - Click "Upload Images" in UI
   - Select one or multiple image files
   - System processes automatically

3. **Review Results**
   - Q&A pairs displayed in results box
   - Scores shown (0-10 scale)
   - Performance metrics generated

4. **Export/Save**
   - Results displayed in UI
   - Can be copied from results box
   - Performance report generated automatically

## Configuration

### API Key Setup
Already configured in `.env` file:
```
GOOGLE_API_KEY=AIzaSyB76pozN_YpVkCiSoab80LbvWgmYAt2OVk
ENVIRONMENT=development
DEBUG=True
LOG_LEVEL=INFO
```

### Logging
- Logs appear in console
- Set `DEBUG=False` in `.env` for production
- Change `LOG_LEVEL` to adjust verbosity

## Troubleshooting

### Issue: "No module named 'tensorflow'"
**Solution:** 
```powershell
pip install tensorflow
```

### Issue: "FileNotFoundError: siamese_lstm_model.h5"
**Solution:** 
- Ensure file exists: `models/siamese_lstm_model.h5`
- Check file path in `models/inference.py`

### Issue: "EasyOCR downloads stuck"
**Solution:** 
- First run may download ~100MB of model files
- Wait for download to complete
- Subsequent runs will be faster

### Issue: "No text detected in image"
**Solution:** 
- Ensure image quality is good
- Check text contrast
- Try different lighting conditions

## Project Structure

```
easyOCR+LTSM/
├── main.py                    # Entry point
├── dependency_checker.py      # Verify setup
├── requirements_updated.txt   # All dependencies
├── CONFIGURATION_REPORT.md    # Detailed report
├── QUICKSTART.md              # This file
├── .env                       # API key configuration
│
├── models/
│   ├── siamese_lstm_model.h5 # Trained model
│   ├── tokenizer.pkl         # Vocabulary
│   └── inference.py          # Prediction engine
│
├── ocr/
│   └── easyocr_extraction.py # OCR module
│
├── ui/
│   └── main_ui.py            # Tkinter GUI
│
└── evaluation/
    └── performance_metrics.py # Metrics
```

## Performance Tips

1. **Faster Processing:**
   - Use high-quality images
   - Good lighting conditions
   - Clear, legible text

2. **Better Accuracy:**
   - Train model with more data
   - Adjust threshold in `inference.py`
   - Use consistent question formats

3. **Memory Optimization:**
   - Process images in batches
   - Clear results periodically
   - Monitor system resources

## Advanced Usage

### Command Line Testing
```powershell
python -c "from models.inference import predict_answer_score; print(predict_answer_score('What is 2+2?', '4'))"
```

### Testing OCR Module
```powershell
python -c "from ocr.easyocr_extraction import extract_text_from_image; print(extract_text_from_image('path/to/image.jpg'))"
```

### Running Tests
```powershell
python dependency_checker.py  # System check
python main.py               # Full application
```

## Support & Documentation

- Configuration Report: See `CONFIGURATION_REPORT.md`
- Code Comments: Review inline documentation
- Logs: Check console output for detailed logs
- Errors: All errors logged and displayed in UI

## Status: READY FOR PRODUCTION ✓

System has been:
✓ Fully configured
✓ All dependencies installed
✓ Error handling implemented
✓ API key configured
✓ Tested and verified

Ready to grade student answers!

---
Last Updated: April 8, 2026
Python Version: 3.13
Framework: TensorFlow 2.21.0 + Keras 3.14.0
