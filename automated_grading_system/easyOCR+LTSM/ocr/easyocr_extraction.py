import cv2
import easyocr
import logging
import os
import numpy as np

logger = logging.getLogger(__name__)

# Initialize reader once to avoid repeated downloads
try:
    reader = easyocr.Reader(['en'], gpu=False)
    logger.info("EasyOCR reader initialized successfully")
except Exception as e:
    logger.error(f"Error initializing EasyOCR reader: {e}")
    reader = None

def preprocess_image(image_path):
    """
    Preprocess image for better OCR results.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image (numpy array)
    """
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Read image in color first
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize for consistent processing
        resized = cv2.resize(gray, (800, 800))
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(resized, 9, 75, 75)
        
        # Apply adaptive thresholding for better contrast
        binary = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        
        logger.debug(f"Image preprocessed: {image_path}")
        return binary
        
    except Exception as e:
        logger.error(f"Error preprocessing image {image_path}: {e}")
        raise

def extract_text_from_image(image_path):
    """
    Extract text from image using EasyOCR.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        List of extracted text strings
    """
    try:
        if reader is None:
            raise RuntimeError("EasyOCR reader not initialized")
            
        logger.info(f"Extracting text from: {image_path}")
        preprocessed_img = preprocess_image(image_path)
        
        # Read text with EasyOCR
        results = reader.readtext(preprocessed_img, detail=0)
        
        if not results:
            logger.warning(f"No text extracted from {image_path}")
            return []
        
        # Convert all results to strings and filter empty ones
        text_list = [str(text).strip() for text in results if str(text).strip()]
        
        logger.info(f"Extracted {len(text_list)} text elements from {image_path}")
        logger.debug(f"Extracted text: {text_list}")
        
        return text_list
        
    except Exception as e:
        logger.error(f"Error extracting text from {image_path}: {e}", exc_info=True)
        raise

