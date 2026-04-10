"""
Advanced Answer Comparison using Semantic Similarity
Compares student answers with dataset answers using ML models for accurate grading
"""

import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    SENTENCE_MODEL_AVAILABLE = True
except Exception as e:
    logger.warning(f"Sentence Transformers not available: {e}")
    SENTENCE_MODEL = None
    SENTENCE_MODEL_AVAILABLE = False


def clean_text(text):
    """Clean and normalize text for comparison"""
    if not text:
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove special characters but keep essential punctuation for now
    text = re.sub(r'[^a-zA-Z0-9\s.,():\-]', ' ', text)
    # Remove extra spaces again
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def semantic_similarity_score(text1, text2):
    """
    Calculate semantic similarity using sentence transformers
    Returns: similarity score between 0 and 1
    """
    if not SENTENCE_MODEL_AVAILABLE or SENTENCE_MODEL is None:
        return tfidf_similarity_score(text1, text2)
    
    try:
        # Encode both texts
        embeddings = SENTENCE_MODEL.encode([text1, text2], convert_to_tensor=True)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(
            embeddings[0].detach().cpu().numpy().reshape(1, -1),
            embeddings[1].detach().cpu().numpy().reshape(1, -1)
        )[0][0]
        
        return float(similarity)
    except Exception as e:
        logger.error(f"Error in semantic similarity: {e}")
        return tfidf_similarity_score(text1, text2)


def tfidf_similarity_score(text1, text2):
    """
    Calculate TF-IDF based similarity (fallback method)
    Returns: similarity score between 0 and 1
    """
    try:
        vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(similarity)
    except Exception as e:
        logger.error(f"Error in TF-IDF similarity: {e}")
        return 0.0


def compare_answers(student_answer, correct_answer, verbose=False):
    """
    Compare student answer with correct answer using semantic similarity
    
    Args:
        student_answer: Student's provided answer
        correct_answer: Correct answer from dataset
        verbose: Print detailed comparison info
        
    Returns:
        Dictionary with:
            - similarity_score: 0-1 similarity score
            - is_correct: Boolean if answer is correct (>= 0.60 threshold)
            - confidence: Confidence level (high/medium/low)
            - details: Details about comparison
    """
    
    # Clean both answers
    student_clean = clean_text(student_answer)
    correct_clean = clean_text(correct_answer)
    
    if not student_clean or not correct_clean:
        return {
            "similarity_score": 0.0,
            "is_correct": False,
            "confidence": "low",
            "details": "Empty answer(s)"
        }
    
    # Check for exact match first (before similarity score)
    if student_clean == correct_clean:
        return {
            "similarity_score": 1.0,
            "is_correct": True,
            "confidence": "high",
            "student_answer_clean": student_clean,
            "correct_answer_clean": correct_clean,
            "match_type": "exact"
        }
    
    # Calculate similarity
    similarity = semantic_similarity_score(student_clean, correct_clean)
    
    # Determine if correct with thresholds (lowered to be more lenient)
    if similarity >= 0.80:
        is_correct = True
        confidence = "high"
    elif similarity >= 0.70:
        is_correct = True
        confidence = "medium"
    elif similarity >= 0.55:
        is_correct = False
        confidence = "medium"
    else:
        is_correct = False
        confidence = "low"
    
    if verbose:
        logger.info(f"Comparison Result:")
        logger.info(f"  Student: {student_clean[:100]}")
        logger.info(f"  Correct: {correct_clean[:100]}")
        logger.info(f"  Similarity: {similarity:.4f}")
        logger.info(f"  Is Correct: {is_correct}")
        logger.info(f"  Confidence: {confidence}")
    
    return {
        "similarity_score": similarity,
        "is_correct": is_correct,
        "confidence": confidence,
        "student_answer_clean": student_clean,
        "correct_answer_clean": correct_clean
    }


def evaluate_answer_quality(score):
    """
    Evaluate answer quality based on similarity score
    
    Args:
        score: Similarity score (0-1)
        
    Returns:
        Quality rating (Excellent/Good/Fair/Poor)
    """
    if score >= 0.9:
        return "Excellent"
    elif score >= 0.75:
        return "Good"
    elif score >= 0.60:
        return "Fair"
    else:
        return "Poor"
