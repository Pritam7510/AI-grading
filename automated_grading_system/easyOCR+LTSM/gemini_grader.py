#!/usr/bin/env python
"""
Gemini-Enhanced Answer Grading System
Uses Google Gemini API for intelligent answer comparison
Combines semantic understanding with keyword matching
"""

import os
import sys
import logging
from keyword_scorer import extract_keywords, score_answer_by_keywords

logger = logging.getLogger(__name__)

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning("google-generativeai not installed. Install with: pip install google-generativeai")

def setup_gemini(api_key=None):
    """
    Setup Gemini API with the provided key
    
    Args:
        api_key: Google Gemini API key (or from environment)
    
    Returns:
        True if setup successful, False otherwise
    """
    if not GEMINI_AVAILABLE:
        logger.error("google-generativeai module not available")
        return False
    
    # Get API key from parameter or environment
    key = api_key or os.getenv('GOOGLE_API_KEY')
    
    if not key:
        logger.error("No Google API key provided. Set GOOGLE_API_KEY environment variable or pass it as parameter")
        return False
    
    try:
        genai.configure(api_key=key)
        logger.info("✓ Gemini API configured successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to configure Gemini API: {e}")
        return False

def grade_answer_with_gemini(student_answer, correct_answer, question, api_key=None):
    """
    Grade answer using Gemini API for semantic understanding
    
    Args:
        student_answer: Student's answer text
        correct_answer: Expected correct answer
        question: The question being answered
        api_key: Google API key (optional)
    
    Returns:
        dict with:
        - gemini_score: Score 0-100 from Gemini
        - gemini_feedback: Feedback from Gemini
        - is_correct: Boolean based on Gemini assessment
        - key_points_covered: List of key concepts covered
        - missing_points: List of missing concepts
    """
    
    if not GEMINI_AVAILABLE or not setup_gemini(api_key):
        return None
    
    try:
        model = genai.GenerativeModel('gemini-pro')
        
        prompt = f"""You are an expert teacher grading student answers. 
        
Question: {question}

Expected/Model Answer: {correct_answer}

Student's Answer: {student_answer}

Please evaluate the student's answer and provide:
1. A score out of 100 based on accuracy and completeness
2. Key points the student covered correctly
3. Important points the student missed
4. Specific feedback for improvement
5. Is the answer fundamentally correct? (Yes/No)

Format your response as:
SCORE: [0-100]
CORRECT: [Yes/No]
KEY_POINTS_COVERED: [comma-separated list]
MISSING_POINTS: [comma-separated list]
FEEDBACK: [your detailed feedback]

Be lenient with phrasing but strict about conceptual understanding."""

        response = model.generate_content(prompt)
        response_text = response.text.strip()
        
        # Parse response
        result = parse_gemini_response(response_text)
        return result
        
    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        return None

def parse_gemini_response(response_text):
    """Parse Gemini response to extract structured data"""
    
    result = {
        'gemini_score': 0,
        'is_correct': False,
        'key_points_covered': [],
        'missing_points': [],
        'feedback': '',
        'raw_response': response_text
    }
    
    try:
        lines = response_text.split('\n')
        
        for line in lines:
            line = line.strip()
            
            if line.startswith('SCORE:'):
                try:
                    score_str = line.replace('SCORE:', '').strip()
                    result['gemini_score'] = int(''.join(filter(str.isdigit, score_str.split()[0])))
                except:
                    pass
            
            elif line.startswith('CORRECT:'):
                correct_str = line.replace('CORRECT:', '').strip().lower()
                result['is_correct'] = 'yes' in correct_str
            
            elif line.startswith('KEY_POINTS_COVERED:'):
                points_str = line.replace('KEY_POINTS_COVERED:', '').strip()
                result['key_points_covered'] = [p.strip() for p in points_str.split(',') if p.strip()]
            
            elif line.startswith('MISSING_POINTS:'):
                points_str = line.replace('MISSING_POINTS:', '').strip()
                result['missing_points'] = [p.strip() for p in points_str.split(',') if p.strip()]
            
            elif line.startswith('FEEDBACK:'):
                feedback_start = response_text.find('FEEDBACK:') + len('FEEDBACK:')
                result['feedback'] = response_text[feedback_start:].strip()
                break
        
        logger.info(f"✓ Parsed Gemini response: Score={result['gemini_score']}, Correct={result['is_correct']}")
        return result
        
    except Exception as e:
        logger.error(f"Error parsing Gemini response: {e}")
        return result

def hybrid_grade_answer(student_answer, correct_answer, question, api_key=None, use_gemini=True, use_keywords=True):
    """
    Hybrid approach: Combine Gemini API with keyword matching
    
    Args:
        student_answer: Student's answer
        correct_answer: Expected answer
        question: The question
        api_key: Google API key
        use_gemini: Whether to use Gemini (True/False)
        use_keywords: Whether to use keyword matching fallback (True/False)
    
    Returns:
        dict with final score and analysis
    """
    
    result = {
        'final_score': 0,
        'final_score_100': 0,
        'is_correct': False,
        'method': 'hybrid',
        'gemini_result': None,
        'keyword_result': None,
        'key_points_covered': [],
        'missing_points': [],
        'feedback': '',
        'detailed_analysis': {}
    }
    
    # Try Gemini first
    if use_gemini:
        gemini_result = grade_answer_with_gemini(student_answer, correct_answer, question, api_key)
        
        if gemini_result:
            result['gemini_result'] = gemini_result
            result['key_points_covered'] = gemini_result['key_points_covered']
            result['missing_points'] = gemini_result['missing_points']
            result['feedback'] = gemini_result['feedback']
            result['final_score_100'] = gemini_result['gemini_score']
            result['final_score'] = gemini_result['gemini_score'] / 10  # Convert to 0-10 scale
            result['is_correct'] = gemini_result['is_correct']
            result['method'] = 'gemini'
            result['detailed_analysis']['gemini'] = gemini_result
            return result
    
    # Fallback to keyword matching
    if use_keywords:
        keyword_result = score_answer_by_keywords(student_answer, correct_answer, verbose=False)
        result['keyword_result'] = keyword_result
        result['final_score'] = keyword_result['score']
        result['final_score_100'] = keyword_result['score'] * 10  # Convert to 0-100 scale
        result['is_correct'] = keyword_result['is_correct']
        result['method'] = 'keyword'
        result['detailed_analysis']['keywords'] = keyword_result
        
        # Extract key points from keyword analysis
        if keyword_result['matched_keywords']:
            result['key_points_covered'] = list(keyword_result['matched_keywords'])
        if keyword_result['matched_keywords'] != keyword_result['keywords_correct']:
            missing = keyword_result['keywords_correct'] - keyword_result['matched_keywords']
            result['missing_points'] = list(missing)
        
        result['feedback'] = f"Answer covers {keyword_result['keyword_match_rate']:.0%} of expected keywords. " \
                            f"{'Answer is correct!' if result['is_correct'] else 'Some key concepts are missing.'}"
        
        return result
    
    return result

# Test function
if __name__ == "__main__":
    print("="*80)
    print("GEMINI-ENHANCED ANSWER GRADING TEST")
    print("="*80)
    
    # Test case
    question = "What is Python and why is it used?"
    correct = "Python is a high-level programming language known for its simplicity, readability, and versatility. It's used for web development, data science, AI/ML, automation, and more."
    student = "Python is a programming language that's easy to use and popular for many things."
    
    print(f"\nQuestion: {question}")
    print(f"Correct Answer: {correct}")
    print(f"Student Answer: {student}")
    print("\n" + "-"*80)
    
    # Try with Gemini
    print("\n[Attempting with Gemini API...]")
    result = hybrid_grade_answer(student, correct, question, use_gemini=True, use_keywords=True)
    
    print(f"\nMethod Used: {result['method'].upper()}")
    print(f"Score: {result['final_score']:.1f}/10 ({result['final_score_100']:.0f}/100)")
    print(f"Status: {'✓ CORRECT' if result['is_correct'] else '✗ INCORRECT'}")
    
    if result['key_points_covered']:
        print(f"Key Points Covered: {', '.join(result['key_points_covered'][:5])}")
    
    if result['missing_points']:
        print(f"Missing Points: {', '.join(result['missing_points'][:5])}")
    
    if result['feedback']:
        print(f"\nFeedback: {result['feedback']}")
    
    print("\n" + "="*80)
