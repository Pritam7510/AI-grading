#!/usr/bin/env python
"""
Keyword-based Answer Grading System
Extracts important keywords from correct answer and student answer
Scores based on keyword overlap
Ignores singular/plural differences
"""

import re
from collections import Counter
from difflib import SequenceMatcher

# Common English stopwords to ignore
STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by',
    'for', 'from', 'has', 'have', 'he', 'her', 'hers', 'his', 'how',
    'i', 'if', 'in', 'into', 'is', 'it', 'its', 'just', 'my', 'of',
    'on', 'or', 'our', 'so', 'the', 'this', 'that', 'to', 'too', 'us',
    'was', 'we', 'were', 'what', 'which', 'who', 'why', 'will', 'with',
    'you', 'your', 'can', 'could', 'would', 'should', 'there', 'these',
    'those', 'then', 'when', 'where', 'very', 'all', 'each', 'every',
    'both', 'most', 'some', 'such', 'no', 'nor', 'not', 'only'
}

def normalize_word(word):
    """
    Normalize word to base form (handle singular/plural)
    Simple rule-based approach that covers most cases
    """
    word = word.lower().strip()
    
    # Skip very short words
    if len(word) < 3:
        return word
    
    # List of irregular plurals to handle
    irregular = {
        'is': 'is',
        'are': 'are',
        'was': 'was',
        'were': 'were',
        'has': 'has',
        'have': 'have',
        'does': 'does',
        'do': 'do',
        'goes': 'go',
        'boxes': 'box',
        'foxes': 'fox',
        'classes': 'class',
        'passes': 'pass',
        'children': 'child',
        'men': 'man',
        'women': 'woman',
        'teeth': 'tooth',
        'feet': 'foot',
        'geese': 'goose',
        'mice': 'mouse',
        'people': 'person',
        'oxen': 'ox'
    }
    
    if word in irregular:
        return irregular[word]
    
    # Handle common plural patterns (most common cases)
    # Rule: Remove 's' or 'es' from end for plural
    
    # Words ending in 'ies' -> change to 'y'
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    
    # Words ending in 'es' (after ss, x, z, ch, sh)
    if word.endswith('sses'):
        return word[:-2]  # classes -> class
    if word.endswith('xes') or word.endswith('zes') or word.endswith('ches') or word.endswith('shes'):
        return word[:-2]  # boxes -> box, churches -> church
    
    # Words ending in 'ves' (from words ending in 'f' or 'fe')
    if word.endswith('ves'):
        return word[:-3] + 'f'  # leaves -> leaf
    
    # Simple 's' ending
    if word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    
    # Default: return as is
    return word

def extract_keywords(text):
    """
    Extract important keywords from text
    - Convert to lowercase
    - Remove special characters
    - Split into words
    - Normalize plural forms
    - Remove stopwords
    - Return set of meaningful keywords
    """
    text = str(text).lower()
    
    # Remove special characters but keep hyphens and underscores for technical terms
    text = re.sub(r'[^\w\s\-_]', ' ', text)
    
    # Split into words
    words = text.split()
    
    # Filter: remove stopwords, single characters, very short words
    keywords = set()
    for word in words:
        word = word.strip('-_')
        # Keep words that are:
        # - Not stopwords
        # - Longer than 2 characters (reduced from 3 to catch more relevant terms)
        # - Not just numbers
        if word and word not in STOPWORDS and len(word) > 1 and not word.isdigit():
            # Normalize to singular form
            normalized = normalize_word(word)
            keywords.add(normalized)
    
    return keywords

def get_string_similarity(str1, str2):
    """
    Calculate string similarity ratio between two strings
    Returns value between 0 and 1
    """
    matcher = SequenceMatcher(None, str1.lower(), str2.lower())
    return matcher.ratio()

def score_answer_by_keywords(student_answer, correct_answer, verbose=False):
    """
    Score student answer by comparing with correct answer
    Uses a multi-tier approach:
    1. Exact match check
    2. String similarity check (for typos/minor differences)
    3. Keyword-based matching (for paraphrased answers)
    
    Returns:
        - keywords_correct: Keywords found in correct answer
        - keywords_student: Keywords found in student answer
        - matched_keywords: Keywords that appear in both
        - keyword_match_rate: Percentage of correct keywords found in student answer
        - score: 0-10 score based on matching
        - is_correct: Boolean (True if match_rate >= 50%)
    """
    
    # Step 1: Check for exact match (case-insensitive, ignoring extra whitespace)
    student_clean = ' '.join(student_answer.lower().split())
    correct_clean = ' '.join(correct_answer.lower().split())
    
    # Remove all punctuation for better comparison
    student_clean_stripped = re.sub(r'[^\w\s]', ' ', student_clean)
    correct_clean_stripped = re.sub(r'[^\w\s]', ' ', correct_clean)
    student_clean_stripped = ' '.join(student_clean_stripped.split())
    correct_clean_stripped = ' '.join(correct_clean_stripped.split())
    
    if student_clean_stripped == correct_clean_stripped:
        # EXACT MATCH - Full marks!
        if verbose:
            print(f"✓ EXACT MATCH (stripped) - Full marks awarded!")
        return {
            'keywords_correct': set(),
            'keywords_student': set(),
            'matched_keywords': set(),
            'keyword_match_rate': 1.0,
            'score': 10.0,
            'is_correct': True,
            'quality': 'Excellent',
            'confidence': 'High',
            'match_method': 'exact'
        }
    
    # Also check original exact match
    if student_clean == correct_clean:
        if verbose:
            print(f"✓ EXACT MATCH (original) - Full marks awarded!")
        return {
            'keywords_correct': set(),
            'keywords_student': set(),
            'matched_keywords': set(),
            'keyword_match_rate': 1.0,
            'score': 10.0,
            'is_correct': True,
            'quality': 'Excellent',
            'confidence': 'High',
            'match_method': 'exact_original'
        }
    
    # Step 2: Check string similarity (handles typos, minor differences)
    similarity = get_string_similarity(student_clean, correct_clean)
    
    if similarity > 0.92:
        # Very similar - Near perfect match
        score = 9.8
        match_rate = 0.98
        is_correct = True
        method = 'similarity'
        if verbose:
            print(f"✓ NEAR-PERFECT MATCH (similarity: {similarity:.1%}) - {score:.1f}/10")
    elif similarity > 0.85:
        # Good similarity - High confidence
        score = 9.5
        match_rate = 0.95
        is_correct = True
        method = 'similarity'
        if verbose:
            print(f"✓ VERY SIMILAR (similarity: {similarity:.1%}) - {score:.1f}/10")
    elif similarity > 0.75:
        # Acceptable similarity - Good match
        score = 9.0
        match_rate = 0.90
        is_correct = True
        method = 'similarity'
        if verbose:
            print(f"✓ SIMILAR (similarity: {similarity:.1%}) - {score:.1f}/10")
    elif similarity > 0.65:
        # Moderate similarity - Mostly correct
        score = 8.0
        match_rate = 0.80
        is_correct = True
        method = 'similarity'
        if verbose:
            print(f"≈ MODERATELY SIMILAR (similarity: {similarity:.1%}) - {score:.1f}/10")
    else:
        # Step 3: Use keyword matching for different phrasings
        # Extract keywords from both answers
        correct_keywords = extract_keywords(correct_answer)
        student_keywords = extract_keywords(student_answer)
        
        # Find matching keywords
        matched_keywords = correct_keywords.intersection(student_keywords)
        
        # Calculate match rate
        if len(correct_keywords) == 0:
            match_rate = 1.0 if len(student_keywords) == 0 else 0.0
        else:
            match_rate = len(matched_keywords) / len(correct_keywords)
        
        # Score based on keyword match rate with adjusted thresholds
        # 100% = 10.0, 90% = 9.5, 80% = 9.0, 70% = 8.5, 60% = 8.0, 50% = 7.0, below 50% = less
        if match_rate >= 0.95:
            score = 10.0
        elif match_rate >= 0.85:
            score = 9.5
        elif match_rate >= 0.75:
            score = 9.0
        elif match_rate >= 0.65:
            score = 8.5
        elif match_rate >= 0.55:
            score = 8.0
        elif match_rate >= 0.45:
            score = 7.0
        elif match_rate >= 0.35:
            score = 6.0
        else:
            score = max(2.0, match_rate * 10)
        
        method = 'keywords'
        
        if verbose:
            print(f"Correct Answer Keywords ({len(correct_keywords)}): {sorted(correct_keywords)}")
            print(f"Student Keywords ({len(student_keywords)}): {sorted(student_keywords)}")
            print(f"Matched Keywords ({len(matched_keywords)}): {sorted(matched_keywords)}")
            print(f"Match Rate: {match_rate:.1%}")
            print(f"Score: {score:.1f}/10")
        
        return {
            'keywords_correct': correct_keywords,
            'keywords_student': student_keywords,
            'matched_keywords': matched_keywords,
            'keyword_match_rate': match_rate,
            'score': score,
            'is_correct': match_rate >= 0.40,  # Lowered from 0.50 to 0.40 for more lenient matching
            'quality': get_quality_rating(match_rate),
            'confidence': get_confidence_level(match_rate),
            'match_method': method
        }
    
    # Return similarity-based result
    return {
        'keywords_correct': set(),
        'keywords_student': set(),
        'matched_keywords': set(),
        'keyword_match_rate': match_rate,
        'score': score,
        'is_correct': is_correct,
        'quality': get_quality_rating(match_rate),
        'confidence': get_confidence_level(match_rate),
        'match_method': method
    }

def get_quality_rating(match_rate):
    """Get quality rating based on keyword match rate"""
    if match_rate >= 0.90:
        return "Excellent"
    elif match_rate >= 0.70:
        return "Good"
    elif match_rate >= 0.50:
        return "Fair"
    else:
        return "Poor"

def get_confidence_level(match_rate):
    """Get confidence level based on keyword match rate"""
    if match_rate >= 0.75:
        return "High"
    elif match_rate >= 0.50:
        return "Medium"
    else:
        return "Low"

# ==================== TEST ====================
if __name__ == "__main__":
    print("=" * 80)
    print("KEYWORD-BASED ANSWER SCORING TEST")
    print("=" * 80)
    
    test_cases = [
        {
            'name': 'Perfect Match',
            'correct': 'A variable is a named memory location that stores a single value while an object is a complex data structure',
            'student': 'A variable is a named memory location that stores a single value while an object is a complex data structure'
        },
        {
            'name': 'Partial Match',
            'correct': 'A variable is a named memory location that stores a single value while an object is a complex data structure',
            'student': 'Variable stores single value, object has complex data'
        },
        {
            'name': 'Poor Match',
            'correct': 'A variable is a named memory location that stores a single value while an object is a complex data structure',
            'student': 'A variable and object are different things'
        },
        {
            'name': 'Different Phrasing',
            'correct': 'A list is mutable and can be modified after creation',
            'student': 'Lists are mutable meaning you can change them after they are created'
        }
    ]
    
    for test in test_cases:
        print(f"\n--- {test['name']} ---")
        print(f"Correct: {test['correct'][:70]}...")
        print(f"Student: {test['student'][:70]}...")
        
        result = score_answer_by_keywords(test['student'], test['correct'], verbose=True)
        print()

