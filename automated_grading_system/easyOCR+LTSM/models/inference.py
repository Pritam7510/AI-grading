import pickle
import numpy as np
import tensorflow as tf
import keras
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K
from tensorflow.keras.losses import MeanSquaredError
import os
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY', '')

# Get the directory where this file is located
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# Load Tokenizer
tokenizer_path = os.path.join(current_dir, "tokenizer.pkl")
try:
    with open(tokenizer_path, "rb") as handle:
        tokenizer = pickle.load(handle)
    logger.info(f"Tokenizer loaded successfully from {tokenizer_path}")
except FileNotFoundError:
    logger.error(f"Tokenizer not found at {tokenizer_path}")
    raise
except Exception as e:
    logger.error(f"Error loading tokenizer: {e}")
    raise

# Define Custom Functions
@keras.saving.register_keras_serializable()
def euclidean_output_shape(shapes):
    shape1, shape2 = shapes
    return (shape1[0], 1)

@keras.saving.register_keras_serializable()
def euclidean_distance(vects):
    x, y = vects
    sum_square = K.sum(K.square(x - y), axis=1, keepdims=True)
    return K.sqrt(K.maximum(sum_square, K.epsilon()))

# Load the model with custom objects
model_path = os.path.join(current_dir, "siamese_lstm_model.h5")

try:
    model = load_model(model_path, custom_objects={
        "euclidean_distance": euclidean_distance,
        "mse": MeanSquaredError()
    })
    logger.info(f"Model loaded successfully from {model_path}")
except FileNotFoundError:
    logger.error(f"Model not found at {model_path}")
    raise
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise


# model = load_model(model_path, custom_objects={
#     "euclidean_output_shape": euclidean_output_shape,
#     "euclidean_distance": euclidean_distance
# })

# Function to Predict Score
def predict_answer_score(question, answer):
    """
    Predict answer score using the Siamese LSTM model.
    
    Args:
        question: Question text (string)
        answer: Answer text (string)
        
    Returns:
        Score between 0-10 (float)
    """
    try:
        if not question or not answer:
            logger.error("Question or answer is empty")
            raise ValueError("Question and answer cannot be empty")
        
        # Convert to sequences
        question_seq = tokenizer.texts_to_sequences([question])
        answer_seq = tokenizer.texts_to_sequences([answer])
        
        # Handle case where text is not in tokenizer vocabulary
        if not question_seq or not answer_seq:
            logger.warning(f"Text not in vocabulary. Q: {question}, A: {answer}")
            # Return neutral score if vocabulary issue
            return 5.0

        # Pad sequences
        question_pad = tf.keras.preprocessing.sequence.pad_sequences(question_seq, maxlen=100)
        answer_pad = tf.keras.preprocessing.sequence.pad_sequences(answer_seq, maxlen=100)

        # Get prediction (returns value between 0-1 typically)
        raw_score = model.predict([question_pad, answer_pad], verbose=0)[0][0]
        
        # Scale to 0-10 range
        score = float(raw_score) * 10.0
        
        # Ensure score is in valid range
        score = max(0.0, min(10.0, score))
        
        logger.debug(f"Predicted score: {score:.2f}/10 (raw: {raw_score:.4f})")
        return score
        
    except Exception as e:
        logger.error(f"Error predicting score: {e}", exc_info=True)
        raise
