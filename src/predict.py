import joblib
import numpy as np
import pandas as pd
import os
import sys

# Add the project root to Python path to ensure imports work
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    from src.preprocess import clean_text
except ImportError:
    # Fallback clean_text implementation if import fails
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    
    # Download NLTK data if not available
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
    except:
        pass
    
    def clean_text(text, min_word_length=2, preserve_numbers=True):
        """
        Enhanced text cleaning that handles short texts better.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Quick length check
        if len(text.strip()) < 15:
            text = text.lower().strip()
            text = re.sub(r'[^\w\s]', '', text)
            text = re.sub(r'\s+', ' ', text)
            return text if len(text) >= 8 else ""
        
        try:
            text = text.lower()
            
            if preserve_numbers:
                text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
            else:
                text = re.sub(r'[^a-zA-Z\s]', '', text)
            
            text = re.sub(r'\s+', ' ', text).strip()
            
            if not text:
                return ""
            
            tokens = word_tokenize(text)
            
            stop_words = set(stopwords.words('english'))
            important_stopwords = {'not', 'no', 'very', 'too', 'more', 'most'}
            stop_words = stop_words - important_stopwords
            
            tokens = [token for token in tokens if token not in stop_words and len(token) >= min_word_length]
            
            if not tokens:
                return ""
            
            if len(tokens) > 2:
                lemmatizer = WordNetLemmatizer()
                tokens = [lemmatizer.lemmatize(token) for token in tokens]
            
            cleaned_text = ' '.join(tokens)
            
            return cleaned_text if len(cleaned_text) >= 10 else ""
        
        except Exception as e:
            # Fallback basic cleaning
            text = text.lower().strip()
            text = re.sub(r'[^\w\s]', '', text)
            text = re.sub(r'\s+', ' ', text)
            return text if len(text) >= 8 else ""

class NewsClassifier:
    def __init__(self, model_path=None, vectorizer_path=None):
        """
        Initialize the News Classifier.
        """
        # Set default paths if not provided
        if model_path is None:
            model_path = os.path.join(project_root, 'models', 'classifier.joblib')
        if vectorizer_path is None:
            vectorizer_path = os.path.join(project_root, 'models', 'tfidf_vectorizer.joblib')
        
        # Fix path separators
        model_path = model_path.replace('/', os.sep).replace('\\', os.sep)
        vectorizer_path = vectorizer_path.replace('/', os.sep).replace('\\', os.sep)
        
        try:
            # Check if files exist
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            if not os.path.exists(vectorizer_path):
                raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")
            
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            self.classes = self.model.classes_
            self.is_loaded = True
            print(f"✅ Model loaded successfully from: {model_path}")
            print(f"✅ Vectorizer loaded successfully from: {vectorizer_path}")
            print(f"✅ Classes: {list(self.classes)}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.is_loaded = False
            self.model = None
            self.vectorizer = None
            self.classes = []
    
    def predict(self, text, min_length=15):
        """Predict category for a single text."""
        if not self.is_loaded:
            return "Error: Model not loaded", {}
        
        if not text or not isinstance(text, str):
            return "Invalid input", {}
        
        # Quick length check
        if len(text.strip()) < 10:
            return "Input text too short (min 10 chars required)", {}
        
        try:
            cleaned_text = clean_text(text, min_word_length=2, preserve_numbers=True)
            
            if not cleaned_text or len(cleaned_text) < min_length:
                # Try a more lenient cleaning approach
                cleaned_text = text.lower().strip()
                cleaned_text = re.sub(r'[^\w\s]', '', cleaned_text)
                cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
                
                if not cleaned_text or len(cleaned_text) < 8:
                    return "Text too short after cleaning", {}
            
            # Transform text
            text_vector = self.vectorizer.transform([cleaned_text])
            
            # Predict
            prediction = self.model.predict(text_vector)
            probabilities = self.model.predict_proba(text_vector)[0]
            
            # Create confidence dictionary
            confidence_scores = {
                str(self.classes[i]): float(probabilities[i]) 
                for i in range(len(self.classes))
            }
            
            # Sort by confidence
            confidence_scores = dict(sorted(confidence_scores.items(), 
                                         key=lambda x: x[1], reverse=True))
            
            return prediction[0], confidence_scores
        
        except Exception as e:
            print(f"Prediction error: {e}")
            return f"Error: {str(e)}", {}
    
    def predict_batch(self, texts, min_length=10):
        """Predict categories for multiple texts."""
        if not self.is_loaded:
            return []
        
        if not texts or not isinstance(texts, list):
            return []
        
        try:
            cleaned_texts = []
            valid_indices = []
            
            for i, text in enumerate(texts):
                if text and isinstance(text, str) and len(text.strip()) >= 10:
                    cleaned = clean_text(text, min_word_length=2, preserve_numbers=True)
                    if cleaned and len(cleaned) >= min_length:
                        cleaned_texts.append(cleaned)
                        valid_indices.append(i)
            
            if not cleaned_texts:
                return []
            
            # Transform texts
            text_vectors = self.vectorizer.transform(cleaned_texts)
            
            # Predict
            predictions = self.model.predict(text_vectors)
            probabilities = self.model.predict_proba(text_vectors)
            
            # Prepare results
            results = []
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                confidence = {str(self.classes[j]): float(prob[j]) for j in range(len(self.classes))}
                confidence = dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True))
                
                results.append({
                    'original_index': valid_indices[i],
                    'text': texts[valid_indices[i]],
                    'cleaned_text': cleaned_texts[i],
                    'prediction': pred,
                    'confidence': confidence,
                    'top_confidence': next(iter(confidence.items()))[1] if confidence else 0
                })
            
            # Sort by confidence score
            results.sort(key=lambda x: x['top_confidence'], reverse=True)
            return results
            
        except Exception as e:
            print(f"Batch prediction error: {e}")
            return []
    
    def get_model_info(self):
        """Get information about the loaded model."""
        if not self.is_loaded:
            return {"status": "not_loaded"}
        
        info = {
            "status": "loaded",
            "model_type": type(self.model).__name__,
            "classes": list(self.classes),
            "n_classes": len(self.classes),
        }
        
        # Add feature information if available
        try:
            if hasattr(self.vectorizer, 'get_feature_names_out'):
                info["features"] = self.vectorizer.get_feature_names_out().shape[0]
            else:
                info["features"] = "Unknown"
        except:
            info["features"] = "Unknown"
        
        return info

# Global classifier instance
classifier_instance = None

def load_classifier(model_path=None, vectorizer_path=None):
    """Load the classifier globally."""
    global classifier_instance
    try:
        classifier_instance = NewsClassifier(model_path, vectorizer_path)
        return classifier_instance
    except Exception as e:
        print(f"Failed to load classifier: {e}")
        return None

def get_classifier():
    """Get the global classifier instance."""
    global classifier_instance
    if classifier_instance is None:
        classifier_instance = load_classifier()
    return classifier_instance

# Test function
def test_classifier():
    """Test the classifier with sample texts"""
    classifier = get_classifier()
    if not classifier or not classifier.is_loaded:
        print("Classifier not loaded. Cannot test.")
        return
    
    test_texts = [
        "Stock market reaches record highs as technology companies report strong earnings",
        "Football team wins championship in dramatic final match",
        "New AI technology breakthrough announced by research team",
        "Short text",  # This should be too short
        "",  # Empty text
        "The government announced new economic policies today"
    ]
    
    print("Testing classifier with sample texts:")
    print("=" * 60)
    
    for i, text in enumerate(test_texts):
        print(f"\n{i+1}. Text: '{text}'")
        prediction, confidence = classifier.predict(text)
        print(f"   Prediction: {prediction}")
        if confidence:
            print(f"   Confidence: {confidence}")

if __name__ == "__main__":
    test_classifier()