import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    print("NLTK downloads may require manual intervention")

def clean_text(text, min_word_length=2, preserve_numbers=False):
    """
    Enhanced text cleaning that handles short texts better.
    
    Args:
        text (str): Input text to clean
        min_word_length (int): Minimum word length to keep
        preserve_numbers (bool): Whether to preserve numbers
        
    Returns:
        str: Cleaned text
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Quick length check - if text is very short, return as is with basic cleaning
    if len(text.strip()) < 30:
        # Basic cleaning for short texts
        text = text.lower().strip()
        text = re.sub(r'[^\w\s]', '', text)  # Keep letters, numbers, spaces
        text = re.sub(r'\s+', ' ', text)
        return text if len(text) >= 10 else ""  # Minimum 10 chars
    
    try:
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but preserve basic punctuation and numbers
        if preserve_numbers:
            text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Keep letters, numbers, spaces
        else:
            text = re.sub(r'[^a-zA-Z\s]', '', text)  # Keep only letters and spaces
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        if not text:
            return ""
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords but be less aggressive
        stop_words = set(stopwords.words('english'))
        # Keep some important stopwords that carry meaning
        important_stopwords = {'not', 'no', 'very', 'too', 'more', 'most', 'less', 'least'}
        stop_words = stop_words - important_stopwords
        
        tokens = [token for token in tokens if token not in stop_words and len(token) >= min_word_length]
        
        if not tokens:
            return ""
        
        # Lemmatization (optional for short texts)
        if len(tokens) > 3:  # Only lemmatize if we have enough words
            lemmatizer = WordNetLemmatizer()
            tokens = [lemmatizer.lemmatize(token) for token in tokens]
        
        cleaned_text = ' '.join(tokens)
        
        # Final length check - be more permissive
        if len(cleaned_text) < 15:  # Reduced minimum length
            return cleaned_text if len(cleaned_text) >= 10 else ""
            
        return cleaned_text
    
    except Exception as e:
        print(f"Error cleaning text: {e}")
        # Fallback: basic cleaning
        try:
            text = text.lower().strip()
            text = re.sub(r'[^\w\s]', '', text)
            text = re.sub(r'\s+', ' ', text)
            return text if len(text) >= 10 else ""
        except:
            return ""

def preprocess_dataframe(df, text_column='text', target_column='category', min_text_length=15):
    """
    Preprocess entire dataframe with better handling of short texts.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of text column
        target_column (str): Name of target column
        min_text_length (int): Minimum text length to keep after cleaning
        
    Returns:
        pd.DataFrame: Preprocessed dataframe
    """
    try:
        df_clean = df.copy()
        print("Cleaning text data...")
        
        # Clean text column with enhanced cleaning
        df_clean['cleaned_text'] = df_clean[text_column].apply(
            lambda x: clean_text(x, min_word_length=2, preserve_numbers=True)
        )
        
        # Remove empty texts but be more permissive with length
        initial_count = len(df_clean)
        df_clean = df_clean[
            (df_clean['cleaned_text'] != '') & 
            (df_clean['cleaned_text'].str.len() >= min_text_length)
        ]
        final_count = len(df_clean)
        
        print(f"Removed {initial_count - final_count} rows after cleaning")
        print(f"Final dataset size: {final_count}")
        
        # Show sample of cleaned texts
        print("\nSample cleaned texts:")
        for i, (orig, cleaned) in enumerate(zip(df_clean[text_column].head(3), df_clean['cleaned_text'].head(3))):
            print(f"{i+1}. Original: {orig[:100]}...")
            print(f"   Cleaned: {cleaned}")
            print()
        
        return df_clean[[target_column, 'cleaned_text']]
    
    except Exception as e:
        print(f"Error preprocessing dataframe: {e}")
        return pd.DataFrame()

# Additional utility function for short text handling
def quick_clean(text):
    """
    Quick cleaning for very short texts - less aggressive
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower().strip()
    # Remove excessive punctuation but keep basic structure
    text = re.sub(r'[^\w\s\.\,\!\?]', '', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text if len(text) >= 8 else ""  # Very minimal length requirement

# Test the enhanced cleaning
if __name__ == "__main__":
    # Test cases
    test_texts = [
        "Stock market up!",  # Very short
        "Tech companies report strong earnings. Apple and Microsoft lead gains.",  # Medium
        "The",  # Too short
        "Football team wins championship 3-2 in final match",  # Short with numbers
        "A",  # Single character
        ""  # Empty
    ]
    
    print("Testing enhanced text cleaning:")
    print("=" * 50)
    
    for i, text in enumerate(test_texts):
        cleaned = clean_text(text)
        print(f"{i+1}. Original: '{text}'")
        print(f"   Cleaned: '{cleaned}'")
        print(f"   Length: {len(cleaned)}")
        print()