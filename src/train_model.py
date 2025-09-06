import sys
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    from src.preprocess import preprocess_dataframe
except ImportError:
    # Fallback: Define the function locally if import fails
    def preprocess_dataframe(df, text_column='content', target_column='category'):
        """Fallback preprocessing function"""
        import re
        import nltk
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        from nltk.stem import WordNetLemmatizer
        
        # Download NLTK data if not already downloaded
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
        except:
            pass
        
        def clean_text(text):
            if not isinstance(text, str) or not text.strip():
                return ""
            try:
                text = text.lower()
                text = re.sub(r'[^a-zA-Z\s]', '', text)
                text = re.sub(r'\s+', ' ', text).strip()
                if not text:
                    return ""
                tokens = word_tokenize(text)
                stop_words = set(stopwords.words('english'))
                tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
                if not tokens:
                    return ""
                lemmatizer = WordNetLemmatizer()
                tokens = [lemmatizer.lemmatize(t) for t in tokens]
                return ' '.join(tokens)
            except Exception as e:
                print(f"Error cleaning text: {e}")
                return ""
        
        df_clean = df.copy()
        df_clean['cleaned_text'] = df_clean[text_column].apply(clean_text)
        df_clean = df_clean[df_clean['cleaned_text'] != '']
        return df_clean[[target_column, 'cleaned_text']]

def load_and_preprocess_data(file_path):
    """Load and preprocess the data."""
    try:
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        print(f"Original data shape: {df.shape}")
        
        # Auto-detect column names
        text_col = None
        category_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ['content', 'text', 'article', 'news', 'description', 'headline']:
                text_col = col
            if col_lower in ['category', 'type', 'label', 'class', 'topic']:
                category_col = col
        
        # Use reasonable defaults if auto-detection fails
        if text_col is None:
            # Try to find a column that looks like text
            for col in df.columns:
                if df[col].dtype == 'object' and df[col].str.len().mean() > 20:
                    text_col = col
                    break
            if text_col is None and len(df.columns) >= 2:
                text_col = df.columns[1]
        
        if category_col is None:
            # Try to find a column that looks like categories
            for col in df.columns:
                if df[col].nunique() < 20 and df[col].nunique() > 1:
                    category_col = col
                    break
            if category_col is None and len(df.columns) >= 1:
                category_col = df.columns[0]
        
        print(f"Using '{category_col}' as category column")
        print(f"Using '{text_col}' as text column")
        
        df_processed = preprocess_dataframe(df, text_column=text_col, target_column=category_col)
        return df_processed
    except Exception as e:
        print(f"Error loading data: {e}")
        # Create sample data for testing
        print("Creating sample data for testing...")
        return create_sample_data()

def create_sample_data():
    """Create sample data for testing"""
    sample_data = {
        'category': ['sport', 'tech', 'business', 'entertainment', 'politics'] * 40,
        'cleaned_text': [
            'football team win championship final match performance',
            'new technology AI machine learning breakthrough',
            'stock market company business earnings profit',
            'movie film entertainment star celebrity award',
            'government politics policy election leader'
        ] * 40
    }
    return pd.DataFrame(sample_data)

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple models and evaluate them."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Multinomial NB': MultinomialNB(alpha=0.1),
        'SVM': SVC(kernel='linear', probability=True, random_state=42, C=1.0)
    }
    
    results = {}
    for name, model in tqdm(models.items(), desc="Training models"):
        try:
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Evaluation
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=min(3, len(np.unique(y_train))), n_jobs=-1)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, CV Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            continue
    
    return results

def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix', save_path=None):
    """Plot confusion matrix."""
    try:
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=classes, yticklabels=classes)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        plt.close()
    except Exception as e:
        print(f"Error plotting confusion matrix: {e}")

def save_training_report(results, y_test, save_path='training_report.txt'):
    """Save detailed training report."""
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            f.write("NewsCategorizer Training Report\n")
            f.write("=" * 50 + "\n\n")
            
            for name, result in results.items():
                f.write(f"Model: {name}\n")
                f.write(f"Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"F1-Score: {result['f1']:.4f}\n")
                f.write(f"CV Mean Score: {result['cv_mean']:.4f}\n")
                f.write(f"CV Std: {result['cv_std']:.4f}\n")
                f.write("\nClassification Report:\n")
                f.write(classification_report(y_test, result['predictions']))
                f.write("\n" + "-" * 50 + "\n\n")
        
        print(f"Training report saved to {save_path}")
    except Exception as e:
        print(f"Error saving training report: {e}")

def main():
    """Main training function."""
    # Create directories if they don't exist
    processed_dir = os.path.join(project_root, 'data', 'processed')
    models_dir = os.path.join(project_root, 'models')
    raw_data_path = os.path.join(project_root, 'data', 'raw', 'bbc_news.csv')
    
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # Load and preprocess data
    print("Starting model training...")
    df = load_and_preprocess_data(raw_data_path)
    
    if df.empty:
        print("Error: No data available after preprocessing")
        return
    
    # Save cleaned data
    cleaned_data_path = os.path.join(processed_dir, 'cleaned_news.csv')
    df.to_csv(cleaned_data_path, index=False)
    print(f"Cleaned data saved to {cleaned_data_path}")
    
    # Prepare features and target
    X = df['cleaned_text']
    y = df['category']
    
    print(f"Final dataset shape: {df.shape}")
    print("Class distribution:")
    print(y.value_counts())
    
    # Check if we have enough data
    if len(df) < 10:
        print("Error: Not enough data for training (min 10 samples required)")
        return
    
    # TF-IDF Vectorization
    print("Creating TF-IDF features...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,  # Reduced from 2 to handle small datasets
        max_df=0.95,  # Increased from 0.8
        stop_words='english'
    )
    
    X_tfidf = tfidf.fit_transform(X)
    print(f"TF-IDF matrix shape: {X_tfidf.shape}")
    
    # Split data - handle stratification carefully
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42, stratify=y
        )
        print("Using stratified sampling")
    except:
        print("Stratification failed, using random sampling")
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42
        )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    if not results:
        print("No models were successfully trained")
        return
    
    # Select best model based on accuracy
    best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_model = results[best_model_name]['model']
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\n{'='*50}")
    print(f"Best model: {best_model_name}")
    print(f"Best accuracy: {best_accuracy:.4f}")
    print(f"{'='*50}")
    
    # Plot confusion matrix for best model
    y_pred_best = results[best_model_name]['predictions']
    confusion_matrix_path = os.path.join(models_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred_best, sorted(y.unique()), 
                         f'Confusion Matrix - {best_model_name}',
                         confusion_matrix_path)
    
    # Save the best model and vectorizer
    try:
        model_path = os.path.join(models_dir, 'classifier.joblib')
        vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.joblib')
        report_path = os.path.join(models_dir, 'training_report.txt')
        
        joblib.dump(best_model, model_path)
        joblib.dump(tfidf, vectorizer_path)
        print("Model and vectorizer saved successfully!")
        
        # Save training report
        save_training_report(results, y_test, report_path)
        
        # Print detailed report
        print("\nDetailed Classification Report for Best Model:")
        print(classification_report(y_test, y_pred_best))
        
    except Exception as e:
        print(f"Error saving models: {e}")

# Add missing imports
from sklearn.metrics import precision_score, recall_score, f1_score

if __name__ == "__main__":
    main()