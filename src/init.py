# Make src a Python package
from .preprocess import clean_text, preprocess_dataframe
from .predict import NewsClassifier, load_classifier
from .train_model import load_and_preprocess_data, train_and_evaluate_models

__version__ = "1.0.0"
__author__ = "NewsCategorizer Team"