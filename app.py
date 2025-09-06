import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime

# Import project modules
from src.predict import load_classifier, get_classifier
from src.preprocess import clean_text

# Set page config
st.set_page_config(
    page_title="NewsCategorizer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .confidence-bar {
        background: linear-gradient(90deg, #4CAF50 0%, #FFC107 50%, #F44336 100%);
        height: 8px;
        border-radius: 4px;
        margin: 8px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4CAF50 0%, #FFC107 50%, #F44336 100%);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models_cached():
    """Load ML models with caching."""
    return load_classifier()

def initialize_session_state():
    """Initialize session state variables."""
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    if 'batch_results' not in st.session_state:
        st.session_state.batch_results = []
    if 'model_info' not in st.session_state:
        st.session_state.model_info = {}

def get_category_color(category):
    """Get color for each category."""
    color_map = {
        'sport': '#FF6B6B',      # Red
        'tech': '#4ECDC4',       # Teal
        'business': '#45B7D1',   # Blue
        'entertainment': '#96CEB4', # Green
        'politics': '#FFEAA7',   # Yellow
        'unknown': '#DFE6E9'     # Gray
    }
    return color_map.get(category.lower(), color_map['unknown'])

def display_prediction_result(prediction, confidence_scores, input_text=""):
    """Display prediction results in a formatted way."""
    # Main prediction card
    color = get_category_color(prediction)
    st.markdown(f"""
    <div class="prediction-box" style="background-color: {color}; color: white;">
        <h2>🎯 Predicted Category: {prediction.upper()}</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Confidence scores
    st.subheader("📊 Confidence Levels")
    
    # Create progress bars for each category
    for category, score in confidence_scores.items():
        col1, col2, col3 = st.columns([2, 5, 1])
        with col1:
            st.markdown(f"**{category.upper()}**")
        with col2:
            st.progress(score)
        with col3:
            st.markdown(f"**{score:.1%}**")
    
    # Add to history
    if input_text:
        st.session_state.predictions_history.append({
            'timestamp': datetime.now().isoformat(),
            'text': input_text[:100] + "..." if len(input_text) > 100 else input_text,
            'prediction': prediction,
            'confidence': max(confidence_scores.values()) if confidence_scores else 0,
            'full_confidence': confidence_scores
        })

def display_batch_results(results):
    """Display batch classification results."""
    if not results:
        st.warning("No valid results to display")
        return
    
    st.subheader("📋 Batch Classification Results")
    st.info(f"Processed {len(results)} articles")
    
    # Summary statistics
    predictions = [r['prediction'] for r in results]
    prediction_counts = pd.Series(predictions).value_counts()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Articles", len(results))
    with col2:
        st.metric("Unique Categories", len(prediction_counts))
    with col3:
        avg_confidence = sum(r['top_confidence'] for r in results) / len(results) if results else 0
        st.metric("Avg Confidence", f"{avg_confidence:.1%}")
    
    # Pie chart of predictions
    fig = px.pie(
        values=prediction_counts.values,
        names=prediction_counts.index,
        title="Category Distribution",
        color=prediction_counts.index,
        color_discrete_map={cat: get_category_color(cat) for cat in prediction_counts.index}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results in expandable sections
    for i, result in enumerate(results):
        with st.expander(f"Article {i+1}: {result['prediction'].upper()} ({result['top_confidence']:.1%} confidence)"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write("**Text Preview:**")
                st.text(result['text'][:200] + "..." if len(result['text']) > 200 else result['text'])
            
            with col2:
                st.write("**Prediction Details:**")
                st.metric("Category", result['prediction'].upper())
                st.metric("Confidence", f"{result['top_confidence']:.1%}")
                
                # Top 3 confidence scores
                top_scores = list(result['confidence'].items())[:3]
                for cat, score in top_scores:
                    st.write(f"{cat}: {score:.1%}")

def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">📰 NewsCategorizer</h1>', unsafe_allow_html=True)
    st.markdown("### AI-Powered News Article Classification System")
    
    # Load models
    with st.spinner("🚀 Loading classification models..."):
        classifier = load_models_cached()
    
    if classifier is None or not classifier.is_loaded:
        st.error("❌ Failed to load models. Please ensure models are trained first.")
        st.info("Run: `python -m src.train_model` to train the models")
        return
    
    # Store model info
    st.session_state.model_info = classifier.get_model_info()
    
    # Sidebar
    st.sidebar.title("⚙️ Navigation")
    app_mode = st.sidebar.radio("Choose Mode:", 
                               ["Single Article", "Batch Processing", "Model Info", "History"])
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About NewsCategorizer:**
    - Classifies news articles into categories
    - Uses Machine Learning (NLP)
    - Trained on BBC News dataset
    - Supports: Sport, Tech, Business, Entertainment, Politics
    """)
    
    # Main content based on selected mode
    if app_mode == "Single Article":
        display_single_article_mode(classifier)
    elif app_mode == "Batch Processing":
        display_batch_mode(classifier)
    elif app_mode == "Model Info":
        display_model_info()
    elif app_mode == "History":
        display_history()

def display_single_article_mode(classifier):
    """Display single article classification interface."""
    st.header("📄 Single Article Classification")
    
    # Input methods
    input_method = st.radio("Input method:", 
                          ["Text Input", "File Upload"], 
                          horizontal=True)
    
    if input_method == "Text Input":
        user_input = st.text_area(
            "Paste news article content:",
            height=300,
            placeholder="Enter or paste the full news article text here...\n\nExample: 'The stock market reached record highs today as technology companies led gains...'",
            help="The model works best with complete articles (100+ words)"
        )
        
        if st.button("🎯 Classify Article", type="primary", use_container_width=True):
            if user_input.strip():
                with st.spinner("🔍 Analyzing article content..."):
                    # Simulate processing time for better UX
                    time.sleep(0.5)
                    prediction, confidence = classifier.predict(user_input)
                
                if prediction.startswith("Error"):
                    st.error(prediction)
                else:
                    display_prediction_result(prediction, confidence, user_input)
            else:
                st.warning("⚠️ Please enter some text to classify")
    
    else:  # File Upload
        uploaded_file = st.file_uploader(
            "Upload a text file or CSV with articles",
            type=['txt', 'csv'],
            help="For CSV files, ensure there's a 'text' column containing the articles"
        )
        
        if uploaded_file is not None:
            if uploaded_file.name.endswith('.csv'):
                try:
                    df = pd.read_csv(uploaded_file)
                    if 'text' not in df.columns:
                        st.error("CSV must contain a 'text' column with article content")
                        return
                    user_input = df['text'].iloc[0] if not df.empty else ""
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")
                    return
            else:
                user_input = uploaded_file.getvalue().decode()
            
            if user_input:
                st.text_area("Article Content", user_input, height=200)
                
                if st.button("📊 Classify Uploaded Article", type="primary"):
                    with st.spinner("Analyzing uploaded content..."):
                        prediction, confidence = classifier.predict(user_input)
                    
                    if prediction.startswith("Error"):
                        st.error(prediction)
                    else:
                        display_prediction_result(prediction, confidence, user_input)

def display_batch_mode(classifier):
    """Display batch processing interface."""
    st.header("📁 Batch Article Processing")
    
    uploaded_file = st.file_uploader(
        "Upload a CSV file with multiple articles",
        type=['csv'],
        help="CSV must contain a 'text' column with article content. Each row should be a separate article."
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if 'text' not in df.columns:
                st.error("CSV must contain a 'text' column")
                return
            
            st.success(f"✅ Loaded {len(df)} articles")
            st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🔍 Process All Articles", type="primary", use_container_width=True):
                with st.spinner(f"Processing {len(df)} articles..."):
                    results = classifier.predict_batch(df['text'].tolist())
                    st.session_state.batch_results = results
                
                display_batch_results(results)
                
        except Exception as e:
            st.error(f"Error processing file: {e}")

def display_model_info():
    """Display model information."""
    st.header("🤖 Model Information")
    
    if not st.session_state.model_info:
        st.warning("Model information not available")
        return
    
    info = st.session_state.model_info
    
    if info['status'] == 'loaded':
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Model Type", info['model_type'])
        with col2:
            st.metric("Number of Classes", info['n_classes'])
        with col3:
            st.metric("Features", info['features'])
        
        st.subheader("📊 Supported Categories")
        for i, category in enumerate(info['classes']):
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(f"<div style='background-color: {get_category_color(category)}; padding: 10px; border-radius: 5px; text-align: center; color: white;'>"
                           f"<b>{category.upper()}</b></div>", unsafe_allow_html=True)
            with col2:
                st.write(f"Category {i+1}")
        
        # Show sample predictions
        st.subheader("🎯 Try Sample Texts")
        samples = {
            "sport": "The football team won the championship after an exciting final match with amazing goals from the star player.",
            "tech": "New artificial intelligence breakthrough enables computers to understand human language with unprecedented accuracy.",
            "business": "Stock markets reached record highs as company earnings exceeded analyst expectations across multiple sectors.",
            "entertainment": "The new movie premiere attracted thousands of fans with spectacular visual effects and outstanding performances.",
            "politics": "Government officials announced new policies aimed at economic recovery and job creation in the coming year."
        }
        
        sample_choice = st.selectbox("Choose a sample category:", list(samples.keys()))
        if st.button("Test Sample"):
            with st.spinner("Testing sample..."):
                prediction, confidence = get_classifier().predict(samples[sample_choice])
                display_prediction_result(prediction, confidence)
    
    else:
        st.error("Model not loaded properly")

def display_history():
    """Display prediction history."""
    st.header("📜 Prediction History")
    
    if not st.session_state.predictions_history:
        st.info("No predictions made yet. Classify some articles to see history here.")
        return
    
    # Convert to dataframe for display
    history_df = pd.DataFrame(st.session_state.predictions_history)
    
    # Show summary
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Predictions", len(history_df))
    with col2:
        avg_conf = history_df['confidence'].mean()
        st.metric("Average Confidence", f"{avg_conf:.1%}")
    
    # Show history table
    st.dataframe(
        history_df[['timestamp', 'prediction', 'confidence', 'text']],
        use_container_width=True
    )
    
    # Clear history button
    if st.button("🗑️ Clear History", type="secondary"):
        st.session_state.predictions_history = []
        st.rerun()

if __name__ == "__main__":
    main()