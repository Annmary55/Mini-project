import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ================== Page Configuration ================== #
st.set_page_config(
    page_title="News Categorization System",
    
    layout="wide"
)

# ================== Session State Initialization ================== #
if 'page' not in st.session_state:
    st.session_state.page = 'home'

# ================== Custom CSS ================== #
st.markdown("""
<style>
    /* Main title styling */
    .main-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 700;
        color: #2c3e50;
        margin-bottom: 2rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Card styling */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    div[data-testid="stVerticalBlock"] > div:has(div.element-container) {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    /* Section headers */
    .section-header {
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        color: #34495e;
        margin-bottom: 1.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
    }
    
    /* Text area styling */
    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid #e9ecef;
        background: #f8f9fa;
        font-size: 14px;
    }
    
    .stTextArea textarea:focus {
        border-color: #3498db;
        background: white;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #3498db, #2980b9);
        color: white;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-size: 16px;
        font-weight: 600;
        border: none;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(52, 152, 219, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2980b9, #21618c);
        box-shadow: 0 6px 20px rgba(52, 152, 219, 0.4);
        transform: translateY(-2px);
    }
    
    /* File uploader styling */
    .stFileUploader {
        background: #ecf0f1;
        border: 2px dashed #bdc3c7;
        border-radius: 12px;
        padding: 1rem;
    }
    
    /* Result card styling */
    .result-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .category-label {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 0.5rem;
        font-weight: 500;
    }
    
    .category-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 2rem;
    }
    
    .confidence-label {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Hide deploy button */
    .stDeployButton {display: none;}
    
    /* Hide top right menu and deploy button */
    button[kind="header"] {display: none;}
    
    /* Hide the entire header toolbar */
    [data-testid="stToolbar"] {display: none;}
    
    /* Hide sidebar collapse button if needed */
    [data-testid="collapsedControl"] {display: none;}
    
    /* Progress bar custom styling */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #00b894, #00cec9);
        border-radius: 15px;
    }
    
    /* Home screen styling */
    .hero-section {
        text-align: center;
        padding: 3rem 2rem;
        background: white;
        border-radius: 20px;
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
        margin: 2rem auto;
        max-width: 900px;
    }
    
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #3498db, #2980b9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    
    .hero-subtitle {
        font-size: 1.3rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
        line-height: 1.6;
    }
    
    .feature-card {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        height: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 35px rgba(0,0,0,0.15);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 0.5rem;
    }
    
    .feature-desc {
        color: #7f8c8d;
        font-size: 1rem;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# ================== Load Model and Vectorizer ================== #
@st.cache_resource
def load_model_and_vectorizer():
    try:
        model = joblib.load("news_model.pkl")
        vectorizer = joblib.load("vectorizer.pkl")
        return model, vectorizer
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please ensure 'news_model.pkl' and 'vectorizer.pkl' are in the same directory.")
        return None, None

# Category mapping
CATEGORIES = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}

CATEGORY_COLORS = {
    "World": "#e74c3c",
    "Sports": "#f39c12",
    "Business": "#27ae60",
    "Sci/Tech": "#9b59b6"
}

# ================== HOME PAGE ================== #
def show_home_page():
    st.markdown('<h1 class="main-title"> News Categorization System</h1>', unsafe_allow_html=True)
    
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <h2 class="hero-title">Welcome!</h2>
        <p class="hero-subtitle">
            An intelligent system that automatically categorizes news articles into 
            <strong>World</strong>, <strong>Sports</strong>, <strong>Business</strong>, or <strong>Sci/Tech</strong> 
            using advanced machine learning algorithms.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
   
    # Get Started Section
    st.markdown("""
    <div style="text-align: center; max-width: 600px; margin: 0 auto;">
        <h3 style="color: #2c3e50; margin-bottom: 1.5rem;">Ready to categorize your news?</h3>
        <p style="color: #7f8c8d; font-size: 1.1rem; margin-bottom: 2rem;">
            Click the button below to access the categorization dashboard and start analyzing news articles.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Center the button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Get Started", use_container_width=True):
            st.session_state.page = 'categorize'
            st.rerun()
    
    # Footer
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; color: #95a5a6; font-size: 0.9rem; padding: 2rem;">
        <p>Powered by <strong>LinearSVC</strong> with <strong>TF-IDF Vectorization</strong></p>
        <p style="margin-top: 0.5rem;">Advanced Natural Language Processing for News Classification</p>
    </div>
    """, unsafe_allow_html=True)

# ================== CATEGORIZATION PAGE ================== #
def show_categorization_page():
    # Back button
    if st.button("← Back to Home"):
        st.session_state.page = 'home'
        st.rerun()
    
    st.markdown('<h1 class="main-title"> News Categorization System</h1>', unsafe_allow_html=True)
    
    # Load model
    model, vectorizer = load_model_and_vectorizer()
    
    # Layout
    col1, col2 = st.columns([1, 1], gap="large")
    
    # ================== Left Column: Upload News Article ================== #
    with col1:
        st.markdown('<div class="section-header">Upload News Article</div>', unsafe_allow_html=True)
        
        # Text area for pasting news
        news_text = st.text_area(
            "",
            height=250,
            placeholder="Paste your news article text here...",
            label_visibility="collapsed"
        )
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Or choose a file to upload",
            type=['txt', 'csv'],
            help="Upload a text file containing the news article"
        )
        
        # Handle file upload
        if uploaded_file is not None:
            try:
                content = uploaded_file.read().decode('utf-8')
                news_text = content
                st.success(f" File '{uploaded_file.name}' loaded successfully!")
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Categorize button
        categorize_button = st.button(" Categorize", use_container_width=True)
    
    # ================== Right Column: Output Panel ================== #
    with col2:
        st.markdown('<div class="section-header">Output Panel</div>', unsafe_allow_html=True)
        
        if categorize_button:
            if not news_text or news_text.strip() == "":
                st.warning("Please enter some text first!")
            elif model is None or vectorizer is None:
                st.error(" Model not loaded. Cannot perform categorization.")
            else:
                with st.spinner("Categorizing..."):
                    try:
                        # Transform the input text
                        text_features = vectorizer.transform([news_text])
                        
                        # Predict
                        prediction = model.predict(text_features)[0]
                        
                        # Get decision function scores for confidence
                        decision_scores = model.decision_function(text_features)[0]
                        
                        # Calculate confidence (using softmax-like normalization)
                        exp_scores = np.exp(decision_scores - np.max(decision_scores))
                        probabilities = exp_scores / exp_scores.sum()
                        confidence = probabilities[prediction - 1] * 100
                        
                        # Get category name
                        category_name = CATEGORIES.get(prediction, "Unknown")
                        category_color = CATEGORY_COLORS.get(category_name, "#3498db")
                        
                        # Display results
                        #st.markdown('<div class="result-card">', unsafe_allow_html=True)
                        
                        st.markdown('<p class="category-label">Predicted Category</p>', unsafe_allow_html=True)
                        st.markdown(
                            f'<p class="category-value" style="color: {category_color};">{category_name}</p>',
                            unsafe_allow_html=True
                        )
                        
                        #st.markdown('<p class="confidence-label">Confidence Score</p>', unsafe_allow_html=True)
                        #st.progress(confidence / 100)
                        #st.markdown(
                           # f'<p style="text-align: center; font-size: 1.5rem; font-weight: 600; color: #2c3e50;">{confidence:.2f}%</p>',
                            #unsafe_allow_html=True
                       # )
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        
                    
                    except Exception as e:
                        st.error(f" Error during categorization: {str(e)}")
        else:
            # Placeholder when no results
            st.markdown(
                '<div style="text-align: center; color: #95a5a6; font-style: italic; margin-top: 100px; font-size: 1.2rem;">'
                'Results will appear here after categorization'
                '</div>',
                unsafe_allow_html=True
            )

# ================== PAGE ROUTING ================== #
if st.session_state.page == 'home':
    show_home_page()
else:
    show_categorization_page()