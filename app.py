import streamlit as st
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# -------------------------------
# Initial Setup
# -------------------------------
st.set_page_config(
    page_title="Fact_Check ML Prediction System",
    page_icon="📰",
    layout="centered"
)

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Initialize stemmer and stopwords ONCE
port_stem = PorterStemmer()
STOPWORDS = set(stopwords.words('english'))

# -------------------------------
# Load Trained Models
# -------------------------------
@st.cache_resource
def load_models():
    base_path = os.path.join("assests", "models")
    vectorizer_path = os.path.join(base_path, "tfidf_vectorizer.pkl")
    model_path = os.path.join(base_path, "logistic_model.pkl")

    if not os.path.exists(vectorizer_path) or not os.path.exists(model_path):
        st.error(f"🚨 Model files not found in: **{base_path}**")
        st.stop()

    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    return vectorizer, model


vectorizer, model = load_models()

# -------------------------------
# Text Preprocessing (MATCH TRAINING)
# -------------------------------
def preprocess_text(content):
    content = re.sub('[^a-zA-Z]', ' ', content)
    content = content.lower()
    content = content.split()
    content = [port_stem.stem(word) for word in content if word not in STOPWORDS]
    return ' '.join(content)

# -------------------------------
# Frontend UI
# -------------------------------
st.markdown(
    """
    <h1 style='text-align: center;'>📰 Fake News Detection System</h1>
    <p style='text-align: center; font-size:18px;'>
        Check whether a news article is <b>REAL</b> or <b>FAKE</b> using Machine Learning
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# 🔹 NEW: 3 INPUT FIELDS
title_input = st.text_input(
    "📰 News Title",
    placeholder="Enter the news headline"
)

author_input = st.text_input(
    "✍️ Author Name (optional)",
    placeholder="Enter author name"
)

text_input = st.text_area(
    "📝 News Content",
    height=220,
    placeholder="Paste the full news article text here..."
)

# -------------------------------
# Prediction Logic
# -------------------------------
if st.button("🔍 Check Authenticity", use_container_width=True):
    if not title_input.strip() and not text_input.strip():
        st.warning("⚠️ Please enter at least a title or news content.")
    else:
        with st.spinner('Analyzing the text...'):
            # 🔹 COMBINE INPUTS EXACTLY LIKE TRAINING
            combined_text = f"{title_input} {author_input} {text_input}"

            processed_text = preprocess_text(combined_text)
            vectorized_text = vectorizer.transform([processed_text])
            prediction = model.predict(vectorized_text)[0]

            st.markdown("---")

            if prediction == 1:
                st.error("### 🚨 Prediction: This News is likely FAKE")
            else:
                st.success("### ✅ Prediction: This News is likely REAL")

# -------------------------------
# Footer
# -------------------------------
st.markdown(
    """
    <br><hr>
    <p style='text-align:center; color: grey; font-size:14px;'>
        Built with Python, Scikit-Learn, and Streamlit
    </p>
    """,
    unsafe_allow_html=True
)
