📰 FACT_CHECK – Fake News Detection System

FACT_CHECK is an end-to-end Fake News Detection project that applies Natural Language Processing (NLP) and Machine Learning to classify news articles as Real or Fake.
The system focuses on transforming raw, unstructured textual data into meaningful numerical features and generating reliable predictions using a trained classification model.

This repository follows industry-standard project structure and is deployment-ready.

📌 Table of Contents

Project Overview

Problem Statement

Tech Stack

Project Workflow

Dataset Description

Data Preprocessing

Feature Engineering

Model Development

Model Evaluation

Project File Structure

Installation & Setup

How to Run the Project

Results

Future Enhancements

Author & Contact

📖 Project Overview

The rapid spread of misinformation across digital platforms has made fake news detection a critical challenge.
FACT_CHECK addresses this problem by using classical NLP techniques and supervised machine learning to identify patterns commonly found in misleading or false news content.

The project demonstrates:

Strong fundamentals in text preprocessing

Effective feature extraction using TF-IDF

Practical machine learning model building

Clean separation between training, modeling, and deployment artifacts

❓ Problem Statement

To design and implement a machine learning system capable of:

Analyzing textual news content

Identifying linguistic patterns associated with fake news

Classifying news articles as:

1 → Fake News

0 → Real News

🛠 Tech Stack

Programming Language

Python

Libraries & Tools

NumPy

Pandas

NLTK

Scikit-learn

NLP Techniques

Stopword Removal

Text Normalization

Stemming (Porter Stemmer)

TF-IDF Vectorization

Machine Learning Algorithm

Logistic Regression

🔄 Project Workflow

Load and inspect the dataset

Handle missing values and clean data

Perform text preprocessing and normalization

Convert text into numerical vectors using TF-IDF

Split data into training and testing sets

Train a Logistic Regression model

Evaluate model performance

Save trained model and vectorizer for deployment

📊 Dataset Description

The dataset consists of news articles with attributes such as:

title

author

text

label

Labels are binary:

1 → Fake News

0 → Real News

Missing values are handled to ensure data consistency before model training.

🧹 Data Preprocessing

The following preprocessing steps are applied to the textual data:

Replacement of null values with empty strings

Removal of irrelevant columns

Combining relevant text fields for better context

Cleaning text by:

Removing numbers and special characters

Converting text to lowercase

Removing stopwords

Applying stemming using Porter Stemmer

These steps help reduce noise and improve model performance.

🧠 Feature Engineering

Textual data is converted into numerical form using TF-IDF Vectorization

TF-IDF captures the importance of words while reducing the impact of commonly occurring terms

The trained vectorizer is saved for consistent inference during deployment

🤖 Model Development

The dataset is split into training and testing sets using stratified sampling

A Logistic Regression model is trained on TF-IDF features

The trained model is serialized and stored for reuse without retraining

📈 Model Evaluation

Model performance is evaluated using Accuracy Score

Accuracy is measured on:

Training Data

Test Data

This ensures the model generalizes well and avoids overfitting.

📂 Project File Structure
FACT_CHECK/
│
├── assets/
│   └── data/
│       └── train (1).csv          # Training dataset
│
├── models/
│   ├── logistic_model.pkl         # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl       # Saved TF-IDF vectorizer
│
├── notebooks/
│   └── FACT_CHECK.ipynb           # Complete NLP & ML workflow
│── images/
│   └── Factnew_check.png
├── venv/                          # Virtual environment (ignored in Git)
│
├── app.py                         # Application entry point (deployment-ready)
├── requirements.txt               # Project dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # Project documentation

⚙ Installation & Setup

Clone the git repository:

Create and activate a virtual environment:

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate


Install required dependencies:

pip install -r requirements.txt


Download NLTK stopwords:

import nltk
nltk.download('stopwords')

▶ How to Run the Project
Option 1: Run the Notebook

Open notebooks/FACT_CHECK.ipynb and execute the cells sequentially to train and evaluate the model.

Option 2: Run the Application
streamlit run app.py


(Ensure the trained model and vectorizer are present in the models/ directory.)

✅ Results

The model achieves strong accuracy on both training and test datasets

Demonstrates effective separation between real and fake news articles

Confirms the effectiveness of TF-IDF–based text representation with Logistic Regression

🚀 Future Enhancements

Deploy the model using Streamlit or Flask

Integrate advanced NLP models (LSTM, BERT)

Expand dataset for better generalization

Add explainability using LIME / SHAP

Build REST APIs for production usage

👨‍💻 Author & Contact

Kaustubh Gund
Machine Learning & Data Analytics Enthusiast
Cybersecurity | NLP | Applied Machine Learning

📧 Email: kaustubhpgund033@gmail.com

💼 LinkedIn: https://www.linkedin.com/in/kaustubh-gund-795668322

🧑‍💻 GitHub: https://github.com/Another-enthuthiast33
