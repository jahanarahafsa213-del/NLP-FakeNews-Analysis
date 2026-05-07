# NLP-FakeNews-Analysis
Implementation of a high-accuracy fake news detection model using Scikit-Learn and NLP, featuring detailed performance analysis and data visualization.
# Fake News Detection using NLP

This project is a **Fake News Classifier** that identifies whether a news article is **REAL** or **FAKE** based on its content and title. It uses Natural Language Processing (NLP) techniques and Machine Learning algorithms to achieve high accuracy.

## 📌 Project Overview
In the era of social media, the spread of misinformation is a major concern. This project aims to build a robust model to automate the process of detecting unreliable news sources. We use **TfidfVectorizer** for text representation and the **Multinomial Naive Bayes** algorithm for classification.

## 🛠️ Tech Stack & Libraries
- **Language:** Python
- **Libraries used:**
  - `Pandas`: For data manipulation and analysis.
  - `Scikit-learn`: For machine learning modeling and evaluation.
  - `TfidfVectorizer`: To convert text data into numerical features.
  - `Matplotlib/Seaborn`: For data visualization and confusion matrix.
  - `TensorFlow/Keras`: (Optional) Included for potential Neural Network implementation.

## 📊 Dataset Features
The dataset contains thousands of news articles, specifically focusing on:
- **Title:** The headline of the news article.
- **Text:** The full body content.
- **Label:** The target class (REAL or FAKE).

## 🚀 Key Steps in the Project
1. **Data Preprocessing:** Handling missing values and merging 'title' with 'text' for better context.
2. **Feature Extraction:** Using TF-IDF (Term Frequency-Inverse Document Frequency) to extract important words.
3. **Model Training:** Splitting data into training and testing sets (e.g., 80/20 split) and training the Multinomial NB model.
4. **Evaluation:** Analyzing performance using Accuracy Score, Confusion Matrix, and Classification Report.

## 📈 Performance & Results
- **Accuracy:** The model achieves a high accuracy of over **90%** (as per the specific testing).
- **Confusion Matrix:** Correctly identifies a significant portion of both classes with minimal false positives.

## ⚙️ Installation & Usage
To run this project locally, follow these steps:
