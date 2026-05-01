<div align="center">
  <h1>🌟 Social Media Sentiment AI & Analytics Dashboard</h1>
  <p>An enterprise-grade NLP pipeline that tracks brand health, visualizes public perception, and flags PR crises in real-time.</p>

  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-239120?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
</div>

<br>

> **Note to viewers:** This project demonstrates an end-to-end Machine Learning workflow—from synthetic data generation and NLP text preprocessing to model training and interactive front-end deployment.

---

## 🚀 Business Value & Problem Statement
**The Problem:** Global brands receive thousands of comments, tweets, and reviews daily. Manually reading them to gauge public perception is impossible, meaning PR crises often go unnoticed until it is too late.

**The AI Solution:** This system utilizes Natural Language Processing (NLP) to instantly categorize massive volumes of unstructured text into actionable business intelligence. 

### ✨ Key Dashboard Features
- **🚨 PR Crisis Alerts:** Automatically isolates highly-shared negative posts requiring immediate PR action.
- **🎯 Radar Sentiment Profiles:** Multi-dimensional tracking of brand health across different social platforms.
- **🔑 Key Driver Analysis:** Extracts the top keywords driving positive and negative sentiment using advanced NLP logic.
- **🤖 Live AI Inference Module:** Type any sentence into the app and watch the model instantly predict sentiment with an interactive confidence gauge.

---

## 🏗️ Technical Architecture

This project is built as a complete, modular pipeline:

1. **Synthetic Data Engine (`src/data_generator.py`):** Generates thousands of highly realistic, platform-specific social media posts with varied engagement metrics.
2. **NLP Preprocessing:** Strips noise, URLs, and punctuation. Removes stopwords and converts unstructured text into numerical matrices using `TfidfVectorizer`.
3. **Machine Learning (`src/train_model.py`):** Trains a robust `LogisticRegression` classifier on the vectorized text to learn semantic patterns.
4. **Front-End Deployment (`app/app.py`):** A custom-styled, Cyberpunk/Neon-themed Streamlit application featuring advanced Plotly animations and glassmorphism UI.

---

## 📂 Project Structure
```text
Social-Media-Sentiment-Analysis/
│
├── data/               # Generated CSV datasets
├── src/
│   ├── data_generator.py # Data simulation engine
│   └── train_model.py    # NLP pipeline and ML training
├── models/             # Saved .pkl artifacts (Model & Vectorizer)
├── app/
│   └── app.py          # Interactive Streamlit Dashboard
├── outputs/            # Evaluation metrics (e.g., Confusion Matrix)
├── images/             # UI Screenshots for documentation
├── requirements.txt    # Python dependencies
└── main.py             # Global execution runner
```

---

## ⚙️ Installation & Execution

**1. Clone the Repository:**
```bash
git clone https://github.com/HarshalNavale45/Social-Media-Sentiment-Analyzer.git
cd Social-Media-Sentiment-Analyzer
```

**2. Create a Virtual Environment & Install Dependencies:**
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

pip install -r requirements.txt
```

**3. Run the Complete Pipeline:**
Simply run the interactive CLI tool and select **Option 4** to automatically generate data, train the NLP model, and launch the dashboard:
```bash
python main.py
```

---

## 📊 Results & Visualizations
- **Model Accuracy:** The baseline Logistic Regression model achieves **~90%+ accuracy** on synthetic text data.
- **Data Export:** Built-in capabilities for business analysts to filter data by date, platform, and engagement, and export directly to CSV.

---

## 🎓 Learning Outcomes & Skills Showcased
- **Machine Learning Lifecycle:** Scoping, data generation, training, evaluation, and deployment.
- **Natural Language Processing (NLP):** TF-IDF, Tokenization, and Stopword removal.
- **Data Visualization:** Translating complex data into intuitive, actionable UI/UX using Plotly and Streamlit.
- **Software Engineering:** Modular programming, environment management, and professional documentation.

---

### 👨‍💻 Let's Connect!
Created by **Navale Harshal**  
*Data Science & Machine Learning Enthusiast*

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/harshal-navale-a3882a383)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/HarshalNavale45)
