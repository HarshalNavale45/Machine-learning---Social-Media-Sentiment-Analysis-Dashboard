import pandas as pd
import re
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Ensure directories exist
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

def clean_text(text):
    """
    Basic NLP text cleaning:
    - Lowercase
    - Remove special characters and numbers
    """
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def train_sentiment_model():
    print("Loading dataset...")
    try:
        df = pd.read_csv('data/social_media_data.csv')
    except FileNotFoundError:
        print("Dataset not found. Please run src/data_generator.py first.")
        return

    print("Cleaning text data...")
    df['Clean_Text'] = df['Text'].apply(clean_text)

    # Features and Target
    X = df['Clean_Text']
    y = df['Sentiment']

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Extracting TF-IDF Features...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression Model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Evaluation
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=['Positive', 'Negative', 'Neutral'])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Positive', 'Negative', 'Neutral'], 
                yticklabels=['Positive', 'Negative', 'Neutral'])
    plt.title('Sentiment Model Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('outputs/confusion_matrix.png')
    plt.close()
    print("Saved confusion matrix plot to 'outputs/confusion_matrix.png'")

    # Save artifacts
    print("Saving model and vectorizer...")
    joblib.dump(model, 'models/sentiment_model.pkl')
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("Model training complete. Artifacts saved in 'models/' directory.")

if __name__ == "__main__":
    train_sentiment_model()
