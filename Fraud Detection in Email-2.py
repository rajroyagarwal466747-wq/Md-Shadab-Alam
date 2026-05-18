"""
Author: Md Shadab Alam
Project: Email Fraud & Phishing Detection Engine
Description: A production-ready ML pipeline to detect fraudulent and phishing emails 
             using TF-IDF feature extraction and Random Forest Classification.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Setup logging configuration to look professional and track pipeline execution
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app_execution.log', mode='a')
    ]
)

class EmailFraudDetector:
    def __init__(self):
        """Initializes the vectorizer and the classifier."""
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
        self.model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
        self.is_trained = False
        logging.info("Email Fraud Detector Pipeline initialized successfully.")

    def preprocess_and_split(self, df, text_col, label_col, test_size=0.2):
        """
        Prepares the data by cleaning null values and splitting into Train/Test sets.
        """
        logging.info("Starting data preprocessing...")
        
        # Drop rows where crucial data is missing
        df = df.dropna(subset=[text_col, label_col])
        
        X = df[text_col].astype(str)
        y = df[label_col].astype(int)  # Assuming 1 for Fraud/Phishing, 0 for Safe

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        logging.info(f"Data split completed. Train size: {len(X_train)}, Test size: {len(X_test)}")
        return X_train, X_test, y_train, y_test

    def train(self, X_train, y_train):
        """
        Fits the TF-IDF Vectorizer and trains the Random Forest Model.
        """
        try:
            logging.info("Vectorizing text data using TF-IDF...")
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            
            logging.info("Training Random Forest Classifier (this might take a moment)...")
            self.model.fit(X_train_tfidf, y_train)
            
            self.is_trained = True
            logging.info("Model training completed successfully.")
        except Exception as e:
            logging.error(f"Error occurred during model training: {str(e)}")
            raise e

    def evaluate(self, X_test, y_test):
        """
        Evaluates the model on test data and prints professional metrics.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation.")
        
        logging.info("Evaluating model performance on test metrics...")
        X_test_tfidf = self.vectorizer.transform(X_test)
        predictions = self.model.predict(X_test_tfidf)
        
        # Metric Calculations
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions)
        matrix = confusion_matrix(y_test, predictions)
        
        print("\n" + "="*50)
        print(f" MODEL PERFORMANCE METRICS (Accuracy: {accuracy:.2%})")
        print("="*50)
        print("\nClassification Report:\n", report)
        print("\nConfusion Matrix:\n", matrix)
        print("="*50 + "\n")

    def predict_email(self, email_text):
        """
        Predicts whether a single live email string is Fraudulent or Legitimate.
        """
        if not self.is_trained:
            logging.error("Prediction attempted on untrained model pipeline.")
            return "Model not trained."
            
        features = self.vectorizer.transform([email_text])
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        result = "FRAUD/PHISHING DETECTED" if prediction == 1 else "LEGITIMATE / SAFE"
        confidence = probability[prediction]
        
        logging.info(f"Prediction made: {result} (Confidence: {confidence:.2%})")
        return {"status": result, "confidence": f"{confidence:.2%}"}


# --- Simulation Block to mimic real-world usage ---
if __name__ == "__main__":
    logging.info("Starting local simulation check...")
    
    # Mocking human-generated data to test the pipeline directly
    mock_data = {
        'email_body': [
            "Hey Team, let's schedule the project sync tomorrow at 10 AM. Let me know your availability.",
            "URGENT: Your bank account access has been restricted. Click here www.fake-verify-login.com to restore access now!!",
            "Please find attached the updated invoice for the Q3 marketing deliverables. Regards, Accounts team.",
            "CONGRATULATIONS! You have won a free lottery of $1,000,000. Send your security PIN and SSN immediately to claim.",
            "Can we review the data analytics codebase tonight? I noticed some performance lags in the database wrapper."
        ],
        'is_fraud': [0, 1, 0, 1, 0]  # 0 = Safe, 1 = Fraud
    }
    
    df_emails = pd.DataFrame(mock_data)
    
    # Initialize and execute the engine
    detector = EmailFraudDetector()
    X_train, X_test, y_train, y_test = detector.preprocess_and_split(df_emails, 'email_body', 'is_fraud', test_size=0.4)
    
    detector.train(X_train, y_train)
    detector.evaluate(X_test, y_test)
    
    # Real-time Testing case
    sample_incoming_mail = "Dear customer, your account security password expires in 2 hours. Update it immediately at verify-link."
    print(f"Testing Incoming Live Mail: '{sample_incoming_mail}'")
    prediction_output = detector.predict_email(sample_incoming_mail)
    print(f"Output: {prediction_output}")