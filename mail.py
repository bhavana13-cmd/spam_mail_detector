import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load CSV
data = pd.read_csv("mail_data.csv")

# Features and Labels
X = data["Message"]
y = data["Category"]

# Convert labels
y = y.map({
    "ham": 0,
    "spam": 1
})

# 80% Training, 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Convert text to numbers
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Logistic Regression Model
model = LogisticRegression()

# Training
model.fit(X_train, y_train)

# Testing
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# ---------------- STREAMLIT UI ----------------

st.title("📧 Spam Email Detector")

st.metric(
    "Model Accuracy",
    f"{round(accuracy * 100, 2)}%"
)

mail = st.text_area("Enter Email Text")

if st.button("Check Spam"):

    mail_vector = vectorizer.transform([mail])

    prediction = model.predict(mail_vector)

    if prediction[0] == 1:
        st.error("🚨 SPAM EMAIL")
    else:
        st.success("✅ NOT SPAM EMAIL")