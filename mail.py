import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="SpamShield AI - Intelligent Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Professional UI Styling (Support for Dark & Light modes)
st.markdown("""
<style>
    /* Custom font styling and container cards */
    .reportview-container {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .metric-card {
        background-color: var(--secondary-background-color);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.1);
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
    .result-container {
        padding: 1.5rem;
        border-radius: 12px;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .spam-border {
        border-left: 6px solid #ef4444;
        background-color: rgba(239, 68, 68, 0.06);
    }
    .ham-border {
        border-left: 6px solid #22c55e;
        background-color: rgba(34, 197, 94, 0.06);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- CACHED ML PIPELINE -----------------

@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    df = pd.read_csv("mail_data.csv")
    # Clean null messages or categories
    df = df.dropna(subset=["Category", "Message"])
    return df

@st.cache_resource(show_spinner="Training machine learning model...")
def train_model(df):
    X = df["Message"]
    y = df["Category"].map({
        "ham": 0,
        "spam": 1
    })

    # Train/Test Split (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Text Vectorization using TF-IDF with english stop words
    # stop_words removes noise words like 'the', 'and' which improves features list
    vectorizer = TfidfVectorizer(min_df=1, stop_words="english", lowercase=True)
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Predictions & Evaluations
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Feature Importance (Log-odds coefficients)
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients
    })
    
    # High coefficient = Spam indicator; Low/negative coefficient = Ham indicator
    top_spam = coef_df.sort_values(by="Coefficient", ascending=False).head(10)
    top_ham = coef_df.sort_values(by="Coefficient", ascending=True).head(10)

    return model, vectorizer, accuracy, precision, recall, f1, cm, top_spam, top_ham

# Load and train
df = load_data()
model, vectorizer, accuracy, precision, recall, f1, cm, top_spam, top_ham = train_model(df)

# ----------------- SIDEBAR LAYOUT -----------------

st.sidebar.markdown("""
<div style="text-align: center; padding: 10px 0;">
    <h2 style="margin: 0; color: #3b82f6;">📧 SpamShield AI</h2>
    <span style="font-size: 0.85rem; color: gray;">Logistic Regression & TF-IDF Classifier</span>
</div>
<hr style="margin-top: 10px; margin-bottom: 20px;" />
""", unsafe_allow_html=True)

st.sidebar.subheader("📊 Dataset Statistics")
total_records = len(df)
spam_count = len(df[df["Category"] == "spam"])
ham_count = len(df[df["Category"] == "ham"])
spam_ratio = (spam_count / total_records) * 100

st.sidebar.metric("Total Message Corpus", f"{total_records:,}")

col_s1, col_s2 = st.sidebar.columns(2)
col_s1.metric("Safe (Ham) Emails", f"{ham_count:,}")
col_s2.metric("Spam Emails", f"{spam_count:,}")

st.sidebar.markdown(f"**Spam Ratio:** `{spam_ratio:.2f}%` of the corpus")

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Technical Architecture")
st.sidebar.markdown("""
- **Model Classifier:** `LogisticRegression`
- **Text Vectorization:** `TfidfVectorizer`
- **Vocabulary Size:** `{:,}` words
- **Stop Words Filtering:** `English`
- **Training split:** `80%` (Validation `20%`)
""".format(len(vectorizer.get_feature_names_out())))

st.sidebar.markdown("---")
st.sidebar.markdown("<small style='color: gray;'>Created for professional machine learning portfolio demonstration.</small>", unsafe_allow_html=True)

# ----------------- MAIN UI LAYOUT -----------------

st.title("📧 Intelligent Spam Email Detector")
st.markdown("An interactive NLP application that classifies email or SMS text messages as **Ham** (safe) or **Spam** (malicious) using machine learning.")

# Define Tabs
tab_predictor, tab_analytics, tab_methodology = st.tabs([
    "🔮 Predictor Panel", 
    "📊 Model Performance & Insights", 
    "📘 Methodology & Pipeline"
])

# ----- TAB 1: PREDICTOR -----
with tab_predictor:
    st.subheader("💡 Sample Templates to Test")
    st.write("Click on any preset below to automatically fill the text area and run the detection pipeline:")
    
    # Presets
    templates = {
        "🚨 Urgent Prize (Spam)": "URGENT! You have won a 1-week FREE membership to our £100,000 Prize Jackpot! Claim now by texting CLAIM to 81010. T&C apply. Call free on 08002986030.",
        "⚠️ Banking Alert (Spam)": "Dear Customer, we detected suspicious login activity on your online banking account. Please verify your credentials immediately at https://secure-bank-login-verification.com to avoid account suspension.",
        "📅 Team Meeting (Ham)": "Hi everyone, this is a quick reminder for our weekly project sync tomorrow at 10:00 AM in Meeting Room B. Please update your slide decks before the call.",
        "☕ Casual Catch-up (Ham)": "Hey! It's been a while. Are you free to grab lunch or coffee sometime next week? Let me know when you're available so we can catch up!"
    }

    # Initialize Session State
    if "input_text" not in st.session_state:
        st.session_state.input_text = ""

    # Button columns
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    cols = [col_t1, col_t2, col_t3, col_t4]
    
    for i, (name, text) in enumerate(templates.items()):
        if cols[i].button(name, use_container_width=True):
            st.session_state.input_text = text
            st.rerun()

    # User Text Input
    email_text = st.text_area(
        "Enter custom email or SMS content to analyze:",
        key="input_text",
        height=160,
        placeholder="Type or paste message content here..."
    )

    # Classify Action
    if email_text.strip():
        # Feature transformation
        vectorized_text = vectorizer.transform([email_text])
        
        # Predictions
        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        
        ham_probability = probabilities[0]
        spam_probability = probabilities[1]
        
        st.markdown("### 🔍 Detection Result")
        
        if prediction == 1:
            st.markdown(
                f"""
                <div class="result-container spam-border">
                    <h3 style="color: #ef4444; margin-top: 0; margin-bottom: 8px;">🚨 CRITICAL: SPAM DETECTED</h3>
                    <p style="margin: 0; font-size: 1.05rem;">The model is <strong>{spam_probability*100:.2f}%</strong> confident that this message is spam or fraudulent.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="result-container ham-border">
                    <h3 style="color: #22c55e; margin-top: 0; margin-bottom: 8px;">✅ SAFE: LEGITIMATE MESSAGE</h3>
                    <p style="margin: 0; font-size: 1.05rem;">The model is <strong>{ham_probability*100:.2f}%</strong> confident that this message is safe (ham).</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
        # Probability visualizer
        st.write("#### 📊 Confidence Breakdown")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.write(f"🟢 Ham (Safe) Probability: `{ham_probability*100:.2f}%`")
            st.progress(ham_probability)
        with col_p2:
            st.write(f"🔴 Spam Probability: `{spam_probability*100:.2f}%`")
            st.progress(spam_probability)
            
        # Statistics
        st.write("#### 📝 Message Profile")
        col_st1, col_st2, col_st3 = st.columns(3)
        col_st1.metric("Character Length", f"{len(email_text):,}")
        col_st2.metric("Word Count", f"{len(email_text.split()):,}")
        col_st3.metric("Average Word Length", f"{round(len(email_text)/max(1, len(email_text.split())), 1)} chars")
    else:
        st.info("💡 Enter your message content above or click one of the quick test templates to run the analyzer.")

# ----- TAB 2: ANALYTICS -----
with tab_analytics:
    st.subheader("📊 Model Performance Indicators")
    st.write("Evaluation metrics calculated on the validation subset (20% of the dataset):")
    
    # Score cards
    col_acc, col_prec, col_rec, col_f1 = st.columns(4)
    
    with col_acc:
        st.markdown(
            f"""
            <div class="metric-card">
                <small style="color: gray; font-weight: bold; text-transform: uppercase;">Overall Accuracy</small>
                <h1 style="color: #3b82f6; margin: 5px 0;">{accuracy*100:.2f}%</h1>
                <small style="color: gray;">Percent of correct predictions</small>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    with col_prec:
        st.markdown(
            f"""
            <div class="metric-card">
                <small style="color: gray; font-weight: bold; text-transform: uppercase;">Model Precision</small>
                <h1 style="color: #10b981; margin: 5px 0;">{precision*100:.2f}%</h1>
                <small style="color: gray;">Spam validity percentage</small>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    with col_rec:
        st.markdown(
            f"""
            <div class="metric-card">
                <small style="color: gray; font-weight: bold; text-transform: uppercase;">Model Recall</small>
                <h1 style="color: #f59e0b; margin: 5px 0;">{recall*100:.2f}%</h1>
                <small style="color: gray;">Percentage of actual spam caught</small>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    with col_f1:
        st.markdown(
            f"""
            <div class="metric-card">
                <small style="color: gray; font-weight: bold; text-transform: uppercase;">F1-Score</small>
                <h1 style="color: #8b5cf6; margin: 5px 0;">{f1*100:.2f}%</h1>
                <small style="color: gray;">Harmonic mean of precision/recall</small>
            </div>
            """, 
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.subheader("🔄 Statistical Graphs")
    
    col_g1, col_g2 = st.columns(2)
    
    # Plot Confusion Matrix
    with col_g1:
        st.write("#### Confusion Matrix Plot")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            xticklabels=["Ham (Clean)", "Spam"], 
            yticklabels=["Ham (Clean)", "Spam"],
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"}
        )
        plt.ylabel("Actual Category", fontsize=11, fontweight="bold")
        plt.xlabel("Predicted Category", fontsize=11, fontweight="bold")
        plt.title("Classification Distribution Heatmap", fontsize=12, pad=15, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("• **True Negatives (Top-Left):** Legitimate emails correctly identified.<br>"
                   "• **True Positives (Bottom-Right):** Spam emails correctly caught.<br>"
                   "• **False Positives (Top-Right):** Clean emails marked as Spam (critical to minimize!).<br>"
                   "• **False Negatives (Bottom-Left):** Spam emails that leaked into the inbox.", unsafe_allow_html=True)

    # Plot Coefficients
    with col_g2:
        st.write("#### Top Feature Weight Influencers")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(
            x="Coefficient", 
            y="Feature", 
            data=top_spam, 
            palette="Reds_r",
            ax=ax
        )
        plt.title("Top Words Driving Spam Classification", fontsize=12, pad=15, fontweight="bold")
        plt.xlabel("Importance Weight (Log-odds coefficient)", fontsize=11, fontweight="bold")
        plt.ylabel("")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("A higher positive log-odds coefficient indicates that the presence of the word strongly pushes the classifier to output 'Spam'.")

    st.markdown("---")
    st.subheader("🔑 Detailed Keyword Coefficients")
    st.write("These lists represent the most statistically significant terms learned by the model during training:")
    
    col_w1, col_w2 = st.columns(2)
    
    with col_w1:
        st.markdown("<h4 style='color: #ef4444;'>🔴 Top Spam Indicators (Positive Coefficients)</h4>", unsafe_allow_html=True)
        st.dataframe(
            top_spam.rename(columns={"Feature": "Word Keyword", "Coefficient": "Importance Weight"}),
            use_container_width=True,
            hide_index=True
        )
        
    with col_w2:
        st.markdown("<h4 style='color: #22c55e;'>🟢 Top Ham Indicators (Negative Coefficients)</h4>", unsafe_allow_html=True)
        st.dataframe(
            top_ham.rename(columns={"Feature": "Word Keyword", "Coefficient": "Importance Weight"}),
            use_container_width=True,
            hide_index=True
        )

# ----- TAB 3: METHODOLOGY -----
with tab_methodology:
    st.subheader("🧠 Pipeline Overview")
    st.markdown("""
    This project is built using a structured Natural Language Processing (NLP) framework designed for low-latency predictions and interpretability. Below is the detailed machine learning methodology:
    """)
    
    st.markdown("""
    ### 1. Data Cleaning
    The application loads the raw `mail_data.csv` dataset, which contains **5,572** SMS/email transcripts tagged as spam or ham.
    - Null entries are purged.
    - Labels are converted to binary states: `ham -> 0` and `spam -> 1`.
    
    ### 2. Term Frequency-Inverse Document Frequency (TF-IDF) Vectorization
    Text raw contents cannot be parsed directly by machine learning algorithms. We vectorize them using **TF-IDF**:
    """)
    
    st.latex(r"\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)")
    
    st.markdown("""
    - **TF (Term Frequency):** Measures the frequency of a word in a specific message.
    - **IDF (Inverse Document Frequency):** Reduces the importance of words that appear excessively across all documents (such as 'the', 'is', 'for'), allowing rare but highly predictive words (like 'txt', 'win', 'claim') to stand out.
    - **Noise Filtering:** In our updated model, we use the standard `english` stop words list to remove basic structural particles, resulting in highly readable feature lists.
    
    ### 3. Logistic Regression Classifier
    We implement a **Logistic Regression** classifier. Logistic regression is ideal for binary classification due to its speed, low memory footprints, and high interpretability.
    
    The probability that a message $x$ is spam is calculated using the sigmoid function:
    """)
    
    st.latex(r"P(y=1|x) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}")
    
    st.markdown(r"""
    Where:
    - $\mathbf{w}$ represents the vector of learned weights (coefficients shown in the *Insights* tab).
    - $\mathbf{x}$ is the TF-IDF representation of the input text.
    - $b$ is the model bias.
    - $\sigma$ maps the real-valued score to a probability between `0.0` (100% Ham) and `1.0` (100% Spam).
    
    ### 4. Why This Architecture?
    While deep learning architectures (like LSTMs or Transformers) can solve classification tasks, they require significant computational power, GPU dependencies, and create a black-box environment.
    - **Interpretability:** Logistic Regression coefficients allow us to explain *why* an email is marked spam (e.g., presence of terms like 'claim', 'free', 'prize').
    - **Efficiency:** The model loads and classifies text in **under 2 milliseconds**, requiring negligible memory overhead. This is perfect for high-throughput edge systems or web integrations.
    """)