# 📧 SpamShield AI: Intelligent Spam Email Detector

A high-performance, interactive Natural Language Processing (NLP) web application that identifies spam, phishing, and fraudulent email/SMS messages. 

Built using **Python**, **Scikit-Learn**, and **Streamlit**, this application integrates a cached machine learning pipeline with a polished, modern dashboard layout suitable for production demonstrations and portfolio displays.

---

## 🚀 Key Features

* **Real-time Prediction**: Classifies arbitrary message text in under 2ms.
* **Probabilistic Confidence Meter**: Instead of basic binary classifications, the model displays visual probabilities (percentage bars) for both Spam and Ham classes.
* **Cached ML Pipeline**: Employs Streamlit `@st.cache_data` and `@st.cache_resource` states to load dataset, vectorize features, and train the classifier *exactly once*, eliminating latency on user interactions.
* **Interactive Evaluation Dashboard**: Shows accuracy, precision, recall, and F1-score with explanation cards, coupled with an interactive Confusion Matrix and dynamic Keyword Coefficients chart.
* **Quick Test Templates**: Allows users to click pre-loaded templates (Spam Phishing, Urgent Gift, Legitimate Business Sync, Casual Coffee Chat) to run evaluations instantly.
* **Mathematical Walkthrough**: Includes a visual methodology page showing TF-IDF formulas and Sigmoid logistic equations.

---

## 🛠️ Technology Stack

* **Language:** Python 3.10+
* **Frontend/Dashboard:** Streamlit (Custom styled layout with Glassmorphism container aesthetics)
* **Machine Learning Library:** Scikit-Learn
* **Feature Extraction:** TF-IDF (Term Frequency-Inverse Document Frequency)
* **Model Classifier:** Logistic Regression (L-BFGS solver, regularized C=1.0)
* **Data Processing:** Pandas & Numpy
* **Visualizations:** Seaborn & Matplotlib

---

## 📊 Model Performance Metrics

The classifier was evaluated on an unseen **20% test partition** (1,115 messages) of the cleaned spam dataset, yielding the following results:

| Metric | Score | Practical Explanation |
| :--- | :---: | :--- |
| **Accuracy** | **96.77%** | Percentage of overall correct classification decisions. |
| **Precision** | **100.00%** | Measures how many predicted spam messages were actually spam. (100% means **zero false positives**, preventing critical clean emails from getting mistakenly flagged as spam). |
| **Recall** | **75.84%** | Measures what percentage of actual spam was successfully intercepted by the filter. |
| **F1-Score** | **86.26%** | The harmonic balance between Precision and Recall. |

---

## 📂 Project Structure

```
├── mail.py             # Main Streamlit application and ML training pipeline
├── mail_data.csv       # Dataset containing 5,572 labeled messages (Ham/Spam)
├── requirements.txt    # Python dependencies list
└── README.md           # Project documentation (this file)
```

---

## 💻 Installation & Setup

1. **Clone or Download the Repository:**
   ```bash
   git clone <your-repository-url>
   cd "spam-email-detector"
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Dashboard:**
   ```bash
   streamlit run mail.py
   ```

4. Open the local address provided in the terminal (usually `http://localhost:8501`) in your web browser.

---

## 🧠 Core Methodology

### 1. Feature Representation (TF-IDF)
Raw text cannot be processed directly by the logistic model. We convert emails into sparse numerical matrices using TF-IDF weighting:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
This vectorizer discounts grammar particles like 'the', 'is', 'for' (by applying English stop words cleaning) and promotes rare, highly descriptive spam cues like 'free', 'claim', 'urgent'.

### 2. Logistic Regression Math
We train a standard classification layer representing the probability of a message being spam:
$$P(y=1|x) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$
The trained coefficients ($\mathbf{w}$) give us complete transparency over the decision bounds, mapping exactly which keywords hold the most positive (spam) or negative (safe) log-odds.
