# train_model.py
import pandas as pd
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Sample Resume Dataset
# -------------------------------
data = [
    {"Resume": "Experienced in Python, pandas, scikit-learn, machine learning, data visualization.", "Category": "Data Scientist"},
    {"Resume": "Frontend developer skilled in HTML, CSS, JavaScript, React. Built responsive websites.", "Category": "Web Developer"},
    {"Resume": "Human resources specialist with experience in recruitment, employee relations, payroll.", "Category": "HR"},
    {"Resume": "Worked on deep learning models using TensorFlow and PyTorch. CNNs, deployment.", "Category": "ML Engineer"},
    {"Resume": "Software engineer experienced in Python, Java, REST APIs, unit testing.", "Category": "Software Engineer"},
    {"Resume": "Data analyst skilled in SQL, Excel, data cleaning, Tableau dashboards.", "Category": "Data Analyst"},
    {"Resume": "DevOps engineer with Docker, Kubernetes, CI/CD pipelines, AWS experience.", "Category": "DevOps Engineer"},
    {"Resume": "NLP engineer working with transformers, BERT, tokenization, text preprocessing.", "Category": "NLP Engineer"}
]
df = pd.DataFrame(data)

# -------------------------------
# Text Cleaning
# -------------------------------
STOPWORDS = {
    'and','in','with','for','the','a','an','of','to','is','was','were','on','at','by',
    'that','this','it','as','are','be','from','or','i','have','has','had','but','not',
    'been','their','they','them','these','those','we','our','you','your','he','she','his','her'
}

def simple_clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    cleaned_words = []
    for w in words:
        if len(w) > 5 and w.endswith('ing'):
            w = w[:-3]
        elif len(w) > 4 and w.endswith('ed'):
            w = w[:-2]
        elif len(w) > 3 and w.endswith('s'):
            w = w[:-1]
        cleaned_words.append(w)
    return " ".join(cleaned_words)

df['Cleaned'] = df['Resume'].apply(simple_clean_text)

# -------------------------------
# TF-IDF + Model Training
# -------------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Cleaned'])
y = df['Category']

clf = LogisticRegression(max_iter=1000)
clf.fit(X, y)

# -------------------------------
# Save model + vectorizer
# -------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model and Vectorizer saved successfully!")
