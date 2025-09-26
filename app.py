# app.py
from flask import Flask, request, jsonify, render_template
import pickle
import re

app = Flask(__name__)

# -------------------------------
# Load model + vectorizer
# -------------------------------
with open("model.pkl", "rb") as f:
    clf = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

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

# -------------------------------
# Home Page
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -------------------------------
# API Prediction
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    resume_text = data.get("resume", "")
    cleaned = simple_clean_text(resume_text)
    vector = vectorizer.transform([cleaned])
    prediction = clf.predict(vector)[0]
    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True)
