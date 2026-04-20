from flask import Flask, render_template, request, jsonify
import pickle
import os
import re

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load Model & Vectorizer
# ─────────────────────────────────────────────
def load_model():
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    accuracy = "N/A"
    if os.path.exists("model/accuracy.txt"):
        with open("model/accuracy.txt", "r") as f:
            accuracy = f.read().strip()
    return model, vectorizer, accuracy

model, vectorizer, model_accuracy = load_model()

# ─────────────────────────────────────────────
# Helper: Clean Text
# ─────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─────────────────────────────────────────────
# Helper: Predict
# ─────────────────────────────────────────────
def predict_news(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    
    # Get confidence score using decision function
    decision = model.decision_function(vectorized)[0]
    confidence = min(abs(decision) * 20, 99)  # scale to percentage
    confidence = max(confidence, 55)           # minimum display confidence

    label = "REAL" if prediction == 1 else "FAKE"
    return label, round(confidence, 1)

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", accuracy=model_accuracy)

@app.route("/predict", methods=["POST"])
def predict():
    news_text = request.form.get("news_text", "").strip()
    
    if not news_text or len(news_text) < 20:
        return render_template("index.html",
                               accuracy=model_accuracy,
                               error="Please enter at least 20 characters of news text.")
    
    label, confidence = predict_news(news_text)
    
    return render_template("result.html",
                           label=label,
                           confidence=confidence,
                           news_text=news_text[:300] + ("..." if len(news_text) > 300 else ""),
                           accuracy=model_accuracy)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint"""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    label, confidence = predict_news(data["text"])
    return jsonify({
        "prediction": label,
        "confidence": confidence,
        "is_fake": label == "FAKE"
    })

if __name__ == "__main__":
    print("🚀 Starting Fake News Detector...")
    print(f"📊 Model Accuracy: {model_accuracy}%")
    print("🌐 Open: http://127.0.0.1:5000")
    app.run(debug=True)
