from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("logreg_best_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Sentiment counter
sentiment_counts = {"POSITIVE": 0, "NEUTRAL": 0, "NEGATIVE": 0}

# Clean review text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.route("/", methods=["GET"])
def index():
    chart_data = {
        "positive": sentiment_counts["POSITIVE"],
        "neutral": sentiment_counts["NEUTRAL"],
        "negative": sentiment_counts["NEGATIVE"]
    }
    return render_template("index.html", sentiment=None, chart_data=chart_data)

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]
    cleaned = clean_text(review)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    # Update sentiment count
    sentiment_counts[prediction] += 1

    chart_data = {
        "positive": sentiment_counts["POSITIVE"],
        "neutral": sentiment_counts["NEUTRAL"],
        "negative": sentiment_counts["NEGATIVE"]
    }

    return render_template("index.html", sentiment=prediction, chart_data=chart_data)

if __name__ == "__main__":
    app.run(debug=True)
