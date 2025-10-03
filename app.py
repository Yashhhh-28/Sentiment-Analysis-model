from flask import Flask, request, jsonify, render_template
import joblib


model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    tweet = data["text"]
    transformed_input = vectorizer.transform([tweet])
    pred = model.predict(transformed_input)[0]
    return jsonify({"prediction": pred})

if __name__ == "__main__":
    app.run(debug=True)
