# Sentiment140 — Sentiment Analysis Web App

Hi — I’m Yash. This repository contains a small but practical project I built to experiment with NLP and web deployment: a sentiment analysis model trained on the Sentiment140 Twitter dataset, wrapped inside a minimal Flask UI so anyone can paste a tweet and see the predicted sentiment (Positive / Neutral / Negative).

This was my personal project to learn end-to-end ML development: from data cleaning and model selection, to saving artifacts and building a simple frontend for non-technical users.

---

## What this project does

- Trains a classifier (TF-IDF + Logistic Regression by default) on the Sentiment140 dataset.
- Exposes a Flask web app where users can type or paste text and get a sentiment prediction instantly (AJAX-based, no page reload).
- Saves model and vectorizer artifacts with `joblib` for quick loading.
- Includes basic preprocessing (URL/mention removal, lowercasing, punctuation cleanup) and a small client-side UI for a friendly demo.

---

## Why I built this

I wanted a compact project that demonstrates:
- Practical NLP preprocessing and model training.
- How to serialize ML artifacts and serve them via a lightweight REST-style endpoint.
- How to create a small interactive UI so non-developers can try the model.

This helped me learn how decisions in preprocessing (e.g., including bigrams, handling negations) affect results in a visible way.

---

## What’s inside (project structure)
Sentiment Analysis/
│
├── app.py # Flask/FastAPI main application
├── sentiment_model.py # Script containing model loading & prediction functions
├── sentiment_model.pkl # Saved trained sentiment analysis model
├── tfidf_vectorizer.pkl # Saved TF-IDF vectorizer
├── training.csv.zip # Dataset used for training (Sentiment140)
│
├── templates
│ └── index.html # Frontend UI for user interaction
│
├── static
│ └── twitter-bg.png # Example background image (Twitter logo)
│
└── README.md # Documentation file
