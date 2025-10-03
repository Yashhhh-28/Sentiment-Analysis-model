import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
df=pd.read_csv('training.csv.zip',encoding='latin1')
print("dataset shape:",df.shape)
print("/nColumn Information:")
df.info()
print("/n First 5 rows of the dataset are:")
print(df.head())
print("/n Checking for missing values in the dataset:")
print(df.isnull().sum())
# Rename Column
df.columns= ['target','ids','date','flag','user','text']
# Map target values to readable labels
df['target'] = df['target'].map({0:"negative", 2:"neutral", 4:"positive"})
# Take a balanced sample 
df = df.groupby('target').apply(lambda x: x.sample(50000, random_state=42)).reset_index(drop=True)
print(df.head())
def clean_text(text):
    text = re.sub(r'http\S+', '', text)              # remove urls
    text = re.sub(r'@\w+', '', text)                 # remove mentions
    text = re.sub(r'#', '', text)                    # remove hashtags
    text = text.translate(str.maketrans('', '', string.punctuation)) # remove punctuation
    text = text.lower()                              # lowercase
    return text

df['clean_text'] = df['text'].apply(clean_text)

X = df['clean_text']
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

import joblib
joblib.dump(model,"sentiment_model.pkl")
joblib.dump(vectorizer,"tfidf_vectorizer.pkl")
