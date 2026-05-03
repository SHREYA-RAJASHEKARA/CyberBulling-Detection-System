import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Load dataset
df = pd.read_csv("data.csv")

# Use correct column
df['text'] = df['tweet_text']

# Convert labels
df['label'] = df['cyberbullying_type'].apply(
    lambda x: 0 if x == "not_cyberbullying" else 1
)

# Clean text
def clean(text):
    return re.sub(r'[^a-zA-Z ]', '', str(text).lower())

df['text'] = df['text'].apply(clean)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Train model
model = LinearSVC()
model.fit(X, y)

# Save model
joblib.dump(model, "model/svm_model.pkl")
joblib.dump(vectorizer, "model/tfidf.pkl")

print("Model trained!")