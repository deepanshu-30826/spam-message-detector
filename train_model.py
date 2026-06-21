"""
train_model.py
Trains a Spam Message Detector using TF-IDF + Multinomial Naive Bayes.
Run this once to generate model.pkl and vectorizer.pkl.
"""

import re
import string
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score

from stemmer import PorterStemmer  # lightweight, offline Porter Stemmer (no NLTK download needed)

# A standard English stopword list (kept local so the project runs fully offline,
# without needing to download NLTK's stopwords corpus).
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd
she'll she's should shouldn't so some such than that that's the their theirs
them themselves then there there's these they they'd they'll they're they've
this those through to too under until up very was wasn't we we'd we'll we're
we've were weren't what what's when when's where where's which while who
who's whom why why's with won't would wouldn't you you'd you'll you're you've
your yours yourself yourselves
""".split())

stemmer = PorterStemmer()


def preprocess_text(text):
    """Lowercase, remove punctuation, remove stopwords, and apply stemming."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)  # remove standalone digits/noise
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in STOPWORDS and w.strip()]
    return " ".join(words)


def main():
    # 1. Load dataset
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["label", "message"]]

    # 2. Clean dataset: drop nulls and duplicates
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    # 3. Encode labels: ham = 0, spam = 1
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # 4. Preprocess all messages
    df["clean_message"] = df["message"].apply(preprocess_text)

    # 5. Feature extraction with TF-IDF
    vectorizer = TfidfVectorizer(max_features=3000)
    X = vectorizer.fit_transform(df["clean_message"]).toarray()
    y = df["label"]

    # 6. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 7. Train Multinomial Naive Bayes
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # 8. Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")

    # 9. Save model and vectorizer
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Saved model.pkl and vectorizer.pkl")


if __name__ == "__main__":
    main()
