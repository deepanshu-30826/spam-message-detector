"""
app.py
Streamlit web app for the Spam Message Detector.
Run with: streamlit run app.py
"""

import re
import string
import pickle

import streamlit as st

from stemmer import PorterStemmer

# ----- Page config (dark, clean UI) -----
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered",
)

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
    """Same preprocessing pipeline used during training."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in STOPWORDS and w.strip()]
    return " ".join(words)


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


model, vectorizer = load_model()

# ----- Dark theme styling -----
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .result-spam {
        background-color: #3a1212;
        border: 1px solid #ff4b4b;
        color: #ff4b4b;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: 600;
        text-align: center;
    }
    .result-ham {
        background-color: #0f2e1c;
        border: 1px solid #21c354;
        color: #21c354;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.3rem;
        font-weight: 600;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----- Sidebar -----
with st.sidebar:
    st.header("📩 About this Project")
    st.write(
        "A Spam Message Detector built with **Scikit-Learn** and **NLP**, "
        "served through a **Streamlit** web app."
    )
    st.subheader("Tech Stack")
    st.markdown(
        "- Python\n"
        "- Streamlit\n"
        "- Scikit-Learn\n"
        "- TF-IDF Vectorizer\n"
        "- Multinomial Naive Bayes"
    )
    st.subheader("How it works")
    st.write(
        "1. Text is cleaned and stemmed\n"
        "2. Converted to TF-IDF features\n"
        "3. Classified by a trained Naive Bayes model"
    )
    st.markdown("---")
    st.caption("Built for educational purposes.")

# ----- Main UI -----
st.title("📩 Spam Message Detector")
st.write("Enter an SMS or text message below to check whether it's spam.")

message = st.text_area("Message", height=150, placeholder="Type or paste a message here...")

if st.button("Predict", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = preprocess_text(message)
        features = vectorizer.transform([cleaned]).toarray()
        prediction = model.predict(features)[0]

        if prediction == 1:
            st.markdown('<div class="result-spam">🚨 Spam Message</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-ham">✅ Not Spam</div>', unsafe_allow_html=True)
