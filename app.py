"""import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import re

# Load the transformer summarizer
summariser = pipeline("summarization")

# Function to split text into sentences using regex (instead of nltk)


def split_into_sentences(text):
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    return [s for s in sentences if s]

# TF-IDF summarization function


def tfidf_summarizer(text, num_sentences=3):
    sentences = split_into_sentences(text)
    if len(sentences) <= num_sentences:
        return text  # return original if not enough sentences

    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    scores = similarity_matrix.sum(axis=1)
    ranked_sentences = [sentences[i] for i in scores.argsort()[::-1]]
    summary = ' '.join(ranked_sentences[:num_sentences])
    return summary


# Streamlit UI
st.title("Text Summarizer App")
st.write("Choose between TF-IDF summarization and Transformer-based summarization.")

text_input = st.text_area("Enter your text here", height=300)

summary_type = st.radio("Choose summarization method:",
                        ("TF-IDF", "Transformer"))

if st.button("Summarize"):
    if not text_input.strip():
        st.warning("Please enter some text to summarize.")
    else:
        with st.spinner("Summarizing..."):
            if summary_type == "TF-IDF":
                summary = tfidf_summarizer(text_input)
            else:
                # Transformer-based summary
                summary = summariser(text_input, max_length=100, min_length=30, do_sample=False)[
                    0]['summary_text']
            st.subheader("Summary:")
            st.write(summary)
"""
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
from transformers import pipeline

# Load transformer summarizer


@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")


summarizer = load_summarizer()

# Clean and split text into sentences (without nltk)


def split_sentences(text):
    text = re.sub(r'\s+', ' ', text.strip())
    return re.split(r'(?<=[.!?]) +', text)

# TF-IDF based summary (TextRank-inspired logic)


def tfidf_summary(text, num_sentences=3):
    sentences = split_sentences(text)
    if len(sentences) <= num_sentences:
        return text

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(sentences)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    scores = similarity_matrix.sum(axis=1)
    ranked_sentences = [sentences[i]
                        for i in np.argsort(scores, axis=0)[::-1][:num_sentences]]
    return ' '.join(ranked_sentences)

# ---------------------- Streamlit UI ---------------------- #


st.set_page_config(page_title="Comparative Text Summarizer", layout="centered")
st.title("🧠 Comparative Text Summarizer")
st.markdown(
    "Summarize text using **TF-IDF + TextRank** and **Transformer** models.")

user_input = st.text_area("✏️ Enter your text here:", height=300)

col1, col2 = st.columns(2)
with col1:
    tfidf_len = st.slider("TF-IDF: Number of sentences",
                          min_value=1, max_value=10, value=3)
with col2:
    max_len = st.slider("Transformer: Max summary length",
                        min_value=30, max_value=200, value=100)

min_len = max(10, int(max_len / 2))  # heuristic for min length

if st.button("📌 Summarize"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Generating summaries..."):
            st.subheader("🧪 TF-IDF Summary")
            tfidf_output = tfidf_summary(user_input, num_sentences=tfidf_len)
            st.success(tfidf_output)

            st.subheader("🤖 Transformer-based Summary")
            transformer_output = summarizer(
                user_input,
                max_length=max_len,
                min_length=min_len,
                do_sample=False
            )[0]['summary_text']
            st.success(transformer_output)
