"""
Exercise 1 — Text Preprocessing Pipeline
Module 1: NLP Fundamentals (Revision)

Goal: Build a guided text preprocessing pipeline on a sample corpus of anonymised
clinical discharge summaries. Perform tokenisation, stopword removal, stemming,
and lemmatisation. Compute TF-IDF scores and extract top keywords per document.

Run from the project root: python exercises/01_text_preprocessing.py

Full concept explanation, line-by-line walkthrough, expected output, and homework
are in 01_Text_Preprocessing.md
"""

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer


def load_data(path="data/clinical_notes.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} clinical notes")
    print(df.head())
    return df


def build_preprocess_fn():
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    def preprocess(text):
        text = text.lower()
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
        stemmed = [stemmer.stem(t) for t in tokens]
        lemmatized = [lemmatizer.lemmatize(t) for t in tokens]
        return tokens, stemmed, lemmatized

    return preprocess


def demo_single_document(df, preprocess):
    sample_text = df.loc[0, "text"]
    tokens, stemmed, lemmatized = preprocess(sample_text)

    print("\nOriginal text:\n", sample_text)
    print("\nTokens (cleaned):\n", tokens)
    print("\nStemmed:\n", stemmed)
    print("\nLemmatized:\n", lemmatized)


def compute_tfidf_keywords(df, preprocess, top_n=5):
    df = df.copy()
    df["clean_text"] = df["text"].apply(lambda t: " ".join(preprocess(t)[0]))

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df["clean_text"])
    feature_names = vectorizer.get_feature_names_out()

    def top_keywords(row_index):
        row = tfidf_matrix[row_index].toarray().flatten()
        top_indices = row.argsort()[::-1][:top_n]
        return [(feature_names[i], round(row[i], 3)) for i in top_indices]

    for i, doc_id in enumerate(df["doc_id"]):
        print(f"\n{doc_id} top keywords: {top_keywords(i)}")

    return df


def main():
    # NLTK data must be downloaded once — see README.md setup step 3
    df = load_data()
    preprocess = build_preprocess_fn()

    print("\n" + "=" * 80)
    print("STAGE 1: Single-document preprocessing demo")
    print("=" * 80)
    demo_single_document(df, preprocess)

    print("\n" + "=" * 80)
    print("STAGE 2: TF-IDF keyword extraction across the whole corpus")
    print("=" * 80)
    compute_tfidf_keywords(df, preprocess)


if __name__ == "__main__":
    main()
