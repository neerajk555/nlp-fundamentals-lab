"""
Exercise 2 — Word Embeddings Exploration and Visualisation
Module 1: NLP Fundamentals (Revision)

Goal: Load pre-trained GloVe embeddings, compute cosine similarity between
general and domain-specific word pairs, find nearest neighbours for seed words,
and visualise embedding clusters in 2D using PCA.

Run from the project root: python exercises/02_word_embeddings.py

Note: first run downloads a ~69MB pre-trained GloVe vector file automatically
and caches it locally — subsequent runs reuse the cached copy.

IMPLEMENTATION NOTE: this loader uses only pandas + numpy (no gensim). gensim
depends on a C extension that, as of early Python 3.14 releases, does not yet
have prebuilt wheels for every platform and will fail to build from source on
some systems. Loading the raw GloVe vector file directly with pandas/numpy
avoids that dependency entirely while producing the same results.

Full concept explanation, line-by-line walkthrough, expected output, and homework
are in 02_Word_Embeddings.md
"""

import os
import gzip
import shutil
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

GLOVE_URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "module1_labs")
CACHE_PATH = os.path.join(CACHE_DIR, "glove-wiki-gigaword-50.gz")


class SimpleGloveModel:
    """Minimal drop-in replacement for gensim's KeyedVectors, built on
    pandas + numpy only. Supports the handful of operations this exercise
    needs: `word in model`, `model[word]`, `model.similarity(w1, w2)`, and
    `model.most_similar(...)` (both single-word and positive/negative
    vector-arithmetic forms)."""

    def __init__(self, words, vectors):
        self.words = words
        self.matrix = vectors
        self.word_to_index = {w: i for i, w in enumerate(words)}
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.normed_matrix = self.matrix / norms

    @classmethod
    def from_gzip_word2vec_format(cls, gz_path):
        # The file has a header line "<vocab_size> <dim>", then one
        # "word v1 v2 ... vN" row per line — a standard word2vec-format
        # text file, just gzip-compressed. pandas parses this in one shot,
        # far faster than a manual line-by-line Python loop.
        df = pd.read_csv(gz_path, sep=" ", header=None, skiprows=1, quoting=3, engine="c")
        words = df[0].astype(str).tolist()
        vectors = df.iloc[:, 1:].to_numpy(dtype=np.float32)
        return cls(words, vectors)

    def __contains__(self, word):
        return word in self.word_to_index

    def __getitem__(self, word):
        return self.matrix[self.word_to_index[word]]

    def similarity(self, w1, w2):
        v1, v2 = self[w1], self[w2]
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

    def most_similar(self, word=None, positive=None, negative=None, topn=5):
        if word is not None:
            positive = [word]
        positive = positive or []
        negative = negative or []

        dim = self.matrix.shape[1]
        vec = np.zeros(dim, dtype=np.float32)
        for w in positive:
            vec += self[w]
        for w in negative:
            vec -= self[w]

        norm = np.linalg.norm(vec)
        if norm == 0:
            return []
        vec_normed = vec / norm

        sims = self.normed_matrix @ vec_normed
        idx_sorted = np.argsort(-sims)
        exclude = set(positive) | set(negative)

        results = []
        for idx in idx_sorted:
            w = self.words[idx]
            if w in exclude:
                continue
            results.append((w, float(sims[idx])))
            if len(results) >= topn:
                break
        return results


def download_glove_if_needed():
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        print(f"Downloading GloVe vectors (~69MB, one-time) to {CACHE_PATH} ...")
        tmp_path = CACHE_PATH + ".tmp"
        with urllib.request.urlopen(GLOVE_URL, timeout=120) as response, open(tmp_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        os.replace(tmp_path, CACHE_PATH)
        print("Download complete.")
    else:
        print(f"Using cached GloVe vectors at {CACHE_PATH}")
    return CACHE_PATH


def load_model():
    gz_path = download_glove_if_needed()
    print("Parsing GloVe vectors (a few seconds)...")
    model = SimpleGloveModel.from_gzip_word2vec_format(gz_path)
    print(f"Loaded {len(model.words):,} word vectors, {model.matrix.shape[1]} dimensions each.")
    return model


def load_data():
    pairs_df = pd.read_csv("data/domain_word_pairs.csv")
    seeds_df = pd.read_csv("data/seed_words.csv")
    return pairs_df, seeds_df


def score_word_pairs(model, pairs_df):
    def safe_similarity(w1, w2):
        if w1 in model and w2 in model:
            return round(model.similarity(w1, w2), 3)
        return None

    pairs_df = pairs_df.copy()
    pairs_df["cosine_similarity"] = pairs_df.apply(
        lambda row: safe_similarity(row["word1"], row["word2"]), axis=1
    )
    print(pairs_df[["word1", "word2", "category", "domain", "cosine_similarity"]])
    return pairs_df


def find_nearest_neighbours(model, seeds_df, topn=5):
    for word in seeds_df["seed_word"]:
        if word in model:
            neighbours = model.most_similar(word=word, topn=topn)
            print(f"\nNearest neighbours of '{word}':")
            for neighbour, score in neighbours:
                print(f"   {neighbour}  ({round(score, 3)})")
        else:
            print(f"\n'{word}' not found in model vocabulary — skipping")


def visualise_embeddings(model, pairs_df, seeds_df, output_path="embedding_plot.png"):
    words_to_plot = list(seeds_df["seed_word"]) + [
        w for pair in zip(pairs_df["word1"], pairs_df["word2"]) for w in pair
    ]
    words_to_plot = [w for w in set(words_to_plot) if w in model]

    vectors = [model[w] for w in words_to_plot]
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(vectors)

    plt.figure(figsize=(9, 7))
    plt.scatter(reduced[:, 0], reduced[:, 1])
    for i, word in enumerate(words_to_plot):
        plt.annotate(word, (reduced[i, 0], reduced[i, 1]))
    plt.title("Word Embeddings Projected to 2D (PCA)")
    plt.savefig(output_path)
    print(f"\nSaved embedding visualisation to {output_path}")


def main():
    model = load_model()
    pairs_df, seeds_df = load_data()

    print("\n" + "=" * 80)
    print("STAGE 1: Cosine similarity — general vs domain-specific word pairs")
    print("=" * 80)
    score_word_pairs(model, pairs_df)

    print("\n" + "=" * 80)
    print("STAGE 2: Nearest neighbours for seed words")
    print("=" * 80)
    find_nearest_neighbours(model, seeds_df)

    print("\n" + "=" * 80)
    print("STAGE 3: 2D visualisation of embedding space (PCA)")
    print("=" * 80)
    visualise_embeddings(model, pairs_df, seeds_df)


if __name__ == "__main__":
    main()
