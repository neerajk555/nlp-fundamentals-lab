"""
Exercise 2 — Word Embeddings Exploration and Visualisation
Module 1: NLP Fundamentals (Revision)

Goal: Load a pre-trained embedding model, compute cosine similarity between
general and domain-specific word pairs, find nearest neighbours for seed words,
and visualise embedding clusters in 2D using PCA.

Run from the project root: python exercises/02_word_embeddings.py

Note: first run downloads a ~66MB pre-trained GloVe model automatically.

Full concept explanation, line-by-line walkthrough, expected output, and homework
are in 02_Word_Embeddings.md
"""

import pandas as pd
import gensim.downloader as api
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def load_model():
    print("Loading pre-trained GloVe model (first run downloads ~66MB)...")
    model = api.load("glove-wiki-gigaword-100")
    print("Model loaded.")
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
            neighbours = model.most_similar(word, topn=topn)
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
