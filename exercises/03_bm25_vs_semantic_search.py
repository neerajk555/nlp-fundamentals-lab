"""
Exercise 3 — BM25 Keyword Search vs Semantic Search
Module 1: NLP Fundamentals (Revision)

Goal: Build a BM25 keyword search system and a sentence-transformer semantic
search system over the same banking FAQ corpus. Run identical queries through
both and compare where keyword search fails due to vocabulary mismatch, and
where semantic search succeeds by matching meaning instead of exact words.

Run from the project root: python exercises/03_bm25_vs_semantic_search.py

Note: first run downloads a ~80MB pre-trained sentence-embedding model automatically.

Full concept explanation, line-by-line walkthrough, expected output, and homework
are in 03_BM25_vs_Semantic_Search.md
"""

import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util


def load_data():
    docs_df = pd.read_csv("data/banking_faq.csv")
    queries_df = pd.read_csv("data/banking_queries.csv")
    print(f"Loaded {len(docs_df)} documents and {len(queries_df)} test queries")
    return docs_df, queries_df


def build_bm25_index(corpus):
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def bm25_search(bm25, doc_ids, corpus, query, top_k=3):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked = sorted(zip(doc_ids, corpus, scores), key=lambda x: x[2], reverse=True)
    return ranked[:top_k]


def build_semantic_index(corpus, model_name="all-MiniLM-L6-v2"):
    print(f"Loading sentence embedding model '{model_name}' (first run downloads ~80MB)...")
    embed_model = SentenceTransformer(model_name)
    corpus_embeddings = embed_model.encode(corpus, convert_to_tensor=True)
    return embed_model, corpus_embeddings


def semantic_search(embed_model, corpus_embeddings, doc_ids, corpus, query, top_k=3):
    query_embedding = embed_model.encode(query, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)[0]
    return [
        (doc_ids[h["corpus_id"]], corpus[h["corpus_id"]], round(h["score"], 3))
        for h in hits
    ]


def main():
    docs_df, queries_df = load_data()
    corpus = docs_df["text"].tolist()
    doc_ids = docs_df["doc_id"].tolist()

    print("\n" + "=" * 80)
    print("Building BM25 (keyword) index...")
    print("=" * 80)
    bm25 = build_bm25_index(corpus)

    print("\n" + "=" * 80)
    print("Building semantic (embedding) index...")
    print("=" * 80)
    embed_model, corpus_embeddings = build_semantic_index(corpus)

    print("\n" + "=" * 80)
    print("Running every query through both systems")
    print("=" * 80)
    for _, row in queries_df.iterrows():
        query = row["query_text"]
        print(f"\n{'=' * 80}\nQUERY: {query}")

        print("\n-- BM25 (keyword) results --")
        for doc_id, text, score in bm25_search(bm25, doc_ids, corpus, query):
            print(f"[{doc_id}] score={round(score, 2)} -> {text[:90]}...")

        print("\n-- Semantic (embedding) results --")
        for doc_id, text, score in semantic_search(
            embed_model, corpus_embeddings, doc_ids, corpus, query
        ):
            print(f"[{doc_id}] score={score} -> {text[:90]}...")


if __name__ == "__main__":
    main()
