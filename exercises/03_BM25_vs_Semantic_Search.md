# Exercise 3 — BM25 Keyword Search vs Semantic Search

**Difficulty:** Intermediate | **Time:** 15–20 min | **Theory link:** 1.2 Semantic Similarity and Information Retrieval

---

## 🎯 Goal

This exercise puts two fundamentally different search philosophies side by side on the *same* corpus and the *same* queries, so you can see exactly where each one breaks — not just read about it in theory.

By the end, you will be able to:
- Explain how BM25 scores documents based on term overlap
- Explain how sentence-embedding-based semantic search scores documents based on meaning
- Predict, for a given query, which approach is more likely to succeed or fail
- Explain why hybrid search (covered in Module 4) exists at all

**Real-world case — Banking:** A leading retail bank's customer support portal used BM25 keyword search over its knowledge base. Customers asking *"can I postpone my EMI?"* got zero useful results, because all the policy documents used the phrase *"instalment deferral"* instead. This exercise reproduces that exact failure on a small scale, then shows the fix.

---

## 🧠 Concept Primer (read before coding)

### How does BM25 actually score a document?

BM25 ("Best Matching 25") is a refinement of the older TF-IDF idea, purpose-built for search ranking. In plain terms, for a given query, it asks of every document:

> *"How many of the query's exact words appear in this document, weighted by how rare those words are across the whole corpus, and adjusted so that very long documents don't win just by being long?"*

Three intuitions matter here:
1. **Exact word matching only.** BM25 has no concept of meaning — "EMI" and "instalment" are just two unrelated strings to it, even though a human knows they're related.
2. **Rare words matter more.** If a query word appears in almost every document (like "the" or "account"), matching it tells you very little. If a query word appears in only one or two documents, matching it is a strong signal.
3. **Length normalisation.** Without this, a very long document would score highly just by containing more words overall, even if it isn't actually more relevant. BM25 corrects for this.

**The practical consequence:** if your users phrase questions using different words than your documents use (a "vocabulary mismatch"), BM25 can fail completely — scoring the correct document at or near zero — even though a human would immediately see the connection.

### How does semantic search fix this?

Semantic search doesn't compare words at all — it compares **meaning**, via the embedding vectors you worked with in Exercise 2. Both the query and every document are converted into a vector using a *sentence embedding model* (not a word-level model this time — a model trained to embed whole sentences/passages). Then cosine similarity ranks documents by how close their *meaning* is to the query's *meaning*, regardless of exact wording.

**The trade-off:** semantic search can retrieve the right document even with completely different phrasing — but it can also retrieve a document that is topically similar without being precisely correct (e.g., confusing "loan restructuring" with "loan pre-closure" if the model isn't fine-tuned for banking). This is exactly why Module 4 introduces **hybrid search** — combining both approaches so you get the precision of exact matching *and* the flexibility of meaning-based matching.

```
                BM25 (keyword)              Semantic (embedding)
Strength:       exact terms, codes, IDs     paraphrased / differently worded queries
Weakness:       vocabulary mismatch          can drift toward "similar but wrong" topic
```

---

## Step 1 — The datasets

- `data/banking_faq.csv` — 12 short banking FAQ/policy snippets (the "corpus" we're searching over).
- `data/banking_queries.csv` — 5 test queries, including the EMI postponement example from the case study.

---

## Step 2 — Set up

```bash
pip install rank-bm25 sentence-transformers
```

The first run will download a small pre-trained sentence-embedding model (`all-MiniLM-L6-v2`, ~80MB) automatically.

---

## Step 3 — Code (in stages, with explanation after each stage)

### Stage 1 — Load the corpus and queries from file

```python
import pandas as pd

docs_df = pd.read_csv("data/banking_faq.csv")
queries_df = pd.read_csv("data/banking_queries.csv")

corpus = docs_df["text"].tolist()
doc_ids = docs_df["doc_id"].tolist()

print(f"Loaded {len(corpus)} documents and {len(queries_df)} test queries")
```

**Why load from file:** the trainer or a participant can add a new FAQ document or a new test query to these CSVs at any point and re-run the exact same script — no code changes. This is the pattern you'll rely on heavily once you build real RAG pipelines in Module 4.

---

### Stage 2 — Build the BM25 (keyword) search index

```python
from rank_bm25 import BM25Okapi

tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

def bm25_search(query, top_k=3):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked = sorted(zip(doc_ids, corpus, scores), key=lambda x: x[2], reverse=True)
    return ranked[:top_k]
```

**What this does:**
- `tokenized_corpus = [doc.lower().split() for doc in corpus]` turns every document into a simple list of lowercase words (BM25 works on raw word lists, unlike the more careful preprocessing from Exercise 1 — this is intentional, so you see BM25's "out of the box" behaviour).
- `BM25Okapi(tokenized_corpus)` builds the search index — internally this precomputes term frequencies and document-length statistics so scoring is fast at query time.
- Inside `bm25_search()`: `bm25.get_scores(tokenized_query)` returns one score per document, measuring how well that document matches the query's exact words. `sorted(..., reverse=True)` ranks documents highest-score-first, and we keep only the top 3.

---

### Stage 3 — Build the semantic (embedding) search index

```python
from sentence_transformers import SentenceTransformer, util

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
corpus_embeddings = embed_model.encode(corpus, convert_to_tensor=True)

def semantic_search(query, top_k=3):
    query_embedding = embed_model.encode(query, convert_to_tensor=True)
    hits = util.semantic_search(query_embedding, corpus_embeddings, top_k=top_k)[0]
    return [(doc_ids[h["corpus_id"]], corpus[h["corpus_id"]], round(h["score"], 3)) for h in hits]
```

**What this does:**
- `SentenceTransformer("all-MiniLM-L6-v2")` loads a small, fast, pre-trained model specifically designed to embed *whole sentences* (not individual words like Exercise 2's GloVe model) into a single 384-dimension vector each.
- `embed_model.encode(corpus, ...)` converts **all 12 documents at once** into embedding vectors, computed a single time and stored in `corpus_embeddings` — this is important for efficiency: in a real system you embed your document corpus once (offline) and only embed the incoming query at request time.
- Inside `semantic_search()`: we embed just the query, then `util.semantic_search(...)` computes cosine similarity between the query vector and every document vector, returning the `top_k` highest-scoring matches, already sorted.
- The final list comprehension converts the raw hit objects (which reference documents by numeric index) back into human-readable `(doc_id, text, score)` tuples.

---

### Stage 4 — Run every query through both systems and compare

```python
for _, row in queries_df.iterrows():
    query = row["query_text"]
    print(f"\n{'='*80}\nQUERY: {query}")

    print("\n-- BM25 (keyword) results --")
    for doc_id, text, score in bm25_search(query):
        print(f"[{doc_id}] score={round(score,2)} -> {text[:90]}...")

    print("\n-- Semantic (embedding) results --")
    for doc_id, text, score in semantic_search(query):
        print(f"[{doc_id}] score={score} -> {text[:90]}...")
```

**What this does:** `queries_df.iterrows()` loops through every row of the queries file, running both search functions on each one and printing them side by side. This loop is the entire point of the exercise — reading the two result blocks next to each other for the same query is what makes the vocabulary-mismatch failure (and the fix) visible.

---

## Expected Output (verified against the dataset in this package)

```
================================================================================
QUERY: can I postpone my EMI?

-- BM25 (keyword) results --
[FAQ012] score=1.06 -> A stop payment request for a cheque can be submitted online...
[FAQ006] score=0.97 -> Customers can request a temporary card block through the mobile app...
[FAQ011] score=0.97 -> Customers facing repayment difficulty due to job loss may apply for restructuring...
```
Notice: **FAQ001 (the actually correct answer about instalment deferral) does not even make the top 3.** BM25 is only picking up on generic connector words like "can" and "my" — not the underlying concept of postponing a payment. This is the exact vocabulary-mismatch failure from the real banking case study, reproduced with real numbers.

```
-- Semantic (embedding) results --
[FAQ001] score=~0.60 -> Instalment deferral allows customers experiencing temporary financial hardship...
[FAQ011] score=~0.50 -> Customers facing repayment difficulty due to job loss may apply for restructuring...
[FAQ005] score=~0.30 -> Loan pre-closure charges are waived...
```
*(BM25 scores above are verified exactly against this dataset. Semantic scores are illustrative — exact cosine values vary slightly by `sentence-transformers` model version, but FAQ001 and FAQ011 should reliably surface at the top since they're the semantically correct matches.)*

---

## 🛠 Common Pitfalls

- **Expecting BM25 scores to be "zero" for a total mismatch:** in practice BM25 rarely gives an exact 0 — common connector words still produce small nonzero scores, which is *worse* in a way, because a wrong document can outrank the right one instead of returning nothing.
- **Forgetting that `encode()` on the full corpus should happen once:** if you accidentally call `embed_model.encode(corpus)` inside the query loop, you'll re-embed the entire document set on every single query — extremely wasteful. Always embed your static corpus once, outside the loop.
- **Comparing BM25 and semantic scores directly as if they're on the same scale:** they are not. BM25 scores are unbounded (can be any positive number); cosine similarity is bounded between -1 and 1. Compare each system's *ranking*, not the raw numbers across systems.

---

## 🏠 Homework Exercise

1. Add 3 new queries of your own to `data/banking_queries.csv` — deliberately phrase them using words that **don't** appear in `banking_faq.csv` (like the EMI example does).
2. Re-run the script and note which system handles your new queries better.
3. Try to construct (or find) **one query where BM25 outperforms semantic search.** Explain in a comment why that happened.

**Hints:**
- BM25 tends to win when a query contains an **exact code, ID, or rare specific term** — for example, if you added a query like "FAQ005 pre-closure charges," BM25 would nail the exact document instantly, while semantic search might spread its confidence across several "similar" documents.
- This exact trade-off — BM25 wins on precision for exact terms, semantic wins on flexibility for paraphrased queries — is the motivation for **hybrid search**, which you'll build in Module 4 (Option C: Hybrid Search on Azure AI Search).
