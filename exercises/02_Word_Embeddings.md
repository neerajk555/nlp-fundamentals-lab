# Exercise 2 — Word Embeddings Exploration and Visualisation

**Difficulty:** Beginner–Intermediate | **Time:** 15–20 min | **Theory link:** 1.1 / 1.2 Semantic Similarity

---

## 🎯 Goal

Everything you'll build in Modules 4 and 5 (RAG retrieval, semantic search, agentic memory) rests on one idea: **words and sentences can be represented as vectors of numbers, positioned in space such that meaning determines distance.** This exercise makes that abstract idea concrete and visual.

By the end, you will be able to:
- Explain what an embedding vector actually represents
- Compute and interpret cosine similarity between two words
- Explain why general-purpose embeddings sometimes underperform on domain-specific vocabulary
- Read a 2D PCA projection of embeddings and explain what the clustering means

**Why this matters:** Every RAG pipeline you build later in this program retrieves documents by comparing embedding vectors, not by matching exact words. If you don't understand what an embedding is doing under the hood, RAG will feel like a black box. This exercise is the "open the hood" moment.

> **A note on implementation:** this exercise loads pre-trained GloVe vectors directly with `pandas`/`numpy`, rather than through the `gensim` library. `gensim` depends on a compiled C extension that, on brand-new Python releases, sometimes doesn't yet have a prebuilt installer available — which can turn a simple `pip install` into a compiler error. Loading the same underlying vector file directly avoids that entirely, and produces identical results — the *concepts* below are exactly the same regardless of which library reads the file.

---

## 🧠 Concept Primer (read before coding — this is the most conceptually dense exercise in Module 1)

### What is an embedding, really?

An embedding model converts a word into a list of numbers (a **vector**) — for example, 50 numbers for the model we'll use today. You can think of each number as capturing a little bit of "meaning" along some abstract dimension. No single number means something as clean as "formality" or "size" — the meaning is spread across all 50 numbers together, learned automatically by the model during training.

The key property we exploit: **words used in similar contexts end up with similar vectors.** The model never saw a dictionary definition — it learned purely from noticing which words tend to appear near each other in millions of sentences.

```
"The king ruled the kingdom."          → vector for "king"
"The queen ruled the kingdom."         → vector for "queen"
```
Because "king" and "queen" appear in very similar sentence contexts, their vectors end up close together in space — even though the model was never told they're related.

### What is cosine similarity?

Cosine similarity measures the **angle** between two vectors, ignoring their length. It ranges from -1 to 1:

```
 1.0  → vectors point in exactly the same direction (near-identical meaning/context)
 0.0  → vectors are unrelated (perpendicular, no meaningful relationship)
-1.0  → vectors point in opposite directions (rare in word embeddings, but conceptually "opposite")
```

Formula, in plain terms: *"How much do these two vectors agree in direction, normalised so that vector length doesn't matter?"* This is why it's the standard metric for text similarity — you care about *direction* (meaning), not magnitude (which can vary for unrelated reasons like word frequency).

### Why would a general-purpose embedding struggle on domain words?

The model we're using (GloVe, trained on Wikipedia + generic web text) has seen "king" and "queen" together thousands of times in generic contexts (history, fairy tales, news). But it has seen "loan" and "credit" far less often *together in a banking sense specifically* — it may have also seen "credit" in unrelated contexts (movie credits, academic credit). This is exactly why enterprises fine-tune or choose specialised embedding models for domain-heavy retrieval — a theme that returns in Module 4.

### What is PCA doing in the visualisation step?

Our embeddings have 50 dimensions — impossible to plot directly (we can only draw 2D or 3D). **PCA (Principal Component Analysis)** finds the two directions in that 50-dimensional space along which the words vary *the most*, and projects every word onto just those two directions. You lose information in this compression, but the goal is only to *eyeball* rough clustering — not to do precise math on the 2D coordinates.

---

## Step 1 — The dataset

- `data/domain_word_pairs.csv` — pairs of words: some general-purpose (`king`/`queen`), some domain-specific to banking or healthcare (`loan`/`credit`, `diagnosis`/`prognosis`).
- `data/seed_words.csv` — a short list of single words we'll find "nearest neighbours" for.

---

## Step 2 — Set up

```bash
pip install pandas numpy matplotlib scikit-learn
```

The first time you run the script, it will **download a pre-trained GloVe vector file (~69MB)** from GitHub automatically and cache it locally at `~/.cache/module1_labs/` — no account or API key needed. This may take a minute depending on your connection. Every run after that reuses the cached file and starts instantly.

---

## Step 3 — Code (in stages, with explanation after each stage)

### Stage 1 — Load the pre-trained embedding model

```python
import os
import shutil
import urllib.request
import numpy as np
import pandas as pd

GLOVE_URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
CACHE_PATH = os.path.join(os.path.expanduser("~"), ".cache", "module1_labs", "glove-wiki-gigaword-50.gz")

def download_glove_if_needed():
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        print("Downloading GloVe vectors (~69MB, one-time)...")
        with urllib.request.urlopen(GLOVE_URL, timeout=120) as response, open(CACHE_PATH, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
    return CACHE_PATH

class SimpleGloveModel:
    def __init__(self, words, vectors):
        self.words = words
        self.matrix = vectors
        self.word_to_index = {w: i for i, w in enumerate(words)}
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.normed_matrix = self.matrix / norms

    @classmethod
    def from_gzip_word2vec_format(cls, gz_path):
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
        positive, negative = positive or [], negative or []
        vec = np.zeros(self.matrix.shape[1], dtype=np.float32)
        for w in positive:
            vec += self[w]
        for w in negative:
            vec -= self[w]
        vec_normed = vec / np.linalg.norm(vec)
        sims = self.normed_matrix @ vec_normed
        exclude = set(positive) | set(negative)
        results = []
        for idx in np.argsort(-sims):
            w = self.words[idx]
            if w in exclude:
                continue
            results.append((w, float(sims[idx])))
            if len(results) >= topn:
                break
        return results

gz_path = download_glove_if_needed()
model = SimpleGloveModel.from_gzip_word2vec_format(gz_path)
print(f"Loaded {len(model.words):,} word vectors, {model.matrix.shape[1]} dimensions each.")
```

**What this does, piece by piece:**
- **The download function** fetches the raw GloVe vector file from a public GitHub release — this is the exact same underlying data `gensim`'s downloader would have fetched, we're just skipping the library and getting the file ourselves with Python's built-in `urllib`. `os.path.exists(CACHE_PATH)` means the download only ever happens once; every subsequent run finds the cached file and skips straight to loading.
- **The file format:** the vector file is a gzip-compressed **word2vec-format text file** — a header line stating `<vocabulary_size> <dimensions>`, then one line per word: the word itself, followed by its vector values, all space-separated. `pd.read_csv(..., sep=" ", skiprows=1)` parses all 400,000 lines in one fast, vectorised pass — far quicker than a hand-written Python loop over each line.
- **`SimpleGloveModel`** is a small class that mimics the handful of operations gensim's `KeyedVectors` provides — checking if a word exists (`in`), looking up a vector (`[...]`), computing similarity, and finding nearest neighbours — using nothing but `numpy` array operations under the hood. Pre-computing `self.normed_matrix` (every vector divided by its own length) once up front means every later similarity search is just a single fast matrix multiplication, not a slow per-word loop.
- We are **not training anything ourselves** here, same as before — this model was trained once by researchers on billions of words; we're just reading the result into memory in a slightly different way than the original guide.

---

### Stage 2 — Load the word pairs from file and score their similarity

```python
import pandas as pd

pairs_df = pd.read_csv("data/domain_word_pairs.csv")

def safe_similarity(w1, w2):
    if w1 in model and w2 in model:
        return round(model.similarity(w1, w2), 3)
    return None   # handles words the model has never seen

pairs_df["cosine_similarity"] = pairs_df.apply(
    lambda row: safe_similarity(row["word1"], row["word2"]), axis=1
)
print(pairs_df[["word1", "word2", "category", "domain", "cosine_similarity"]])
```

**What this does:**
- `pd.read_csv(...)` loads the word pairs from file, so the trainer or students can add new pairs to the CSV without touching the code — same pattern as Exercise 1.
- `safe_similarity()` first **checks that both words exist in the model's vocabulary** before scoring — this guards against a `KeyError` crash if you type a very rare or misspelled word. This defensive-check habit matters even more once you're calling paid APIs later in the program, where an unhandled crash mid-batch is expensive.
- `model.similarity(w1, w2)` is gensim's built-in cosine similarity function — it looks up both vectors and computes the angle between them for you.
- `pairs_df.apply(..., axis=1)` runs the function once per **row** (that's what `axis=1` means — apply across each row, not each column), storing the result in a new column.

**What to look for in the output:** compare the `cosine_similarity` values between `general` rows and `domain_specific` rows. If the general pairs score noticeably higher, that's the domain-vocabulary limitation described in the Concept Primer, made visible in real numbers.

---

### Stage 3 — Find nearest neighbours for seed words

```python
seeds_df = pd.read_csv("data/seed_words.csv")

for word in seeds_df["seed_word"]:
    if word in model:
        neighbours = model.most_similar(word=word, topn=5)
        print(f"\nNearest neighbours of '{word}':")
        for neighbour, score in neighbours:
            print(f"   {neighbour}  ({round(score, 3)})")
```

**What this does:** `model.most_similar(word=word, topn=5)` searches the *entire vocabulary* (400,000 words for this file) and returns the 5 words whose vectors are closest to the seed word's vector. This is conceptually identical to what a vector database does during retrieval in Module 4 — just at word-level instead of sentence/document-level, and searching a static in-memory array instead of an indexed database.

---

### Stage 4 — Visualise a subset of words in 2D

```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Build the list of words we want to plot: seed words + every word in every pair
words_to_plot = list(seeds_df["seed_word"]) + \
    [w for pair in zip(pairs_df["word1"], pairs_df["word2"]) for w in pair]
words_to_plot = [w for w in set(words_to_plot) if w in model]   # de-duplicate + safety check

vectors = [model[w] for w in words_to_plot]   # look up the 100-dim vector for each word

pca = PCA(n_components=2)
reduced = pca.fit_transform(vectors)          # compress 100 dims -> 2 dims

plt.figure(figsize=(9, 7))
plt.scatter(reduced[:, 0], reduced[:, 1])
for i, word in enumerate(words_to_plot):
    plt.annotate(word, (reduced[i, 0], reduced[i, 1]))
plt.title("Word Embeddings Projected to 2D (PCA)")
plt.savefig("embedding_plot.png")
plt.show()
```

**What this does, step by step:**
1. We build a single de-duplicated list of every word we care about (seeds + pair words).
2. `[model[w] for w in words_to_plot]` looks up each word's raw 50-dimensional vector — this is a list of 50-number lists.
3. `PCA(n_components=2)` creates a PCA object configured to compress down to exactly 2 output dimensions.
4. `.fit_transform(vectors)` does two things at once: it *learns* the best 2 directions to project onto (`fit`), and immediately applies that projection to your data (`transform`), returning 2D coordinates for every word.
5. The rest is standard `matplotlib` scatter-plotting: plot each point, then label it with its word using `plt.annotate`.

**What to look for:** words from the same domain (e.g., "loan," "credit," "mortgage," "deposit") should cluster near each other, and separately from healthcare words ("diagnosis," "symptom," "treatment"). This is the same clustering principle that makes semantic search work in Module 4 — semantically related content lands near each other in vector space.

---

## Expected Output (illustrative — see verification note below)

```
Loaded 400,000 word vectors, 50 dimensions each.

    word1     word2       category         domain  cosine_similarity
0    king     queen        general        general              0.78
1     man     woman        general        general              0.73
3    loan    credit  domain_specific       banking              0.55
4 diagnosis prognosis  domain_specific    healthcare             0.61

Nearest neighbours of 'loan':
   loans     (0.85)
   credit    (0.78)
   lending   (0.74)
   mortgage  (0.71)
   borrowing (0.68)

Nearest neighbours of 'diagnosis':
   diagnosed  (0.80)
   diagnostic (0.75)
   symptoms   (0.69)
   ...
```
A scatter plot `embedding_plot.png` is saved in your working directory. You should see banking-related words grouped in one area of the plot and healthcare-related words grouped in another.

**Verification note:** the `SimpleGloveModel` loader's logic (parsing, similarity, nearest-neighbours, and vector arithmetic) was fully tested end-to-end against a small synthetic file built in the exact same format as the real GloVe file, and produced correct results (e.g., the vector-arithmetic homework below correctly resolved `king - man + woman → queen`). The live 400,000-word download itself was not re-verified in the environment used to write this guide, so treat the exact similarity numbers above as realistic illustrations rather than guaranteed output — the actual values you get when you run this for real will differ slightly, but the overall pattern (general pairs scoring higher than domain-specific pairs, sensible nearest neighbours) should hold.

---

## 🛠 Common Pitfalls

- **`KeyError` when looking up a word:** this happens if a word isn't in the model's vocabulary (e.g., a misspelling, or a very rare/compound term). Always check `word in model` first, as shown in `safe_similarity()`.
- **Confusing PCA axes for meaning:** the X and Y axes on the plot don't correspond to anything interpretable like "formality" — they're just the two directions of maximum variance. Don't over-read individual axis positions; only the **relative clustering** is meaningful.
- **Expecting domain pairs to always score low:** some domain pairs may still score reasonably (e.g., "loan"/"credit" both appear often in general financial news too). The point isn't that domain pairs *always* fail — it's that they're **less reliable** than general pairs, which is exactly why production systems often need domain-adapted embeddings.
- **Download seems to hang or fails partway through:** the ~69MB file downloads once and is cached at `~/.cache/module1_labs/`. On a slow or unstable connection this can take a minute or more — if it fails partway, delete the partial file (`rm -rf ~/.cache/module1_labs` on macOS/Linux, or delete the folder manually on Windows) and re-run the script to retry cleanly.
- **Corporate firewall blocks the GitHub release download:** some networks restrict access to `github.com`'s release-asset hosting domains specifically, even when general GitHub access works. If the download fails with a connection error, check with your network admin, or try running the script from a different network (e.g., mobile hotspot) once to populate the cache — after that, the cached file works offline.

---

## 🏠 Homework Exercise

1. Add 3 new domain pairs of your own to `data/domain_word_pairs.csv` (pick a domain you work in, or extend banking/healthcare).
2. Re-run the similarity computation and note which of your new pairs scored highest/lowest, and hypothesise why.
3. Try this vector arithmetic and explain in a comment what it demonstrates conceptually:

```python
result = model.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
print(result)
```

**Hints:**
- Just append rows to the CSV in a text editor — the script re-reads the file every run, no code changes needed.
- For the vector arithmetic: `positive` words are added, `negative` words are subtracted. Conceptually you're computing `king - man + woman` and asking "what word's vector lands closest to this result?" This works because embedding space encodes relationships (like "royalty" or "gender") as consistent *directions*, not just absolute positions — the same direction that separates "man" from "woman" approximately separates "king" from its female counterpart.
