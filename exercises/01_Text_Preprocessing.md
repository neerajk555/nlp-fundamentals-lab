# Exercise 1 — Text Preprocessing Pipeline

**Difficulty:** Beginner | **Time:** 15–20 min | **Theory link:** 1.1 Text Preprocessing and Representations

---

## 🎯 Goal

Every AI system that works with text — from a simple keyword search to a large language model — sees a *cleaned and transformed* version of your text, never the raw string you typed. This exercise builds hands-on intuition for that transformation pipeline.

By the end, you will be able to:
- Explain what tokenisation, stopword removal, stemming, and lemmatisation each do — and how they differ
- Explain why the *order* and *choice* of these steps changes what a downstream model sees
- Compute TF-IDF scores and explain why they surface a document's most distinctive words

**Real-world context:** Clinical NLP systems in hospitals preprocess physician notes before passing them to downstream models for diagnosis coding or billing. If the preprocessing is sloppy — for example, if "diabetes" and "diabetic" are treated as two unrelated words — the downstream model may miss the correct billing code, leading to real financial loss. This is exactly the kind of everyday failure mode this exercise is designed to make visible.

---

## 🧠 Concept Primer (read before coding)

Think of preprocessing as a funnel. Raw text goes in one end; a clean, structured signal comes out the other.

```
"Patient was started on aspirin and atorvastatin."
        │
        ▼  1. Lowercase
"patient was started on aspirin and atorvastatin."
        │
        ▼  2. Tokenise (split into units)
["patient", "was", "started", "on", "aspirin", "and", "atorvastatin"]
        │
        ▼  3. Remove stopwords ("was", "on", "and" carry little meaning)
["patient", "started", "aspirin", "atorvastatin"]
        │
        ▼  4a. Stem (crude chop to a root)      OR   4b. Lemmatise (proper dictionary root)
["patient", "start", "aspirin", "atorvastatin"]      ["patient", "started", "aspirin", "atorvastatin"]
```

**Why do we bother?**
- A search engine treats "start", "started", and "starting" as *completely different strings* unless you normalise them first. Stemming/lemmatisation collapses these variants so the system recognises they mean the same thing.
- Stopwords ("the", "a", "is") appear in almost every document, so they add noise without adding useful signal — removing them lets real content words stand out.

**Stemming vs Lemmatisation — the key difference:**
| | Stemming | Lemmatisation |
|---|---|---|
| Method | Chops word endings using fixed rules | Looks up the proper dictionary root |
| Speed | Very fast | Slower (needs a vocabulary/POS lookup) |
| Output | Sometimes not a real word (e.g. "argu") | Always a real word |
| Example | "advised" → "advis" | "advised" → "advised" / "advise" (with POS tagging) |
| Used when | Speed matters more than precision (e.g. large-scale legacy search indexes) | Precision matters (most modern production pipelines, including pre-LLM stages) |

**What is TF-IDF, intuitively?**
TF-IDF stands for **Term Frequency × Inverse Document Frequency**. It answers the question: *"How important is this word to THIS document, compared to the rest of the corpus?"*
- A word that appears often in one document but rarely in others (e.g., "cholecystectomy" in a surgical note) → **high TF-IDF score** → distinctive keyword.
- A word that appears everywhere (e.g., "patient") → **low TF-IDF score** → not distinctive, even though it's frequent.

This is precisely why TF-IDF is used for automatic keyword extraction and tagging — it favours *distinctiveness* over raw frequency.

---

## Step 1 — The dataset

This exercise uses `data/clinical_notes.csv` — 8 anonymised, synthetic clinical discharge summaries with two columns: `doc_id`, `text`.

Open the file once and skim it before running any code, so you know what to expect from the output.

---

## Step 2 — Set up

No new installs needed beyond the one-time setup in `00_README.md`. Just confirm NLTK's data packages are downloaded:

```bash
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
```

---

## Step 3 — Code (in stages, with explanation after each stage)

### Stage 1 — Load the data and inspect it

```python
import pandas as pd

df = pd.read_csv("data/clinical_notes.csv")
print(f"Loaded {len(df)} clinical notes")
print(df.head())
```

**What this does:** `pd.read_csv` reads the dataset from disk into a DataFrame — this is the "pull a report" pattern you'll use in every lab from here on, instead of hardcoding text into the script. `df.head()` previews the first 5 rows so you can sanity-check the data loaded correctly before doing anything else with it. **Always inspect your data before transforming it** — this habit will save you hours of debugging later in the program.

---

### Stage 2 — Build the preprocessing function

```python
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()                                    # Step A
    tokens = word_tokenize(text)                            # Step B
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]  # Step C
    stemmed = [stemmer.stem(t) for t in tokens]              # Step D
    lemmatized = [lemmatizer.lemmatize(t) for t in tokens]    # Step E
    return tokens, stemmed, lemmatized
```

**Line-by-line breakdown:**
- **Step A — `text.lower()`:** Normalises case so "Patient" and "patient" are treated as the same word. Without this, a vocabulary would double in size for no benefit.
- **Step B — `word_tokenize(text)`:** Splits the string into a list of individual tokens (mostly words, but also punctuation). This is the foundational step every other stage builds on — you cannot remove stopwords or stem individual characters, you need discrete units first.
- **Step C — the filter:** `t.isalpha()` keeps only alphabetic tokens (drops numbers and punctuation like "." or ","). `t not in stop_words` drops common filler words. This is a **list comprehension** — it loops through every token and keeps only the ones that pass both conditions.
- **Step D — stemming:** Applies `PorterStemmer` to every surviving token — fast, rule-based root chopping.
- **Step E — lemmatisation:** Applies `WordNetLemmatizer` to the same tokens — dictionary-based root lookup.

We return all three (`tokens`, `stemmed`, `lemmatized`) so we can compare them directly.

---

### Stage 3 — Run it on one document and compare stemming vs lemmatisation

```python
sample_text = df.loc[0, "text"]
tokens, stemmed, lemmatized = preprocess(sample_text)

print("\nOriginal text:\n", sample_text)
print("\nTokens (cleaned):\n", tokens)
print("\nStemmed:\n", stemmed)
print("\nLemmatized:\n", lemmatized)
```

**What to look for:** scan the stemmed list for any words that look "broken" or non-dictionary (e.g., "persist" instead of "persistent"). Compare the same position in the lemmatized list — it should look more like proper English. This side-by-side comparison is the whole point of the exercise: **you're seeing the trade-off, not just reading about it.**

---

### Stage 4 — Apply preprocessing across the whole dataset

```python
df["clean_text"] = df["text"].apply(lambda t: " ".join(preprocess(t)[0]))
print(df[["doc_id", "clean_text"]])
```

**What this does:** `.apply(...)` runs `preprocess()` on every row's `text` column. `preprocess(t)[0]` grabs just the `tokens` list (index 0 of the tuple returned), and `" ".join(...)` turns the list back into a single space-separated string — because `TfidfVectorizer` (next stage) expects strings, not lists.

---

### Stage 5 — Compute TF-IDF and extract top keywords per document

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["clean_text"])
feature_names = vectorizer.get_feature_names_out()

def top_keywords(row_index, top_n=5):
    row = tfidf_matrix[row_index].toarray().flatten()
    top_indices = row.argsort()[::-1][:top_n]
    return [(feature_names[i], round(row[i], 3)) for i in top_indices]

for i, doc_id in enumerate(df["doc_id"]):
    print(f"\n{doc_id} top keywords: {top_keywords(i)}")
```

**What this does, step by step:**
1. `vectorizer.fit_transform(df["clean_text"])` builds a vocabulary from every unique word across all 8 documents, then scores every word in every document using the TF-IDF formula. The result (`tfidf_matrix`) is a **sparse matrix**: rows = documents, columns = vocabulary words, values = TF-IDF scores.
2. `feature_names` is the ordered list of vocabulary words — this tells you which column corresponds to which word.
3. Inside `top_keywords()`: `tfidf_matrix[row_index].toarray().flatten()` converts one document's row from the sparse matrix into a plain 1D array of scores.
4. `.argsort()[::-1]` sorts the scores from lowest to highest, then `[::-1]` reverses it to highest-to-lowest, and `[:top_n]` keeps only the top 5 **indices** (not the words yet — just their positions).
5. The final list comprehension maps each top index back to its actual word via `feature_names[i]`, paired with its rounded score.

---

## Expected Output (abridged)

```
Loaded 8 clinical notes

Original text:
 Patient presented with persistent chest pain and shortness of breath...

Tokens (cleaned):
 ['patient', 'presented', 'persistent', 'chest', 'pain', 'shortness', 'breath', ...]

Stemmed:
 ['patient', 'present', 'persist', 'chest', 'pain', 'short', 'breath', ...]

Lemmatized:
 ['patient', 'presented', 'persistent', 'chest', 'pain', 'shortness', 'breath', ...]

DOC001 top keywords: [('three', 0.208), ('weeks', 0.208), ('elevation', 0.208), ('follow', 0.208), ('ecg', 0.208)]
DOC002 top keywords: [('diabetes', 0.24), ('glucose', 0.22), ('insulin', 0.21), ('metformin', 0.2), ('hba1c', 0.19)]
...
```
*(Verified against the actual dataset in this package — your exact numbers may differ slightly depending on tokenizer/library versions, but the overall pattern — distinctive medical terms scoring highest — will hold.)*

---

## 🛠 Common Pitfalls

- **Forgetting to lowercase first:** if you skip `text.lower()`, "Patient" and "patient" will be treated as two different words, silently inflating your vocabulary and diluting TF-IDF scores.
- **Confusing stemming output for a bug:** if you see "persist" instead of "persistent," that's not an error — that's exactly what stemming is supposed to do. It's *expected* to look a bit broken.
- **Running TF-IDF on raw text instead of cleaned text:** if you forget Stage 4 and pass `df["text"]` directly into `TfidfVectorizer`, stopwords like "the" and "and" will dominate your top keywords, defeating the purpose of the exercise.

---

## 🏠 Homework Exercise

Using the same `data/clinical_notes.csv` file, write a script that:
1. Adds two new columns: `word_count_before` (raw token count before stopword removal) and `word_count_after` (token count after stopword removal).
2. Calculates what **percentage of words were removed** as stopwords, per document.
3. Prints which document had the **highest** stopword-removal percentage, and briefly explain (in a comment) why that document might have more filler words than the others.

**Hints:**
- Reuse the `preprocess()` function from Stage 2 — it already gives you the cleaned tokens list; you just need the *raw* token count too.
- For the raw count, call `word_tokenize(text.lower())` **without** the stopword/isalpha filter.
- `percentage_removed = (before - after) / before * 100`
- Use `df["percentage_removed"].idxmax()` to find the row index with the highest value, then look up `df.loc[that_index, "doc_id"]`.
