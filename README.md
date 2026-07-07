# Module 1 — NLP Fundamentals (Revision)
## Hands-On Lab Package

**Day 1 | Beginner | 4 exercises, ~15–20 min each**

This package contains everything needed to run Module 1's hands-on labs: concept-primer lab guides, runnable Python scripts, the datasets they read from, and full environment setup instructions. Exercises 1–3 run fully offline; only Exercise 4's LLM-based comparison needs Azure OpenAI.

```
module1_labs/
├── README.md                              ← you are here — setup + index
├── requirements.txt                        ← all Python dependencies
├── .env.example                             ← template for Azure OpenAI credentials (Exercise 4 only)
├── data/
│   ├── clinical_notes.csv                  (Exercise 1)
│   ├── domain_word_pairs.csv               (Exercise 2)
│   ├── seed_words.csv                      (Exercise 2)
│   ├── banking_faq.csv                     (Exercise 3)
│   ├── banking_queries.csv                 (Exercise 3)
│   └── loan_agreements.csv                 (Exercise 4)
└── exercises/
    ├── 01_Text_Preprocessing.md   + 01_text_preprocessing.py
    ├── 02_Word_Embeddings.md      + 02_word_embeddings.py
    ├── 03_BM25_vs_Semantic_Search.md + 03_bm25_vs_semantic_search.py
    └── 04_NER_Comparison.md       + 04_ner_comparison.py
```

Each exercise is a **pair of files** in `exercises/`: a `.md` lab guide (concept primer, line-by-line code walkthrough, expected output, troubleshooting, homework) and the matching `.py` script that actually runs. **Read the `.md` first, then run the `.py`** — the guide gives you the "why," the script gives you the "go."

| # | Exercise | Theory Topic | Needs | Runtime |
|---|----------|--------------|-------|---------|
| 1 | Text Preprocessing Pipeline | 1.1 Text Preprocessing and Representations | Offline only (NLTK) | ~2 min |
| 2 | Word Embeddings Exploration | 1.1 / 1.2 Semantic Similarity | Offline, downloads ~69MB GloVe vector file on first run (pandas/numpy only — no `gensim`) | ~3 min |
| 3 | BM25 vs Semantic Search | 1.2 Semantic Similarity and Information Retrieval | Offline, downloads ~80MB sentence-embedding model on first run | ~2 min |
| 4 | NER: Rule-based vs ML vs LLM | 1.3 NER, Text Classification, and NLP Evaluation | Azure OpenAI (`gpt-4o-mini`) for the LLM-based part only | ~2 min |

---

## Quick Start (TL;DR)

```bash
python -m venv module1-env && source module1-env/bin/activate
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
python -m spacy download en_core_web_sm
cp .env.example .env   # only needed for Exercise 4's LLM part — see Step 5 below
python exercises/01_text_preprocessing.py
```

---

## One-Time Environment Setup

### 1. Create and activate a virtual environment
```bash
python -m venv module1-env
source module1-env/bin/activate        # Windows: module1-env\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download required NLTK data (used in Exercise 1)
```bash
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4
```

### 4. Download the spaCy model (used in Exercise 4)
```bash
python -m spacy download en_core_web_sm
```

### 5. Set up Azure OpenAI credentials (used in Exercise 4's LLM-based part only)

```bash
cp .env.example .env
```

Then open `.env` and fill in your real Azure OpenAI key, endpoint, and deployment name. Full step-by-step instructions for creating the Azure OpenAI resource and deployment — including exact portal navigation — are in `exercises/04_NER_Comparison.md` and in the setup comment block at the top of `exercises/04_ner_comparison.py`.

Exercises 1–3 need **no API keys** and run fully offline once dependencies are installed. Exercise 4's rule-based and spaCy sections also run offline — only its third (LLM) section needs Azure OpenAI, and the script will print a clear warning and skip just that part if `.env` isn't configured yet, rather than crashing.

---

## Running the Exercises

All scripts expect to be run **from the `module1_labs/` root folder** (not from inside `exercises/`), since they read data using relative paths like `data/clinical_notes.csv`.

```bash
python exercises/01_text_preprocessing.py
python exercises/02_word_embeddings.py
python exercises/03_bm25_vs_semantic_search.py
python exercises/04_ner_comparison.py
```

Each script prints its results directly to the console. `02_word_embeddings.py` additionally saves a plot to `embedding_plot.png` in the root folder.

---

## Editing the Datasets

Every script reads its data from a CSV file in `data/` — nothing is hardcoded in the Python files. To change what a script processes (add a new document, a new test query, a new word pair), just edit the relevant CSV in a text editor or spreadsheet tool and re-run the script. No code changes needed. This "pull a report, don't hardcode it" pattern is used consistently throughout the rest of the training program, so it's worth internalising here.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `LookupError` mentioning `punkt` or `stopwords` | NLTK data wasn't downloaded. Re-run Step 3 above. |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | spaCy model wasn't downloaded. Re-run Step 4 above. |
| Exercise 2 or 3 hangs or fails on first run | They download a pre-trained model (~66MB / ~80MB) the first time only. Check your internet connection; on a slow network, the first run can take a minute or two. Subsequent runs use the local cache and are fast. |
| Exercise 4 prints `[WARNING] Azure OpenAI not configured` | Expected if `.env` isn't set up yet — the rule-based and spaCy sections still ran fine above the warning. Complete Step 5 to unlock the LLM-based section. |
| `AuthenticationError` / `401` from Azure OpenAI | Check `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` in `.env` are copied exactly from the Azure Portal's **Keys and Endpoint** page, with no extra spaces or quotes. |
| `NotFoundError` / `404` referencing the model name | You're likely passing the **model name** instead of the **deployment name**. In Azure OpenAI, `AZURE_OPENAI_DEPLOYMENT` must match the deployment name you chose in Step 3 of the Azure setup (e.g. `gpt-4o-mini-deploy`), not `gpt-4o-mini` itself. |
| `ModuleNotFoundError` for any package | Confirm your virtual environment is activated, then re-run `pip install -r requirements.txt`. |
| A package fails to build from source with a C-compiler error (e.g. `error C2039`, `Failed building wheel for ...`) | Usually means you're on a very new Python version (e.g. 3.14) that a compiled package doesn't yet have a prebuilt installer for. Check `python --version` — this course is tested against **Python 3.10–3.12**; if you're on something newer, install 3.11 or 3.12 alongside your existing Python (`py -0p` on Windows to list installed versions, then `py -3.11 -m venv module1-env` to create the environment with that specific version) and recreate your virtual environment with it. Exercise 2 in this package no longer depends on `gensim` specifically (a common source of this error) and works fine on newer Python versions, but other libraries in later modules may not yet. |

---

## Suggested Pacing (fits inside a 45-min Day 1 slot)

| Time | Activity |
|------|----------|
| 0–5 min | Environment setup check |
| 5–15 min | Exercise 1 — Text Preprocessing |
| 15–25 min | Exercise 2 — Word Embeddings |
| 25–35 min | Exercise 3 — BM25 vs Semantic Search |
| 35–45 min | Exercise 4 — NER Comparison (or take-home if Azure setup isn't ready yet) |

Instructors: if a batch is running short on time or Azure access is still pending, Exercise 4 is the safest one to convert into a demo-along or take-home, since its rule-based and spaCy sections work standalone but its most instructive part (the LLM comparison) depends on Azure provisioning.
