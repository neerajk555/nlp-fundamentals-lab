# Exercise 4 — Named Entity Recognition: Rule-based vs ML-based vs LLM-based

**Difficulty:** Intermediate | **Time:** 15–20 min (+ one-time Azure setup) | **Theory link:** 1.3 NER, Text Classification, and NLP Evaluation

---

## 🎯 Goal

There are three fundamentally different ways to pull structured information (names, amounts, dates) out of unstructured text, and each has a real place in production systems. This exercise builds all three side by side so the trade-offs stop being theoretical.

By the end, you will be able to:
- Explain how rule-based extraction (regex) works, and where it breaks
- Explain how a pre-trained ML model (spaCy) generalises better than regex, but still doesn't know *your* custom schema
- Explain how an LLM can extract exactly the fields you define, and why that flexibility comes with a latency/cost trade-off
- Call the Azure OpenAI API for a structured extraction task, including handling imperfect output safely

**Real-world case — Banking:** A private bank processing 3,000 loan agreements per month used LLM-based NER to automate entity extraction from legal documents, cutting manual review time from 45 minutes per document to under 4 minutes, at 94% extraction accuracy.

---

## 🧠 Concept Primer (read before coding — this exercise combines three distinct techniques)

### Approach 1: Rule-based extraction (regex)

You write explicit **patterns** — "a currency amount looks like `INR` followed by digits and commas," "a percentage looks like digits followed by `%`." The computer doesn't understand anything; it's pure pattern matching.

- ✅ Free, instant, fully explainable — you can always say exactly *why* it matched.
- ❌ Extremely brittle. If a document writes the amount in words ("eight hundred fifty thousand rupees") instead of digits, or reverses the usual sentence order, your pattern silently fails to match — with no warning.

### Approach 2: ML-based extraction (spaCy)

A pre-trained statistical model has learned, from millions of labelled examples, to recognise general entity **types**: PERSON, ORG (organisation), DATE, MONEY, PERCENT, and so on.

- ✅ Generalises far better than regex — it can spot a person's name it has never seen before, in a sentence structure it has never seen before.
- ❌ It only knows *generic* categories. It has no idea that one MONEY entity is a "loan amount" and another is a "penalty fee" — that distinction requires understanding the sentence's meaning, which is outside what this kind of model does.

### Approach 3: LLM-based extraction (Azure OpenAI)

You describe, in plain English, **exactly the fields you want** (a custom schema), and the LLM reads the document and returns structured JSON matching that schema — using its language understanding rather than pattern matching or generic categories.

- ✅ You define the schema, so it can distinguish "loan amount" from "penalty fee" from "borrower name" — all in one call, and it can be repointed at a totally new schema just by changing the prompt, no retraining.
- ❌ Costs money and adds latency per document (a network call to an API), and — critically — **it can occasionally return output that isn't valid JSON, or that "hallucinates" a value that isn't actually in the text.** Production systems must always validate LLM output before trusting it.

### Why compare all three instead of just using the "best" one?

In practice, teams often **combine** these — using cheap regex for simple, highly structured fields (like a fixed-format policy number) and reserving the LLM call for fields that require true language understanding. Seeing all three on the same document teaches you when each one is the right tool, which is exactly the kind of judgment call you'll be asked to make in Module 3 (prompt engineering) and Module 7 (production architecture).

---

## Step 1 — The dataset

`data/loan_agreements.csv` contains 4 synthetic loan agreement excerpts, each with a borrower name, lender name, loan amount, interest rate, tenure, start date, and penalty clause embedded in natural sentences.

---

## Step 2 — Set up Azure OpenAI (one-time, do this before the lab if possible)

If your organisation admin has already provisioned this for the training subscription, skip to **Step 2.6**. Otherwise, follow these steps in full. **Start this at least a few days before the lab session** — Microsoft's access approval isn't always instant.

### 2.1 — Confirm access is approved
Azure OpenAI requires a one-time eligibility approval on your Azure subscription. Check with your Azure admin whether this is already enabled for the subscription used in training. If not, this needs to be requested via the Azure Portal before you can create the resource.

### 2.2 — Create the Azure OpenAI resource
1. Go to the [Azure Portal](https://portal.azure.com) → search **"Azure OpenAI"** in the top search bar → click **Create**.
2. Fill in:
   - **Subscription:** your training subscription
   - **Resource Group:** create a new one if needed, e.g. `rg-genai-training`
   - **Region:** pick one where `gpt-4o-mini` is available — `East US` and `Sweden Central` are safe choices as of this writing (availability changes over time, so check the model availability table in the portal if your chosen region doesn't show the model)
   - **Name:** a globally unique name, e.g. `genai-training-openai-<yourinitials>`
   - **Pricing tier:** Standard S0
3. Click **Review + Create**, then **Create**. This takes 1–2 minutes to deploy.

### 2.3 — Deploy a model
1. Once the resource is created, open it and click **Go to Azure AI Foundry portal** (sometimes labelled **Model deployments** depending on your portal version).
2. Click **Create new deployment** (or **Deploy model**).
3. **Model:** select **`gpt-4o-mini`**. This is fast and cost-effective, and more than accurate enough for structured extraction tasks like this one. Use `gpt-4o` instead only if you specifically want to compare higher-accuracy output.
4. **Deployment name:** give it a name you'll reference in code, e.g. `gpt-4o-mini-deploy`. This name is **not necessarily the same as the model name** — you will use this deployment name, not "gpt-4o-mini", in your API calls.
5. Click **Deploy**. Wait for status to show "Succeeded."

### 2.4 — Retrieve your credentials
1. Go back to your Azure OpenAI resource's main page.
2. In the left-hand menu, click **Keys and Endpoint**.
3. Copy **KEY 1** and the **Endpoint** URL (looks like `https://your-resource-name.openai.azure.com/`).

### 2.5 — Store credentials securely
Create a file named `.env` in your `module1_labs` project folder (**never commit this file to source control, and never paste keys directly into a script**):

```
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini-deploy
AZURE_OPENAI_API_VERSION=2024-10-21
```

### 2.6 — Install the SDK
```bash
pip install openai python-dotenv spacy
python -m spacy download en_core_web_sm
```

---

## Step 3 — Code (in stages, with explanation after each stage)

### Stage 1 — Load the dataset and imports

```python
import os
import re
import json
import pandas as pd
import spacy
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()   # reads the .env file into environment variables

df = pd.read_csv("data/loan_agreements.csv")
print(f"Loaded {len(df)} loan agreement excerpts")
```

**What this does:** `load_dotenv()` reads your `.env` file and makes its values available via `os.getenv(...)` later in the script — this is how we avoid ever hardcoding the Azure key directly in code.

---

### Stage 2 — Approach 1: Rule-based extraction

```python
def rule_based_extract(text):
    amount = re.search(r"INR\s?[\d,]+", text)
    rate = re.search(r"\d+(\.\d+)?%", text)
    tenure = re.search(r"\d+\s?months?", text)
    date = re.search(r"\d{1,2}\s\w+\s\d{4}", text)
    return {
        "amount": amount.group() if amount else None,
        "interest_rate": rate.group() if rate else None,
        "tenure": tenure.group() if tenure else None,
        "date": date.group() if date else None,
    }
```

**Regex pattern breakdown:**
- `r"INR\s?[\d,]+"` — matches the literal text "INR", an optional space (`\s?`), then one or more digits or commas (`[\d,]+`). This catches "INR 850,000" but would **miss** "Rs. 850,000" or "₹850,000" — a different currency notation would require a different pattern.
- `r"\d+(\.\d+)?%"` — matches one or more digits, an optional decimal part, then a literal `%`. Catches "11.5%" and "9%" alike.
- `r"\d+\s?months?"` — matches digits followed by "month" or "months" (the `?` after `s` makes the "s" optional).
- `r"\d{1,2}\s\w+\s\d{4}"` — matches a 1-2 digit day, a word (month name), and a 4-digit year — e.g., "15 March 2025." This would **fail** on a date written as "2025-03-15" or "March 15, 2025."
- `.group() if amount else None` — `re.search` returns `None` if there's no match, and a match object if there is; we can't call `.group()` on `None`, so this conditional guards against a crash.

---

### Stage 3 — Approach 2: ML-based extraction (spaCy)

```python
nlp = spacy.load("en_core_web_sm")

def spacy_extract(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]
```

**What this does:** `nlp(text)` runs the full spaCy pipeline over the text, which includes a pre-trained NER component. `doc.ents` is the list of entities spaCy found; each `ent` has `.text` (the actual matched string) and `.label_` (spaCy's generic category, e.g., `PERSON`, `ORG`, `MONEY`, `DATE`, `PERCENT`). Unlike our regex, spaCy will catch a person's name or organisation it has never explicitly been told about, because it's using learned language patterns, not fixed strings.

---

### Stage 4 — Approach 3: LLM-based extraction (Azure OpenAI)

```python
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

EXTRACTION_PROMPT = """You are an information extraction system for loan agreements.
Extract the following fields as strict JSON with these exact keys:
borrower_name, lender_name, loan_amount, interest_rate, tenure, start_date, penalty_clause.
If a field is not present, use null. Return ONLY the JSON object, no explanation.

Document:
{document}
"""

def llm_extract(text):
    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(document=text)}],
        temperature=0,
    )
    raw_output = response.choices[0].message.content
    try:
        return json.loads(raw_output)
    except json.JSONDecodeError:
        return {"error": "Could not parse JSON", "raw": raw_output}
```

**What this does, in detail:**
- `AzureOpenAI(...)` creates the client using the three values from your `.env` file — note that `model=os.getenv("AZURE_OPENAI_DEPLOYMENT")` in the API call uses your **deployment name** (e.g., `gpt-4o-mini-deploy`), not the underlying model name — this is a common first-time mixup with Azure OpenAI specifically (unlike plain OpenAI, where you'd pass the model name directly).
- **`EXTRACTION_PROMPT`** is a prompt template with a placeholder (`{document}`). Notice it explicitly: (1) defines the exact schema/field names we want, (2) tells the model what to do when a field is missing (`use null`, rather than guessing), and (3) instructs it to return *only* JSON with no extra commentary — all three of these instructions exist specifically to make the output reliably parseable. You'll formalise this kind of prompt design in Module 3.
- **`temperature=0`** tells the model to be as deterministic as possible — for an extraction task, you always want the same input to produce the same output, unlike a creative-writing task where variation is desirable (this connects directly to Module 2's decoding parameters lab).
- **`json.loads(raw_output)`** attempts to parse the model's text response as JSON. LLMs *usually* follow formatting instructions well, but not always — the `try/except` block catches the case where the model adds stray text or produces malformed JSON, returning a clearly-flagged error dictionary instead of letting your script crash. **Never skip this validation step in a real pipeline** — silently trusting LLM output is one of the most common production bugs.

---

### Stage 5 — Run all three approaches on every document and compare

```python
for _, row in df.iterrows():
    print(f"\n{'='*90}\n{row['doc_id']}: {row['text'][:80]}...")

    print("\n-- Rule-based --")
    print(rule_based_extract(row["text"]))

    print("\n-- spaCy ML-based --")
    print(spacy_extract(row["text"]))

    print("\n-- Azure OpenAI LLM-based --")
    print(llm_extract(row["text"]))
```

---

## Expected Output (for LOAN001)

```
==========================================================================================
LOAN001: This agreement is entered into between First Horizon Bank and the borrower...

-- Rule-based --
{'amount': 'INR 850,000', 'interest_rate': '11.5%', 'tenure': '48 months', 'date': '15 March 2025'}

-- spaCy ML-based --
[('First Horizon Bank', 'ORG'), ('Rajesh Kumar Mehta', 'PERSON'), ('850,000', 'MONEY'),
 ('annual', 'DATE'), ('11.5%', 'PERCENT'), ('48 months', 'DATE'), ('15 March 2025', 'DATE')]

-- Azure OpenAI LLM-based --
{'borrower_name': 'Rajesh Kumar Mehta', 'lender_name': 'First Horizon Bank',
 'loan_amount': 'INR 850,000', 'interest_rate': '11.5%', 'tenure': '48 months',
 'start_date': '15 March 2025', 'penalty_clause': '2% per month on overdue instalments'}
```

**What to notice:** only the LLM approach cleanly labels *which* organisation is the lender vs which entity is the borrower, and only it captures the penalty clause as a coherent piece of text — spaCy gives you raw entity types but no relational understanding, and regex gives you values with zero labelling of *who* or *what* they belong to.

---

## 🛠 Common Pitfalls

- **Using the model name instead of the deployment name in the API call:** in Azure OpenAI, `model=` must be your **deployment name** from Step 2.3, not `"gpt-4o-mini"` directly. This is the single most common setup error.
- **Forgetting `temperature=0` for extraction tasks:** leaving the default temperature can produce slightly different phrasing or field values across identical runs, which makes automated testing unreliable.
- **Not validating JSON output:** if you remove the `try/except` block "to simplify the code," a single malformed response will crash your entire batch job partway through — always assume the LLM's output needs to be checked before use.
- **Regex patterns silently returning `None`:** if a field looks empty in your rule-based output, that's not necessarily a code bug — it usually means the document's format didn't match your specific pattern. This *is* the lesson of the exercise, not something to "fix" by loosening the regex until it becomes unreliable.

---

## 🏠 Homework Exercise

1. Add one more loan agreement excerpt to `data/loan_agreements.csv` — write it in a **noticeably different format** from the existing four (e.g., spell out the amount in words, or reverse the order so the lender is mentioned after the borrower).
2. Run all three approaches on your new row.
3. Write 3–4 bullet points answering: which approach broke first, and why? What specifically would you change to fix it?

**Hints:**
- The rule-based approach will very likely fail first — regex patterns are inherently tied to the exact format they were written for.
- spaCy may correctly still tag entity types even in the new format, but check whether it still gets the *labels* right (e.g., does it still say `ORG` for the lender, or does the model get confused by the new sentence structure?).
- For the LLM prompt fix, try adding **one worked example** directly inside `EXTRACTION_PROMPT` showing an input document and its correct JSON output — this technique (few-shot prompting) is covered formally in Module 3, but you can try it here already: models generally follow a demonstrated pattern more reliably than an instruction alone.
