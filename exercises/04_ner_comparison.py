"""
Exercise 4 — Named Entity Recognition: Rule-based vs ML-based vs LLM-based
Module 1: NLP Fundamentals (Revision)

Goal: Run rule-based (regex), ML-based (spaCy), and LLM-based (Azure OpenAI)
NER on loan agreement excerpts. Compare extraction quality and understand the
accuracy / latency / cost trade-offs between the three approaches.

Run from the project root: python exercises/04_ner_comparison.py

------------------------------------------------------------------------------
AZURE OPENAI SETUP (required for the LLM-based part; rule-based and spaCy
parts run without it)
------------------------------------------------------------------------------
1. Confirm Azure OpenAI access is approved on your subscription.
2. Azure Portal -> search "Azure OpenAI" -> Create.
   - Resource Group: e.g. rg-genai-training
   - Region: one where gpt-4o-mini is available (e.g. East US, Sweden Central)
   - Name: e.g. genai-training-openai-<yourinitials>
   - Pricing tier: Standard S0
3. Open the resource -> Go to Azure AI Foundry portal -> Create new deployment
   - Model: gpt-4o-mini
   - Deployment name: e.g. gpt-4o-mini-deploy  (you'll reference THIS name, not
     the model name, in your .env file below)
4. Resource -> Keys and Endpoint -> copy KEY 1 and the Endpoint URL.
5. In the project root: cp .env.example .env, then fill in:
     AZURE_OPENAI_API_KEY=...
     AZURE_OPENAI_ENDPOINT=...
     AZURE_OPENAI_DEPLOYMENT=...
     AZURE_OPENAI_API_VERSION=2024-10-21

Full concept explanation, line-by-line walkthrough, expected output, and homework
are in 04_NER_Comparison.md
------------------------------------------------------------------------------
"""

import os
import re
import json
import pandas as pd
import spacy
from dotenv import load_dotenv

load_dotenv()


def load_data(path="data/loan_agreements.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} loan agreement excerpts")
    return df


# =========================================================
# APPROACH 1: Rule-based NER (regex)
# =========================================================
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


# =========================================================
# APPROACH 2: ML-based NER (spaCy)
# =========================================================
def load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        raise SystemExit(
            "spaCy model 'en_core_web_sm' not found.\n"
            "Run: python -m spacy download en_core_web_sm"
        )


def spacy_extract(nlp, text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


# =========================================================
# APPROACH 3: LLM-based NER (Azure OpenAI)
# =========================================================
EXTRACTION_PROMPT = """You are an information extraction system for loan agreements.
Extract the following fields as strict JSON with these exact keys:
borrower_name, lender_name, loan_amount, interest_rate, tenure, start_date, penalty_clause.
If a field is not present, use null. Return ONLY the JSON object, no explanation.

Document:
{document}
"""


def get_azure_client():
    """Returns an AzureOpenAI client, or None (with a warning) if credentials
    are not configured yet — lets the rest of the script still run."""
    required = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_API_VERSION",
    ]
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        print(
            f"\n[WARNING] Azure OpenAI not configured — missing: {', '.join(missing)}\n"
            "Skipping LLM-based extraction. See the setup instructions at the top "
            "of this file, or copy .env.example to .env and fill it in.\n"
        )
        return None

    from openai import AzureOpenAI

    return AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )


def llm_extract(client, text):
    if client is None:
        return {"skipped": "Azure OpenAI not configured"}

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


def main():
    df = load_data()
    nlp = load_spacy_model()
    azure_client = get_azure_client()

    for _, row in df.iterrows():
        print(f"\n{'=' * 90}\n{row['doc_id']}: {row['text'][:80]}...")

        print("\n-- Rule-based --")
        print(rule_based_extract(row["text"]))

        print("\n-- spaCy ML-based --")
        print(spacy_extract(nlp, row["text"]))

        print("\n-- Azure OpenAI LLM-based --")
        print(llm_extract(azure_client, row["text"]))


if __name__ == "__main__":
    main()
