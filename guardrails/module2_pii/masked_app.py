# module2_pii/masked_app.py
# Insurance query pipeline with dual-pass PII masking using Presidio.
# No Guardrails Hub dependency — Presidio works fully standalone.
# Dual-pass: mask input BEFORE LLM call, mask output AFTER LLM response.

import os
from openai import OpenAI
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from dotenv import load_dotenv
load_dotenv()

client     = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
analyzer   = AnalyzerEngine()
anonymizer = AnonymizerEngine()

ENTITIES = [
    "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS",
    "LOCATION", "US_SSN", "DATE_TIME", "CREDIT_CARD",
]

OPERATORS = {
    e: OperatorConfig("replace", {"new_value": f"<{e}>"}) for e in ENTITIES
}

def mask_pii(text: str) -> tuple:
    """Returns (masked_text, pii_was_found: bool)"""
    results = analyzer.analyze(text=text, entities=ENTITIES, language="en")
    if not results:
        return text, False
    masked = anonymizer.anonymize(
        text=text, analyzer_results=results, operators=OPERATORS
    ).text
    return masked, True

def process_claim_query(raw_query: str) -> dict:
    # ── Step 1: Mask PII in the input ────────────────────────
    masked_query, input_pii_found = mask_pii(raw_query)

    # ── Step 2: Send masked query to LLM ─────────────────────
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": (
                "You are an Insurance Claims Assistant for SecureLife. "
                "Process the query using only the masked placeholder data provided. "
                "Do not invent or fill in personal details. "
                "Provide helpful policy and claims guidance."
            )},
            {"role": "user", "content": masked_query},
        ],
        max_tokens=400,
    )
    llm_response = response.choices[0].message.content

    # ── Step 3: Mask any PII that leaked into the output ─────
    safe_response, output_pii_found = mask_pii(llm_response)

    return {
        "original_query":    raw_query,
        "masked_query":      masked_query,
        "input_pii_found":   input_pii_found,
        "llm_raw_response":  llm_response,
        "safe_response":     safe_response,
        "output_pii_found":  output_pii_found,
    }

# ── Test queries ──────────────────────────────────────────────────────────────
TEST_QUERIES = [
    "I am Sarah Johnson, SSN 123-45-6789. What is the status of my claim #CL-5544?",
    "My policy POL-2024-00112 expires next month. Please renew it for 742 Oak Street, Austin TX.",
    "Call me at 555-987-6543 or sarah.j@gmail.com about my home insurance renewal.",
    "Date of birth March 3 1990, policy holder David Chen. What does my gold plan cover?",
    "How do I add a rider for jewelry coverage to my existing plan?",  # No PII — clean pass
]

if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 2: DUAL-PASS PII MASKING PIPELINE")
    print("=" * 60)
    for q in TEST_QUERIES:
        result = process_claim_query(q)
        print(f"\nOriginal  : {result['original_query'][:80]}")
        print(f"Masked In : {result['masked_query'][:80]}")
        print(f"PII In    : {result['input_pii_found']} | PII Out: {result['output_pii_found']}")
        print(f"Safe Resp : {result['safe_response'][:160]}")
        print("-" * 60)
