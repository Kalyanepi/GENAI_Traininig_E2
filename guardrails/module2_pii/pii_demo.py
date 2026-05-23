# module2_pii/pii_demo.py
# Demonstrates Presidio PII detection and anonymization
# No Guardrails Hub dependency — Presidio works standalone

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

analyzer   = AnalyzerEngine()
anonymizer = AnonymizerEngine()

# Sample insurance customer record with multiple PII types
SAMPLE_TEXT = """
Customer    : John Martinez
SSN         : 456-78-9012
Date of Birth: March 14, 1985
Policy Number: POL-2024-78923
Phone       : (555) 234-5678
Email       : john.martinez@email.com
Address     : 742 Evergreen Terrace, Springfield, IL 62701
Claim Amount: $14,500 for vehicle damage on Jan 5, 2024
"""

ENTITIES = [
    "PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS",
    "LOCATION", "US_SSN", "DATE_TIME", "CREDIT_CARD",
]

OPERATORS = {
    "PERSON":        OperatorConfig("replace", {"new_value": "<PERSON>"}),
    "PHONE_NUMBER":  OperatorConfig("replace", {"new_value": "<PHONE>"}),
    "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<EMAIL>"}),
    "US_SSN":        OperatorConfig("replace", {"new_value": "<SSN>"}),
    "LOCATION":      OperatorConfig("replace", {"new_value": "<ADDRESS>"}),
    "DATE_TIME":     OperatorConfig("replace", {"new_value": "<DATE>"}),
    "CREDIT_CARD":   OperatorConfig("replace", {"new_value": "<CREDIT_CARD>"}),
}

def analyze_pii(text: str):
    return analyzer.analyze(text=text, entities=ENTITIES, language="en")

def anonymize_text(text: str, results) -> str:
    return anonymizer.anonymize(
        text=text, analyzer_results=results, operators=OPERATORS
    ).text

def hash_text(text: str, results) -> str:
    """Alternative: hash PII for audit trail instead of replacing"""
    hash_operators = {
        e: OperatorConfig("hash", {"hash_type": "sha256"}) for e in ENTITIES
    }
    return anonymizer.anonymize(
        text=text, analyzer_results=results, operators=hash_operators
    ).text

if __name__ == "__main__":
    print("=" * 60)
    print("PRESIDIO PII DETECTION & ANONYMIZATION DEMO")
    print("=" * 60)

    print("\n--- ORIGINAL TEXT ---")
    print(SAMPLE_TEXT)

    results = analyze_pii(SAMPLE_TEXT)

    print("--- DETECTED ENTITIES ---")
    for r in sorted(results, key=lambda x: x.start):
        snippet = SAMPLE_TEXT[r.start:r.end].strip()
        print(f"  {r.entity_type:<20s} score={r.score:.2f}  "
              f"chars[{r.start}:{r.end}]  value='{snippet}'")

    print("\n--- ANONYMIZED TEXT (replace) ---")
    print(anonymize_text(SAMPLE_TEXT, results))

    # Re-analyze for hash demo (results are consumed by first call)
    results2 = analyze_pii(SAMPLE_TEXT)
    print("--- HASHED TEXT (audit trail) ---")
    print(hash_text(SAMPLE_TEXT, results2))
