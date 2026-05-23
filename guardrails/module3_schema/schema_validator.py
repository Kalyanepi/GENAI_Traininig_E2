import os
import json
from datetime import date
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ── Schema definitions ────────────────────────────────────────────────────────

class ClaimExtraction(BaseModel):
    claim_id:        str   = Field(..., description="Claim reference ID, format CL-XXXXXX")
    policy_type:     Literal["auto", "home", "health", "life", "commercial"]
    claimant_name:   str   = Field(..., min_length=2, max_length=100)
    claim_amount:    float = Field(..., ge=0, le=5_000_000)
    incident_date:   str   = Field(..., description="ISO format YYYY-MM-DD")
    damage_category: Literal["total_loss", "partial_damage", "theft", "liability", "medical"]
    priority:        Literal["low", "medium", "high", "critical"]
    description:     str   = Field(..., min_length=20, max_length=1000)

    @field_validator("incident_date")
    @classmethod
    def validate_date(cls, v):
        date.fromisoformat(v)   # raises ValueError if malformed
        return v

    @field_validator("claim_id")
    @classmethod
    def validate_claim_id(cls, v):
        if not v.startswith("CL-"):
            raise ValueError("claim_id must start with CL-")
        return v

# ── Extraction with retry ─────────────────────────────────────────────────────

EXTRACTION_PROMPT = """Extract a structured insurance claim record from the text below.
Return ONLY valid JSON matching this exact schema — no markdown, no explanation:

{{
  "claim_id":        "CL-XXXXXX",
  "policy_type":     "auto|home|health|life|commercial",
  "claimant_name":   "Full Name",
  "claim_amount":    0.00,
  "incident_date":   "YYYY-MM-DD",
  "damage_category": "total_loss|partial_damage|theft|liability|medical",
  "priority":        "low|medium|high|critical",
  "description":     "At least 20 characters describing the incident."
}}

Text:
{claim_text}"""

FIX_PROMPT = """The JSON you returned failed validation with this error:
{error}

Return a corrected JSON only — no markdown, no explanation.

Previous attempt:
{previous}"""

def extract_claim(claim_text: str, max_retries: int = 2) -> dict:
    messages = [
        {"role": "system", "content": "You extract structured insurance claim data. Return only valid JSON."},
        {"role": "user",   "content": EXTRACTION_PROMPT.format(claim_text=claim_text)},
    ]
    last_raw = ""
    for attempt in range(1, max_retries + 2):
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            max_tokens=600,
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        last_raw = raw
        try:
            data = json.loads(raw)
            validated = ClaimExtraction(**data)
            print(f"  Validated on attempt {attempt}")
            return validated.model_dump()
        except Exception as e:
            print(f"  Attempt {attempt} failed: {e}")
            if attempt <= max_retries:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": FIX_PROMPT.format(
                    error=str(e), previous=raw
                )})
    return {"error": "Validation failed after retries", "raw": last_raw[:300]}

# ── Test claims ───────────────────────────────────────────────────────────────
SAMPLE_CLAIMS = [
    """Claimant David Chen filed claim CL-204891 for his home insurance.
    A kitchen fire on 2024-03-15 caused partial structural damage.
    Estimated repair cost: $28,750. Marked high priority.""",

    """Auto claim CL-309012 — total vehicle loss after collision on 2024-01-22.
    Policy holder Maria Gonzalez. Claim value $42,000. Critical priority.""",

    """Health claim CL-500312 submitted by Robert Kim.
    Medical expenses of $5,200 incurred on 2024-06-10 due to emergency surgery.
    Priority: medium.""",
]

if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 3: SCHEMA-VALIDATED CLAIM EXTRACTION")
    print("Validation: Pydantic with LLM retry (replaces Guardrails Guard)")
    print("=" * 60)
    for claim_text in SAMPLE_CLAIMS:
        print(f"\nInput: {claim_text.strip()[:90]}...")
        result = extract_claim(claim_text)
        print(f"Output:\n{json.dumps(result, indent=2)}")
        print("-" * 60)
