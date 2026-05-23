import os
import json
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
from datetime import date
from dotenv import load_dotenv

load_dotenv()


client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ── Schema ────────────────────────────────────────────────────────────────────
class PolicySummary(BaseModel):
    policy_number:  str   = Field(..., description="Policy ID string")
    holder_name:    str   = Field(..., min_length=2)
    coverage_type:  Literal["bronze", "silver", "gold", "platinum"]
    annual_premium: float = Field(..., ge=100, le=100_000)
    deductible:     float = Field(..., ge=0, le=10_000)
    is_active:      bool
    renewal_date:   str   = Field(..., description="YYYY-MM-DD")

    @field_validator("renewal_date")
    @classmethod
    def validate_renewal(cls, v):
        date.fromisoformat(v)
        return v

# ── Validator with retry ──────────────────────────────────────────────────────
SCHEMA_PROMPT = """Extract a policy summary from the text below.
Return ONLY valid JSON — no markdown, no explanation:

{{
  "policy_number":  "string",
  "holder_name":    "string",
  "coverage_type":  "bronze|silver|gold|platinum",
  "annual_premium": 0.00,
  "deductible":     0.00,
  "is_active":      true,
  "renewal_date":   "YYYY-MM-DD"
}}

Text:
{policy_text}"""

FIX_PROMPT = """Validation error: {error}
Fix the JSON and return it only — no markdown, no explanation.
Previous: {previous}"""

def extract_policy_summary(policy_text: str, max_retries: int = 2) -> dict:
    messages = [
        {"role": "system", "content": "You extract structured insurance policy data. Return only valid JSON."},
        {"role": "user",   "content": SCHEMA_PROMPT.format(policy_text=policy_text)},
    ]
    last_raw = ""
    for attempt in range(1, max_retries + 2):
        resp = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            max_tokens=400,
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        last_raw = raw
        try:
            data = json.loads(raw)
            validated = PolicySummary(**data)
            print(f"  Validated on attempt {attempt}")
            return {"status": "ok", "reask_count": attempt - 1, "data": validated.model_dump()}
        except Exception as e:
            print(f"  Attempt {attempt} failed: {e}")
            if attempt <= max_retries:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": FIX_PROMPT.format(
                    error=str(e), previous=raw
                )})
    return {"status": "failed", "error": "Max retries exceeded", "raw": last_raw[:300]}

# ── Test data ─────────────────────────────────────────────────────────────────
POLICIES = [
    """Policy POL-2024-55321 for Alice Wong. Gold tier coverage.
    Annual premium $2,400. Deductible $1,000.
    Active policy. Renewal due 2025-08-31.""",

    """Silver plan policy number INS-2024-00987 held by James Okafor.
    Premium is $1,200 per year, deductible $500.
    Policy is currently active, renews on 2025-03-15.""",

    """Platinum policy PLT-2024-33210 for Emily Zhao.
    Annual premium: $8,500. Deductible: $250.
    Status: Active. Renewal date: 2025-12-01.""",
]

if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 3: POLICY SUMMARY EXTRACTOR WITH SCHEMA VALIDATION")
    print("Using Pydantic + LLM retry (replaces Guardrails Guard)")
    print("=" * 60)
    for policy_text in POLICIES:
        print(f"\nInput: {policy_text.strip()[:90]}...")
        result = extract_policy_summary(policy_text)
        print(f"Output:\n{json.dumps(result, indent=2)}")
        print("-" * 60)
