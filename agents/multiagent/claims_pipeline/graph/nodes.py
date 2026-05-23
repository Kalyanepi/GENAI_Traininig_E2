from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import ClaimState
from config import MODEL_NAME

import json
import re


llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=0
)


# =========================================================
# Node 1: Triage
# =========================================================
def triage_node(state: ClaimState) -> dict:
    """
    Extract structured claim data from raw text.
    """

    print("[TRIAGE NODE] Processing raw claim...")

    messages = [
        SystemMessage(
            content=(
                "You are a claims triage specialist. "
                "Extract information from the claim and respond ONLY "
                "with valid JSON containing keys:\n"
                "- claim_id\n"
                "- claimant_name\n"
                "- amount_requested (float)\n"
                "- incident_type\n\n"
                "Generate a random claim_id like CLM-XXXX "
                "if not present."
            )
        ),
        HumanMessage(
            content=state["raw_claim"]
        )
    ]

    response = llm.invoke(messages)

    content = response.content.strip()

    # Remove markdown code fences if present
    content = re.sub(
        r"^```json|```$",
        "",
        content,
        flags=re.MULTILINE
    ).strip()

    data = json.loads(content)

    return {
        "claim_id": data.get("claim_id", "CLM-0000"),
        "claimant_name": data.get("claimant_name", "Unknown"),
        "amount_requested": float(
            data.get("amount_requested", 0)
        ),
        "incident_type": data.get(
            "incident_type",
            "Unknown"
        ),
        "triage_complete": True,
    }


# =========================================================
# Node 2: Risk Assessment
# =========================================================
def assessment_node(state: ClaimState) -> dict:
    """
    Assess fraud risk and generate recommendation.
    """

    print(
        f"[ASSESSMENT NODE] Evaluating claim "
        f"{state['claim_id']}..."
    )

    prompt = f"""
Claim ID: {state['claim_id']}
Claimant: {state['claimant_name']}
Amount: ${state['amount_requested']:,.2f}
Incident Type: {state['incident_type']}

Assess this claim for fraud risk.

Respond ONLY with JSON containing:

{{
    "risk_score": 0.0-1.0,
    "risk_flags": ["list", "of", "flags"],
    "recommendation": "APPROVE" or "REVIEW" or "REJECT",
    "assessment_notes": "brief explanation"
}}
"""

    messages = [
        SystemMessage(
            content=(
                "You are a fraud risk analyst. "
                "Return only JSON."
            )
        ),
        HumanMessage(content=prompt)
    ]

    response = llm.invoke(messages)

    content = response.content.strip()

    # Remove markdown code fences if present
    content = re.sub(
        r"^```json|```$",
        "",
        content,
        flags=re.MULTILINE
    ).strip()

    data = json.loads(content)

    return {
        "risk_score": float(
            data.get("risk_score", 0.5)
        ),
        "risk_flags": data.get(
            "risk_flags",
            []
        ),
        "recommendation": data.get(
            "recommendation",
            "REVIEW"
        ),
        "assessment_notes": data.get(
            "assessment_notes",
            ""
        ),
        "assessment_done": True,
    }