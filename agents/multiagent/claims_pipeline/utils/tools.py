from langchain_core.tools import tool
import random


@tool
def extract_claim_fields(raw_text: str) -> dict:
    """Extract structured fields from raw claim text."""

    # Simulated extraction (replace with real NLP in production)
    return {
        'claim_id': f'CLM-{random.randint(1000,9999)}',
        'claimant': 'John Doe',
        'amount_requested': 15000.0,
        'incident_type': 'Vehicle Collision',
        'incident_date': '2024-11-15',
        'policy_number': f'POL-{random.randint(100000,999999)}'
    }


@tool
def check_fraud_indicators(claim_id: str, amount: float) -> dict:
    """Run rule-based fraud indicator checks on a claim."""

    risk_score = round(
        min(1.0, amount / 50000 + random.uniform(0, 0.3)),
        2
    )

    flags = []

    if amount > 20000:
        flags.append('HIGH_AMOUNT')

    if risk_score > 0.7:
        flags.append('SUSPICIOUS_PATTERN')

    return {
        'claim_id': claim_id,
        'risk_score': risk_score,
        'flags': flags,
        'recommendation': 'REVIEW' if risk_score > 0.5 else 'APPROVE'
    }


@tool
def calculate_settlement(amount_requested: float, risk_score: float) -> dict:
    """Calculate settlement amount based on request and fraud risk."""

    deduction_pct = min(0.5, risk_score * 0.4)

    settlement = round(
        amount_requested * (1 - deduction_pct),
        2
    )

    return {
        'amount_requested': amount_requested,
        'deduction_percent': round(deduction_pct * 100, 1),
        'settlement_amount': settlement,
        'status': 'APPROVED' if risk_score < 0.7 else 'PENDING_REVIEW'
    }