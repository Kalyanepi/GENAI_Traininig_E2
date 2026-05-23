from typing import TypedDict, Optional, List


class ClaimState(TypedDict):

    # Input fields
    raw_claim: str

    # Triage node output
    claim_id: Optional[str]
    claimant_name: Optional[str]
    amount_requested: Optional[float]
    incident_type: Optional[str]
    triage_complete: bool

    # Assessment node output
    risk_score: Optional[float]
    risk_flags: Optional[List[str]]
    recommendation: Optional[str]
    assessment_notes: Optional[str]
    assessment_done: bool