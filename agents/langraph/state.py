from typing import TypedDict, Optional, List


class ClaimAppealState(TypedDict):
    """
    Shared state passed between all graph nodes.
    """

    # INPUT DATA
    claim_id: str
    claim_summary: str
    policy_details: str

    # WORKING DATA
    draft_letter: Optional[str]
    validation_result: Optional[str]
    is_approved: Optional[bool]

    revision_count: int
    max_revisions: int

    # OUTPUT
    final_letter: Optional[str]

    # Store all versions of drafts
    revision_history: List[str]