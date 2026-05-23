from tools import BaseTool


CLAIMS_DB = {
    "CLM-2024-001": {
        "id": "CLM-2024-001",
        "holder": "Aarav Shah",
        "type": "AUTO",
        "status": "IN_REVIEW",
        "amount": 18500,
        "filed": "2024-01-15",
        "description": "Rear-end collision on NH-48",
        "adjuster": "Priya M.",
    },

    "CLM-2024-002": {
        "id": "CLM-2024-002",
        "holder": "Meena Iyer",
        "type": "HEALTH",
        "status": "APPROVED",
        "amount": 42000,
        "filed": "2024-02-03",
        "description": "Appendectomy surgery",
        "adjuster": "Rohit K.",
    },
}


class ClaimsAPITool(BaseTool):

    @property
    def name(self) -> str:
        return "get_claim_by_id"

    @property
    def schema(self):

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "Get claim by ID",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "claim_id": {
                            "type": "string"
                        }
                    },
                    "required": ["claim_id"],
                },
            },
        }

    def run(self, claim_id: str):

        claim_id = claim_id.strip().upper()

        if claim_id in CLAIMS_DB:

            return {
                "found": True,
                "claim": CLAIMS_DB[claim_id],
            }

        return {
            "found": False,
            "error": f"No claim found with ID: {claim_id}",
        }