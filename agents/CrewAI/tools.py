# tools.py

from crewai.tools import tool

@tool("Policy Verification Tool")
def verify_policy(policy_number: str) -> str:
    """
    Checks whether a policy exists and is active.
    """
    fake_db = {
        "POL-2024-884321": {
            "status": "ACTIVE",
            "holder": "John Carter",
            "coverage_limit": 50000
        }
    }

    policy = fake_db.get(policy_number)

    if not policy:
        return "Policy not found."

    return (
        f"Policy status: {policy['status']}, "
        f"Coverage limit: {policy['coverage_limit']}"
    )