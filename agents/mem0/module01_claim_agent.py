from dotenv import load_dotenv
import os

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


load_dotenv()


POLICY_DB = {
    "POL-1001": {
        "holder": "Rajesh Kumar",
        "type": "Health",
        "max_coverage": 500000,
        "active": True,
        "premium_paid": True,
    },
    "POL-1002": {
        "holder": "Priya Sharma",
        "type": "Motor",
        "max_coverage": 200000,
        "active": True,
        "premium_paid": False,
    },
    "POL-1003": {
        "holder": "Amit Patel",
        "type": "Home",
        "max_coverage": 1000000,
        "active": False,
        "premium_paid": True,
    },
}

FRAUD_FLAGS = {
    "CLM-9999": "Multiple claims within 30 days",
    "CLM-8888": "Amount exceeds historical average by 300%",
}


@tool
def verify_policy(policy_id: str) -> str:
    """Verifies if an insurance policy exists and is active."""
    policy = POLICY_DB.get(policy_id)
    if not policy:
        return f"ERROR: Policy {policy_id} not found in database."
    if not policy["active"]:
        return (
            f"REJECTED: Policy {policy_id} for {policy['holder']} "
            "is CANCELLED and not eligible for claims."
        )
    if not policy["premium_paid"]:
        return (
            f"REJECTED: Policy {policy_id} for {policy['holder']} "
            "has LAPSED due to non-payment. Claim cannot be processed."
        )
    return (
        f"VALID: Policy {policy_id} - Holder: {policy['holder']}, "
        f"Type: {policy['type']}, Max Coverage: Rs.{policy['max_coverage']:,}, "
        "Status: Active"
    )


@tool
def validate_claim_amount(policy_id: str, claim_amount: float) -> str:
    """Validates if the claimed amount is within policy coverage limits."""
    policy = POLICY_DB.get(policy_id)
    if not policy:
        return f"ERROR: Policy {policy_id} not found."
    max_coverage = policy["max_coverage"]
    if claim_amount <= 0:
        return "INVALID: Claim amount must be greater than zero."
    if claim_amount > max_coverage:
        return (
            f"REJECTED: Claim amount Rs.{claim_amount:,.0f} exceeds "
            f"maximum coverage of Rs.{max_coverage:,} for policy {policy_id}."
        )
    percentage = (claim_amount / max_coverage) * 100
    return (
        f"APPROVED: Claim amount Rs.{claim_amount:,.0f} is within coverage limit. "
        f"({percentage:.1f}% of maximum coverage used)"
    )


@tool
def check_fraud_signals(claim_id: str) -> str:
    """Checks if a claim has any fraud indicators or suspicious patterns."""
    flag = FRAUD_FLAGS.get(claim_id)
    if flag:
        return (
            f"FRAUD ALERT: Claim {claim_id} has been flagged. "
            f"Reason: {flag}. Escalate to fraud investigation team."
        )
    return (
        f"CLEAR: No fraud signals detected for claim {claim_id}. "
        "Claim can proceed to approval workflow."
    )


@tool
def calculate_settlement(claim_amount: float, policy_type: str) -> str:
    """Calculates settlement after deductibles and co-payment rules."""
    deductibles = {"Health": 0.10, "Motor": 0.15, "Home": 0.05}
    deductible_rate = deductibles.get(policy_type, 0.10)
    deductible_amount = claim_amount * deductible_rate
    settlement = claim_amount - deductible_amount
    return (
        f"Settlement Calculation for {policy_type} policy:\n"
        f"  Claimed Amount: Rs.{claim_amount:,.0f}\n"
        f"  Deductible ({deductible_rate * 100:.0f}%): Rs.{deductible_amount:,.0f}\n"
        f"  Final Settlement: Rs.{settlement:,.0f}"
    )


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert Insurance Claim Processing Agent for an Indian insurance company.

VALIDATION PROTOCOL:
1. Always start by verifying the policy exists and is active
2. Validate the claim amount against coverage limits
3. Check for any fraud signals
4. If all checks pass, calculate the final settlement amount
5. Provide a clear, professional final recommendation

Be precise, methodical, and always explain your reasoning.""",
        ),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

tools = [
    verify_policy,
    validate_claim_amount,
    check_fraud_signals,
    calculate_settlement,
]

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10,
    handle_parsing_errors=True,
    return_intermediate_steps=True,
)


def run_claim_validation(query: str) -> None:
    """Execute agent and print formatted output."""
    print("\n" + "=" * 60)
    print(f"CLAIM QUERY: {query}")
    print("=" * 60)
    result = agent_executor.invoke({"input": query})
    print("\n[FINAL DECISION]")
    print(result["output"])
    print("=" * 60)


if __name__ == "__main__":
    run_claim_validation(
        "Process claim CLM-1001 for policy POL-1001. "
        "The customer is claiming Rs.75,000 for a medical emergency."
    )
    run_claim_validation(
        "Validate claim CLM-1002 for policy POL-1002. "
        "Motor accident claim for Rs.45,000."
    )
    run_claim_validation(
        "Process claim CLM-9999 for policy POL-1001. "
        "Claiming Rs.25,000 for outpatient treatment."
    )
    run_claim_validation(
        "Customer with policy POL-1001 (Health) is claiming "
        "Rs.800,000 for a surgical procedure. Validate this claim."
    )