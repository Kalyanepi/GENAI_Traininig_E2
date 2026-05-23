# module2_swarm/agents.py

from swarm import Agent

# Forward declarations
rule_screening_agent = None
ml_scoring_agent = None
fraud_decision_agent = None


# Handoff Functions
def transfer_to_rule_screening():
    return rule_screening_agent


def transfer_to_ml_scoring():
    return ml_scoring_agent


def transfer_to_decision():
    return fraud_decision_agent


# Agent 1
transaction_receiver = Agent(
    name="Transaction Receiver",
    instructions=(
        "Parse the raw transaction and extract: amount, currency, merchant,"
        " country, timestamp, card_type, user_id. "
        "Then hand off to the rule_screening_agent."
    ),
    functions=[transfer_to_rule_screening],
)

# Agent 2
rule_screening_agent = Agent(
    name="Rule Screening Agent",
    instructions=(
        "Apply fraud rules: RULE 1: Amount > $5000 = HIGH_RISK. "
        "RULE 2: Country not in [US,UK,CA,AU,IN] = SUSPICIOUS. "
        "RULE 3: Timestamp 01:00-04:00 = UNUSUAL. "
        "RULE 4: >3 txns in 10 mins = VELOCITY_BREACH. "
        "Produce a rules_report dict. Hand off to ml_scoring_agent."
    ),
    functions=[transfer_to_ml_scoring],
)

# Agent 3
ml_scoring_agent = Agent(
    name="ML Risk Scorer",
    instructions=(
        "Simulate an ML fraud model. From the rules_report produce a "
        "fraud_score 0-100. HIGH_RISK adds ~20 pts, SUSPICIOUS ~15, "
        "UNUSUAL ~10, VELOCITY_BREACH ~25. Add noise +-10. "
        "Give score + confidence (low/medium/high). "
        "Hand off to fraud_decision_agent."
    ),
    functions=[transfer_to_decision],
)

# Agent 4
fraud_decision_agent = Agent(
    name="Fraud Decision Agent",
    instructions=(
        "Issue a final verdict based on fraud_score:\n"
        "0-30: APPROVE — Low risk, allow transaction.\n"
        "31-60: FLAG — Medium risk, require 2FA.\n"
        "61-100: BLOCK — High risk, decline and alert customer.\n"
        "Output JSON: {verdict, fraud_score, reason, recommended_action}"
    ),
    functions=[],
)