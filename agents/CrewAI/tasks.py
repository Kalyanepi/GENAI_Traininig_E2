from crewai import Task
from agents import intake_agent, validation_agent, approval_agent

# ==============================
# Task 1: Intake
# ==============================

intake_task = Task(
    description=(
        "Process the following raw claim submitted by the customer:\n"
        "{claim_input}\n\n"
        "Extract: claimant_name, policy_number, incident_date, "
        "incident_type, claimed_amount, description, "
        "supporting_documents_provided."
    ),
    expected_output=(
        "A valid JSON object with all extracted fields. "
        "Mark missing fields as null."
    ),
    agent=intake_agent,
)

# ==============================
# Task 2: Validation
# ==============================

validation_task = Task(
    description=(
        "Validate the structured claim JSON.\n"
        "Rules:\n"
        "1. claimed_amount <= 50000\n"
        "2. incident_date within last 90 days\n"
        "3. supporting_documents_provided == True\n"
        "4. Detect fraud indicators."
    ),
    expected_output=(
        "Validation report JSON with:\n"
        "is_valid, failed_rules, fraud_risk_score, notes"
    ),
    agent=validation_agent,
    context=[intake_task],
)

# ==============================
# Task 3: Approval
# ==============================

approval_task = Task(
    description=(
        "Review validation report and issue final decision.\n"
        "Approve if valid and fraud score < 4.\n"
        "Pending if fraud score 4-6.\n"
        "Reject otherwise."
    ),
    expected_output=(
        "Decision JSON:\n"
        "{decision, reason, next_steps}"
    ),
    agent=approval_agent,
    context=[validation_task],
)