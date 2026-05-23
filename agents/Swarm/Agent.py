# module2_swarm/Agents.py

from swarm import Agent

# Forward declarations
Security_Triage_Agent = None
Threat_Intelligence_Agent = None
Malware_Analysis_Agent = None
Log_Analysis_Agent = None
Incident_Commander_Agent = None


# Handoff Functions
def transfer_to_rule_screening():
    return Security_Triage_Agent

def transfer_to_ml_scoring():
    return Threat_Intelligence_Agent

def transfer_to_decision():
    return Malware_Analysis_Agent

def transfer_to_decision():
    return Log_Analysis_Agent

def transfer_to_decision():
    return Incident_Commander_Agent

# Agent 1
Security_Triage_Agent = Agent(
    name="Security_Triage_Agent",
    instructions=(
        "Receive calls and extract: alert_id,ip,failed_logins,country,"
        "db_access,downloaded_file"
        "Then hand off to the Threat_Intelligence_Agent."
    ),
    functions=[Threat_Intelligence_Agent],
)

# Agent 2
Threat_Intelligence_Agent = Agent(
    name="Threat_Intelligence_Agent",
    instructions=(
        "Apply Threat rules: RULE 1: downloaded_file = *.exe"
        "RULE 2: Country not in [US,UK,CA,AU,IN] = SUSPICIOUS. "
        "RULE 3: Timestamp 01:00-04:00 = UNUSUAL. "
        "RULE 4: >3 txns in 10 mins = VELOCITY_BREACH. "
        "Produce a rules_report dict. Hand off to Malware_Analysis_Agent."
    ),
    functions=[Malware_Analysis_Agent],
)

# Agent 3
Malware_Analysis_Agent = Agent(
    name="Malware_Analysis_Agent",
    instructions=(
        "Simulate an ML thread model. From the rules_report produce a "
        "thread_score 0-100. HIGH_RISK adds ~20 pts, SUSPICIOUS ~15, "
        "UNUSUAL ~10, VELOCITY_BREACH ~25. Add noise +-10. "
        "Give score + confidence (low/medium/high). "
        "Hand off to Log_Analysis_Agent."
    ),
    functions=[Log_Analysis_Agent],
)

# Agent 4
Log_Analysis_Agent = Agent(
    name="Log_Analysis_Agent",
    instructions=(
        "Simulate an ML thread model. From the rules_report produce a "
        "fraud_score 0-100. HIGH_RISK adds ~20 pts, SUSPICIOUS ~15, "
        "UNUSUAL ~10, VELOCITY_BREACH ~25. Add noise +-10. "
        "Give score + confidence (low/medium/high). "
        "Hand off to Incident_Commander_Agent."
    ),
    functions=[Incident_Commander_Agent],
)

# Agent 6
Incident_Commander_Agent = Agent(
    name="Incident_Commander_Agent",
    instructions=(
        "Issue a final verdict based on fraud_score:\n"
        "0-30: APPROVE — Low risk, allow transaction.\n"
        "31-60: FLAG — Medium risk, require 2FA.\n"
        "61-100: BLOCK — High risk, decline and alert customer.\n"
        "Output JSON: {verdict, reason, recommended_action}"
    ),
    functions=[],
)