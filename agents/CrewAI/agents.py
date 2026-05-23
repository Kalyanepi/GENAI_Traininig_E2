import os
from dotenv import load_dotenv
from crewai import Agent

load_dotenv()

# ==============================
# Agent 1: Claims Intake
# ==============================

intake_agent = Agent(
    role="Claims Intake Specialist",
    goal=(
        "Receive a raw insurance claim description and extract all relevant "
        "fields into a structured JSON format."
    ),
    backstory=(
        "You are an experienced insurance intake officer with 10 years at "
        "a major insurer. You are meticulous about capturing every claim detail."
    ),
    verbose=True,
    allow_delegation=False,
)

# ==============================
# Agent 2: Claims Validation
# ==============================

validation_agent = Agent(
    role="Claims Validation Analyst",
    goal=(
        "Review the structured claim JSON and validate it against policy rules. "
        "Flag missing fields, coverage limit breaches, and fraud indicators."
    ),
    backstory=(
        "You are a senior claims validator specialised in fraud detection and "
        "policy compliance. You follow ISO 27001 audit trails."
    ),
    verbose=True,
    allow_delegation=False,
)

# ==============================
# Agent 3: Claims Approval
# ==============================

approval_agent = Agent(
    role="Claims Approval Officer",
    goal=(
        "Based on the validation report, issue a final claims decision: "
        "Approved, Pending Review, or Rejected."
    ),
    backstory=(
        "You are a claims director responsible for final authorisation. "
        "You balance customer empathy with business risk management."
    ),
    verbose=True,
    allow_delegation=False,
)