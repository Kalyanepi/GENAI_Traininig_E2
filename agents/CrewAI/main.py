import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
from crewai import Crew, Process

from agents import (
    intake_agent,
    validation_agent,
    approval_agent
)

from tasks import (
    intake_task,
    validation_task,
    approval_task
)

load_dotenv()

# ==============================
# Sample Claim
# ==============================

SAMPLE_CLAIM = """
Customer Name: John Carter
Policy Number: POL-2024-884321
Date of Incident: 2025-04-10
Type: Vehicle Accident
Claimed Amount: $18,500
Description: My car was hit from the rear at a traffic signal.
Documents Submitted: Yes
"""

# ==============================
# Build Crew
# ==============================

claims_crew = Crew(
    agents=[
        intake_agent,
        validation_agent,
        approval_agent
    ],
    tasks=[
        intake_task,
        validation_task,
        approval_task
    ],
    process=Process.sequential, #heirarchical
    # memory = True,
    verbose=True,
)

# ==============================
# Run Workflow
# ==============================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("INSURANCE CLAIMS WORKFLOW STARTING")
    print("=" * 60 + "\n")

    result = claims_crew.kickoff(
        inputs={
            "claim_input": SAMPLE_CLAIM
        }
    )

    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)

    print(result)