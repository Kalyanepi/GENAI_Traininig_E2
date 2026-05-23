# module2_tool_calling.py

from dotenv import load_dotenv
import os
import json
import random
import time
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

# =============================================================================
# Simulated Credit Bureau API
# =============================================================================
def _call_credit_bureau_api(pan_number: str) -> dict:
    """Simulates an external Credit Bureau REST API call."""
    time.sleep(0.3)  # simulate network latency

    credit_data = {
        "ABCDE1234F": {
            "score": 780,
            "outstanding_loans": 2,
            "dpd": 0,
            "risk": "Low",
        },
        "XYZAB9876K": {
            "score": 620,
            "outstanding_loans": 5,
            "dpd": 45,
            "risk": "High",
        },
        "PQRST5678M": {
            "score": 720,
            "outstanding_loans": 1,
            "dpd": 0,
            "risk": "Medium",
        },
    }

    data = credit_data.get(pan_number.upper())
    if not data:
        return {"error": f"PAN {pan_number} not found in credit bureau"}

    return {
        "pan": pan_number,
        **data,
        "status": "success",
        "bureau": "CIBIL Simulated",
    }


# =============================================================================
# Simulated Hospital Network API
# =============================================================================
def _call_hospital_api(hospital_code: str, patient_id: str) -> dict:
    """Simulates an insurance company's hospital network API."""
    time.sleep(0.2)

    hospitals = {
        "HOSP-001": {
            "name": "Apollo Hospitals",
            "network": "Tier-1",
            "cashless": True,
            "city": "Hyderabad",
        },
        "HOSP-002": {
            "name": "Care Hospitals",
            "network": "Tier-2",
            "cashless": True,
            "city": "Pune",
        },
        "HOSP-003": {
            "name": "Local Clinic",
            "network": None,
            "cashless": False,
            "city": "Nagpur",
        },
    }

    hosp = hospitals.get(hospital_code)
    if not hosp:
        return {"error": f"Hospital {hospital_code} not in network database"}

    return {
        "hospital": hosp,
        "patient_admitted": True,
        "admission_date": "2024-03-15",
        "diagnosis_code": "J18.9",
        "estimated_cost": random.randint(40_000, 150_000),
        "cashless_approved": hosp["cashless"],
    }


# =============================================================================
# Simulated RTO Vehicle Registration API
# =============================================================================
def _call_rto_api(vehicle_number: str) -> dict:
    """Simulates the RTO vehicle registration database API."""
    time.sleep(0.2)

    vehicles = {
        "TS09EF1234": {
            "owner": "Rajesh Kumar",
            "make": "Maruti Suzuki",
            "model": "Swift",
            "year": 2021,
            "rc_valid": True,
            "insurance_valid": True,
        },
        "MH12AB5678": {
            "owner": "Priya Sharma",
            "make": "Honda",
            "model": "City",
            "year": 2019,
            "rc_valid": True,
            "insurance_valid": False,
        },
    }

    v = vehicles.get(vehicle_number.upper())
    if not v:
        return {"error": f"Vehicle {vehicle_number} not found in RTO database"}

    return {
        "vehicle_number": vehicle_number,
        **v,
        "status": "success",
    }


# =============================================================================
# TOOLS
# =============================================================================
@tool
def get_credit_score(pan_number: str) -> str:
    """
    Fetches credit score and financial risk profile from the CIBIL bureau.
    Essential for loan and high-value insurance applications.

    Args:
        pan_number: PAN card number of the applicant (e.g., ABCDE1234F)
    """
    result = _call_credit_bureau_api(pan_number)

    if "error" in result:
        return f"API Error: {result['error']}"

    return (
        f"Credit Report [{result['bureau']}]:\n"
        f" CIBIL Score: {result['score']}/900\n"
        f" Risk Category: {result['risk']}\n"
        f" Active Loans: {result['outstanding_loans']}\n"
        f" Days Past Due: {result['dpd']} days"
    )


@tool
def verify_hospitalisation(hospital_code: str, patient_id: str) -> str:
    """
    Verifies patient hospitalisation details and cashless facility eligibility.
    Use for health insurance claims involving hospitalisation.

    Args:
        hospital_code: Hospital network code (e.g., HOSP-001)
        patient_id: Patient's unique identifier
    """
    result = _call_hospital_api(hospital_code, patient_id)

    if "error" in result:
        return f"Hospital API Error: {result['error']}"

    h = result["hospital"]
    cashless_status = "APPROVED" if result["cashless_approved"] else "NOT AVAILABLE"

    return (
        f"Hospitalisation Verified:\n"
        f" Hospital: {h['name']} ({h['network'] or 'Out-of-Network'})\n"
        f" City: {h['city']}\n"
        f" Cashless Facility: {cashless_status}\n"
        f" Admission Date: {result['admission_date']}\n"
        f" Estimated Cost: Rs.{result['estimated_cost']:,}"
    )


@tool
def lookup_vehicle_registration(vehicle_number: str) -> str:
    """
    Looks up vehicle registration details from the RTO database.
    Required for motor insurance claim validation.

    Args:
        vehicle_number: Vehicle registration number (e.g., TS09EF1234)
    """
    result = _call_rto_api(vehicle_number)

    if "error" in result:
        return f"RTO API Error: {result['error']}"

    rc_status = "✓ VALID" if result["rc_valid"] else "✗ EXPIRED"
    ins_status = "✓ VALID" if result["insurance_valid"] else "✗ EXPIRED"

    return (
        f"RTO Registration Details:\n"
        f" Vehicle: {result['make']} {result['model']} ({result['year']})\n"
        f" Registered Owner: {result['owner']}\n"
        f" RC Status: {rc_status}\n"
        f" Current Insurance: {ins_status}"
    )


# =============================================================================
# LLM + AGENT SETUP
# =============================================================================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an Insurance Processing Assistant with access to external data APIs.
Use the available tools to gather required information before making decisions.
Always call relevant tools before giving a final answer.
- For motor claims, check vehicle registration.
- For health claims, verify hospitalisation.
- For financial risk assessment, check credit score.
""",
        ),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

tools = [
    get_credit_score,
    verify_hospitalisation,
    lookup_vehicle_registration,
]

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=8,
)

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    # Test 1: Health insurance claim
    print("\n--- TEST 1: Health Claim ---")
    result = agent_executor.invoke(
        {
            "input": (
                "Verify health claim for patient PT-5001 admitted at HOSP-001. "
                "Also check credit risk for PAN ABCDE1234F. "
                "Summarise all findings."
            )
        }
    )
    print("RESULT:", result["output"])

    # Test 2: Motor insurance claim
    print("\n--- TEST 2: Motor Claim ---")
    result = agent_executor.invoke(
        {
            "input": (
                "Process motor claim for vehicle TS09EF1234. "
                "Check all documents and advise if claim can proceed."
            )
        }
    )
    print("RESULT:", result["output"])