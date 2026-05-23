# mcpserver_handon.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

app = FastAPI()

# -------------------------------
# Tool Definitions
# -------------------------------
class ToolRequest(BaseModel):
    name: str
    params: Dict[str, Any]

class ToolResponse(BaseModel):
    name: str
    result: Dict[str, Any]

# Insurance Tools
def policy_coverage_tool(params):
    policy_id = params.get("policy_id")
    return {"coverage": f"Policy {policy_id} covers health, accident, and theft."}

def premium_calculator_tool(params):
    age = params.get("age")
    coverage_amount = params.get("coverage_amount")
    premium = (coverage_amount * 0.02) + (age * 1.5)
    return {"premium": premium}

def fraud_risk_assessment_tool(params):
    claim_amount = params.get("claim_amount")
    history = params.get("history", "clean")
    risk = "High" if claim_amount > 50000 or history == "suspicious" else "Low"
    return {"fraud_risk": risk}

TOOLS = {
    "PolicyCoverageTool": policy_coverage_tool,
    "PremiumCalculatorTool": premium_calculator_tool,
    "FraudRiskAssessmentTool": fraud_risk_assessment_tool,
}

# -------------------------------
# API Endpoints
# -------------------------------
@app.get("/tools/list")
def list_tools():
    return {"tools": list(TOOLS.keys())}

@app.post("/tools/call")
def call_tool(request: ToolRequest):
    tool = TOOLS.get(request.name)
    if not tool:
        raise HTTPException(status_code=404, detail="Tool not found")
    result = tool(request.params)
    return ToolResponse(name=request.name, result=result)
