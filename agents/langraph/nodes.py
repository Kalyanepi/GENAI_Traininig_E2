import json
import re

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# Create LLM
llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0.3
)

# =========================================================
# NODE 1 — PLANNER
# =========================================================

def planner_node(state: dict) -> dict:

    count = state.get("revision_count", 0)
    feedback = state.get("validation_result", "")

    # FIRST DRAFT
    if count == 0:

        prompt = f"""
        Write a professional insurance appeal letter.

        Claim ID:
        {state['claim_id']}

        Claim Summary:
        {state['claim_summary']}

        Policy Details:
        {state['policy_details']}

        Include:
        - claimant introduction
        - clear facts
        - policy clauses
        - professional tone
        - request for reconsideration

        Word count: 200-400 words.
        """

    # REVISION MODE
    else:

        prompt = f"""
        Revise the following insurance appeal letter.

        CURRENT DRAFT:
        {state['draft_letter']}

        VALIDATOR FEEDBACK:
        {feedback}

        Fix every issue.
        Maintain formal professional tone.
        """

    response = llm.invoke([
        SystemMessage(
            content="You are a professional insurance lawyer."
        ),
        HumanMessage(content=prompt)
    ])

    new_draft = response.content

    history = state.get("revision_history", [])

    return {
        "draft_letter": new_draft,
        "revision_count": count + 1,
        "revision_history": history + [new_draft]
    }


# =========================================================
# NODE 2 — VALIDATOR
# =========================================================

def validator_node(state: dict) -> dict:

    draft = state["draft_letter"]

    prompt = f"""
    Review this insurance appeal letter:

    {draft}

    Validate the following:

    1. Professional tone
    2. Clear claim facts
    3. Proper policy references
    4. Grammar correctness
    5. Word count between 200-400

    Respond ONLY in JSON format:

    {{
      "approved": true/false,
      "issues": ["issue1", "issue2"]
    }}
    """

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    raw = response.content

    print("\n===== VALIDATOR RESPONSE =====")
    print(raw)

    # Extract JSON safely
    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if match:
        data = json.loads(match.group())
    else:
        data = {
            "approved": False,
            "issues": ["JSON parsing error"]
        }

    return {
        "is_approved": data.get("approved", False),
        "validation_result": str(data.get("issues", []))
    }


# =========================================================
# NODE 3 — FINALISE
# =========================================================

def finalise_node(state: dict) -> dict:

    print("\n===== FINALISING LETTER =====")

    final_letter = state["draft_letter"]

    # OPTIONAL: SAVE OUTPUT TO FILE
    with open("final_letter.txt", "w") as f:

        f.write("FINAL LETTER\n")
        f.write("=" * 50)
        f.write("\n\n")

        f.write(final_letter)

        f.write("\n\n")
        f.write("=" * 50)
        f.write("\nREVISION HISTORY\n")
        f.write("=" * 50)
        f.write("\n\n")

        for i, draft in enumerate(state["revision_history"], start=1):

            f.write(f"\n--- REVISION {i} ---\n\n")
            f.write(draft)
            f.write("\n")

    return {
        "final_letter": final_letter
    }