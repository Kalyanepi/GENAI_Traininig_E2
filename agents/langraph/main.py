from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

from state import ClaimAppealState
from nodes import (
    planner_node,
    validator_node,
    finalise_node
)

load_dotenv()

# =========================================================
# CREATE GRAPH
# =========================================================

graph = StateGraph(ClaimAppealState)

# =========================================================
# ADD NODES
# =========================================================

graph.add_node("planner", planner_node)

graph.add_node("validator", validator_node)

graph.add_node("finalise", finalise_node)

# =========================================================
# ENTRY POINT
# =========================================================

graph.set_entry_point("planner")

# =========================================================
# EDGES
# =========================================================

graph.add_edge("planner", "validator")


# =========================================================
# CONDITIONAL LOGIC
# =========================================================

def should_revise(state: dict):

    print("\n===== REVISION CHECK =====")

    print("Revision Count:", state.get("revision_count"))

    print("Approved:", state.get("is_approved"))

    print("Issues:", state.get("validation_result"))

    # APPROVED
    if state.get("is_approved"):
        return "finalise"

    # MAX LIMIT REACHED
    if (
        state.get("revision_count", 0)
        >= state.get("max_revisions", 3)
    ):
        print("\nMax revisions reached.")
        return "finalise"

    # OTHERWISE LOOP AGAIN
    return "planner"


# =========================================================
# CONDITIONAL EDGES
# =========================================================

graph.add_conditional_edges(
    "validator",
    should_revise,
    {
        "planner": "planner",
        "finalise": "finalise"
    }
)

# =========================================================
# FINAL EDGE
# =========================================================

graph.add_edge("finalise", END)

# =========================================================
# COMPILE GRAPH
# =========================================================

app = graph.compile()

# =========================================================
# OPTIONAL GRAPH VISUALIZATION
# =========================================================

print(app.get_graph().draw_mermaid())

# =========================================================
# INITIAL STATE
# =========================================================

initial_state = {

    "claim_id": "CLM-2025-00451",

    "claim_summary": (
        "John Carter claimed $8,500 vehicle damage "
        "on 2025-04-10. "
        "Rejected for insufficient documents "
        "even though police report was submitted."
    ),

    "policy_details": (
        "Policy POL-2024-884321: "
        "Vehicle collision coverage up to $10,000. "
        "Clause 7.2: documents within 30 days. "
        "Clause 9.1: 60-day appeal right."
    ),

    "draft_letter": None,

    "validation_result": None,

    "is_approved": False,

    "revision_count": 0,

    "max_revisions": 3,

    "final_letter": None,

    "revision_history": []
}

# =========================================================
# RUN APP
# =========================================================

if __name__ == "__main__":

    result = app.invoke(initial_state)

    print("\n")
    print("=" * 60)

    print("FINAL RESULT")

    print("=" * 60)

    print("\nRevisions:", result["revision_count"])

    print("Approved:", result["is_approved"])

    print("\nFINAL LETTER:\n")

    print(result["final_letter"])