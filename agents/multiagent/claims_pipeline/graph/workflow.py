from langgraph.graph import StateGraph, START, END

from graph.state import ClaimState
from graph.nodes import triage_node, assessment_node


def build_simple_graph():
    """Construct and compile the 2-node claims graph."""

    builder = StateGraph(ClaimState)

    # Register nodes
    builder.add_node('triage', triage_node)
    builder.add_node('assessment', assessment_node)

    # Define edges
    # START -> triage -> assessment -> END
    builder.add_edge(START, 'triage')
    builder.add_edge('triage', 'assessment')
    builder.add_edge('assessment', END)

    return builder.compile()