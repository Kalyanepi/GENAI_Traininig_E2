import networkx as nx
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ============================================================
# Environment
# ============================================================

load_dotenv()

# ============================================================
# Build Graph
# ============================================================

G = nx.DiGraph()

# Customers
G.add_node("Ravi Kumar", type="Customer", tier="Premium")
G.add_node("Priya Sharma", type="Customer", tier="Standard")

# Policies
G.add_node("P-1001", type="Policy", product="Health", premium=18000)
G.add_node("P-1002", type="Policy", product="Motor", premium=12000)

# Claims
G.add_node("C-2045", type="Claim", status="Approved", amount=250000)
G.add_node("C-2046", type="Claim", status="Pending", amount=45000)

# Agent
G.add_node("Agent-301", type="Agent", renewal_rate=0.94)

# Relationships
G.add_edge("Ravi Kumar", "P-1001", relation="HOLDS_POLICY")
G.add_edge("Ravi Kumar", "C-2045", relation="FILED_CLAIM")

G.add_edge("C-2045", "P-1001", relation="LINKED_TO_POLICY")

G.add_edge("Priya Sharma", "P-1002", relation="HOLDS_POLICY")
G.add_edge("Priya Sharma", "C-2046", relation="FILED_CLAIM")

G.add_edge("C-2046", "P-1002", relation="LINKED_TO_POLICY")

G.add_edge("Agent-301", "P-1001", relation="MANAGES_POLICY")
G.add_edge("Agent-301", "P-1002", relation="MANAGES_POLICY")

print(
    f"Graph created with "
    f"{G.number_of_nodes()} nodes and "
    f"{G.number_of_edges()} edges"
)

# ============================================================
# Vector Store
# ============================================================

with open("/home/ubuntu/insurance_lab/rag-lab/module01_reranking/data/docs.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.create_documents([raw_text])

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

# ============================================================
# Graph Context Retrieval
# ============================================================

def get_graph_context(entity_name):

    if entity_name not in G:
        return f"Entity '{entity_name}' not found."

    node_data = G.nodes[entity_name]

    context_lines = []

    context_lines.append(
        f"Entity: {entity_name}"
    )

    context_lines.append(
        f"Type: {node_data.get('type')}"
    )

    context_lines.append(
        f"Attributes: {dict(node_data)}"
    )

    # Outgoing edges
    for _, neighbor, edge_data in G.out_edges(
        entity_name,
        data=True
    ):

        neighbor_data = G.nodes[neighbor]

        context_lines.append(
            f"{edge_data['relation']} -> "
            f"{neighbor} "
            f"{dict(neighbor_data)}"
        )

    # Incoming edges
    for source, _, edge_data in G.in_edges(
        entity_name,
        data=True
    ):

        source_data = G.nodes[source]

        context_lines.append(
            f"<- {source} "
            f"[{edge_data['relation']}] "
            f"{dict(source_data)}"
        )

    return "\n".join(context_lines)

# ============================================================
# LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ============================================================
# Graph RAG Query
# ============================================================

def graph_rag_query(query, entity_hint=None):

    graph_context = ""

    # Explicit entity hint
    if entity_hint and entity_hint in G:

        graph_context = get_graph_context(entity_hint)

        print(f"\n[Graph Context for {entity_hint}]")
        print(graph_context)

    else:
        # Auto detect entity
        for node in G.nodes():

            if node.lower() in query.lower():

                graph_context = get_graph_context(node)
                break

    # Vector search
    docs = vectorstore.similarity_search(
        query,
        k=3
    )

    vector_context = "\n".join(
        [d.page_content for d in docs]
    )

    full_context = f"""
=== Graph Context ===
{graph_context}

=== Document Context ===
{vector_context}
"""

    prompt = f"""
Use the following context to answer accurately.

{full_context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    return response.content

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    questions = [
        (
            "What policy does Ravi Kumar hold and what claim did he file?",
            "Ravi Kumar"
        ),
        (
            "What is the status of claim C-2046 and which policy is it linked to?",
            "C-2046"
        ),
        (
            "How many policies does Agent-301 manage?",
            "Agent-301"
        ),
    ]

    for q, entity in questions:

        print("\n" + "=" * 70)
        print(f"QUESTION: {q}")
        print("=" * 70)

        answer = graph_rag_query(
            q,
            entity_hint=entity
        )

        print(f"\nANSWER:\n{answer}")

    # Export graph
    nx.write_gexf(
        G,
        "insurance_graph.gexf"
    )

    print("\nGraph exported to insurance_graph.gexf")