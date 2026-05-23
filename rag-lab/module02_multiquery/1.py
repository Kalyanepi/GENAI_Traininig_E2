
import os
import re
import streamlit as st
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector store
from langchain_community.vectorstores import FAISS

# LLM + Embeddings (OpenAI / Azure OpenAI)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
try:
    # Azure is optional; import only if available in your environment
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
    AZURE_AVAILABLE = True
except Exception:
    AZURE_AVAILABLE = False

# MultiQueryRetriever import paths vary by LangChain versions
try:
    from langchain.retrievers.multi_query import MultiQueryRetriever
except Exception:
    from langchain.retrievers import MultiQueryRetriever

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ----------------------------
# Config
# ----------------------------
DATA_PATH = "/home/ubuntu/insurance_lab/rag-lab/module01_reranking/data/docs.txt"

st.set_page_config(
    page_title="Smart Insurance Query Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Smart Insurance Query Assistant")
st.caption("Compare Single Query retrieval vs MultiQueryRetriever retrieval side-by-side.")


# ----------------------------
# Helpers
# ----------------------------
def _clean_lines(text: str) -> str:
    # Normalize whitespace, keep it readable
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_docs_txt(path: str) -> list[Document]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = _clean_lines(f.read())

    # Split into coarse docs first by blank lines; then chunk later
    parts = [p.strip() for p in raw.split("\n\n") if p.strip()]
    docs = [
        Document(page_content=p, metadata={"source": os.path.basename(path), "doc_id": i})
        for i, p in enumerate(parts)
    ]
    return docs


def format_context(docs: list[Document], max_chars: int = 6000) -> str:
    # Create a bounded context string
    chunks = []
    total = 0
    for d in docs:
        tag = f"[source={d.metadata.get('source')} doc_id={d.metadata.get('doc_id')} chunk={d.metadata.get('chunk_id')}]"
        block = f"{tag}\n{d.page_content}".strip()
        if total + len(block) > max_chars:
            break
        chunks.append(block)
        total += len(block) + 2
    return "\n\n---\n\n".join(chunks)


def parse_queries_from_text(text: str) -> list[str]:
    # Robust parsing of numbered / bulleted query lists
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned = []
    for ln in lines:
        ln = re.sub(r"^\d+\.\s*", "", ln)       # "1. ..."
        ln = re.sub(r"^-\s*", "", ln)           # "- ..."
        ln = re.sub(r"^•\s*", "", ln)           # "• ..."
        if ln:
            cleaned.append(ln)
    # Deduplicate while preserving order
    seen = set()
    out = []
    for q in cleaned:
        if q.lower() not in seen:
            out.append(q)
            seen.add(q.lower())
    return out


# ----------------------------
# Model factory (OpenAI / Azure OpenAI)
# ----------------------------
@st.cache_resource
def get_llm_and_embeddings():
    """
    Uses Azure OpenAI if AZURE_OPENAI_ENDPOINT is set; otherwise uses OpenAI.
    """
    load_dotenv()

    # Common UI-controlled settings can be added; keep defaults stable for lab
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))

    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21").strip()

    if AZURE_AVAILABLE and azure_endpoint and azure_deployment and azure_api_key:
        llm = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            azure_deployment=azure_deployment,
            api_key=azure_api_key,
            api_version=azure_api_version,
            temperature=temperature,
        )
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=azure_endpoint,
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT", azure_deployment),
            api_key=azure_api_key,
            api_version=azure_api_version,
        )
        provider = "Azure OpenAI"
    else:
        # Standard OpenAI
        llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY", ""),
        )
        embeddings = OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY", ""),
        )
        provider = "OpenAI"

    return llm, embeddings, provider


@st.cache_resource
def build_vectorstore(path: str):
    docs = load_docs_txt(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Add chunk ids for traceability
    for i, ch in enumerate(chunks):
        ch.metadata["chunk_id"] = i

    llm, embeddings, _ = get_llm_and_embeddings()
    vs = FAISS.from_documents(chunks, embeddings)
    return vs


def make_answer_chain(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an insurance domain assistant. Answer ONLY using the provided context. "
         "If the context is insufficient, say you don't have enough information from the knowledge base."),
        ("human",
         "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:")
    ])
    return prompt | llm | StrOutputParser()


def safe_retrieve(base_retriever, query: str):
    # Retriever invoke API differs across versions; support both
    try:
        return base_retriever.invoke(query)
    except Exception:
        return base_retriever.get_relevant_documents(query)


def safe_multi_retrieve(multi_retriever, query: str):
    try:
        return multi_retriever.invoke(query)
    except Exception:
        # Older versions
        return multi_retriever.get_relevant_documents(query)


def get_multi_subqueries(multi_retriever, llm, query: str) -> list[str]:
    """
    Prefer MultiQueryRetriever.generate_queries (newer versions) [1](https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever)
    Fallback to an explicit prompt if not available.
    """
    # 1) Try official API
    for method_name in ["generate_queries", "agenerate_queries"]:
        if hasattr(multi_retriever, method_name):
            try:
                if method_name == "generate_queries":
                    qs = multi_retriever.generate_queries(query)
                    return [q for q in qs if q.strip()]
            except Exception:
                pass

    # 2) Fallback: prompt the LLM similarly to MultiQueryRetriever defaults
    fallback_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Generate 4 different search queries that rephrase the user's question to improve document retrieval. "
         "Return each query on a new line. Do not add any extra commentary."),
        ("human", "{question}")
    ])
    text = (fallback_prompt | llm | StrOutputParser()).invoke({"question": query})
    qs = parse_queries_from_text(text)
    # Include original at top
    out = [query] + [q for q in qs if q.lower() != query.lower()]
    return out[:5]


# ----------------------------
# UI Controls
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Top-K chunks to retrieve", 2, 12, 6)
    max_context_chars = st.slider("Max context chars", 2000, 12000, 6000, step=500)
    st.divider()
    st.caption("Tip: Use Multi Query Search to increase recall for ambiguous insurance questions.")
    st.divider()

llm, _, provider = get_llm_and_embeddings()
st.sidebar.success(f"LLM Provider: {provider}")

vectorstore = build_vectorstore(DATA_PATH)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

# MultiQueryRetriever generates multiple query variations and unions results [1](https://reference.langchain.com/python/langchain-classic/retrievers/multi_query/MultiQueryRetriever)
multi_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

answer_chain = make_answer_chain(llm)

question = st.text_input("Enter your insurance-related question:", placeholder="e.g., What is the waiting period for pre-existing diseases?")

c1, c2 = st.columns(2)
btn1 = c1.button("Single Query Search", use_container_width=True, disabled=not bool(question.strip()))
btn2 = c2.button("Multi Query Search", use_container_width=True, disabled=not bool(question.strip()))

# Session state to persist results for side-by-side comparison
if "single" not in st.session_state:
    st.session_state.single = {"query": "", "docs": [], "answer": "", "count": 0}
if "multi" not in st.session_state:
    st.session_state.multi = {"query": "", "subqueries": [], "docs": [], "answer": "", "count": 0}


def run_single(q: str):
    docs = safe_retrieve(base_retriever, q)
    context = format_context(docs, max_chars=max_context_chars)
    answer = answer_chain.invoke({"context": context, "question": q})
    st.session_state.single = {
        "query": q,
        "docs": docs,
        "answer": answer,
        "count": len(docs)
    }


def run_multi(q: str):
    subqs = get_multi_subqueries(multi_retriever, llm, q)
    docs = safe_multi_retrieve(multi_retriever, q)
    context = format_context(docs, max_chars=max_context_chars)
    answer = answer_chain.invoke({"context": context, "question": q})
    st.session_state.multi = {
        "query": q,
        "subqueries": subqs,
        "docs": docs,
        "answer": answer,
        "count": len(docs)
    }


if btn1:
    with st.spinner("Running Single Query retrieval..."):
        run_single(question.strip())

if btn2:
    with st.spinner("Running Multi Query retrieval..."):
        run_multi(question.strip())


# ----------------------------
# Side-by-side results
# ----------------------------
left, right = st.columns(2)

with left:
    st.subheader("🟦 Single Query Search (Baseline)")
    if st.session_state.single["query"]:
        st.markdown("**Original user query**")
        st.code(st.session_state.single["query"])

        st.markdown("**LLM-generated sub-queries**")
        st.info("N/A (Single Query mode)")

        st.markdown("**Retrieved document count**")
        st.metric("Chunks retrieved", st.session_state.single["count"])

        st.markdown("**Final AI-generated response**")
        st.write(st.session_state.single["answer"])

        with st.expander("Show retrieved chunks (Single)", expanded=False):
            for i, d in enumerate(st.session_state.single["docs"][:top_k], start=1):
                st.markdown(f"**#{i}** — source={d.metadata.get('source')} doc_id={d.metadata.get('doc_id')} chunk={d.metadata.get('chunk_id')}")
                st.write(d.page_content)
                st.divider()
    else:
        st.info("Run **Single Query Search** to see results here.")

with right:
    st.subheader("🟩 Multi Query Search (MultiQueryRetriever)")
    if st.session_state.multi["query"]:
        st.markdown("**Original user query**")
        st.code(st.session_state.multi["query"])

        st.markdown("**LLM-generated sub-queries**")
        if st.session_state.multi["subqueries"]:
            st.write(st.session_state.multi["subqueries"])
        else:
            st.warning("No sub-queries were generated.")

        st.markdown("**Retrieved document count**")
        st.metric("Chunks retrieved", st.session_state.multi["count"])

        st.markdown("**Final AI-generated response**")
        st.write(st.session_state.multi["answer"])

        with st.expander("Show retrieved chunks (Multi)", expanded=False):
            for i, d in enumerate(st.session_state.multi["docs"][:top_k], start=1):
                st.markdown(f"**#{i}** — source={d.metadata.get('source')} doc_id={d.metadata.get('doc_id')} chunk={d.metadata.get('chunk_id')}")
                st.write(d.page_content)
                st.divider()
    else:
        st.info("Run **Multi Query Search** to see results here.")
