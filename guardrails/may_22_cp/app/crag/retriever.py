# app/crag/retriever.py

from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


# Load application settings
settings = get_settings()


# ============================================================
# Load and cache FAISS index
# ============================================================

@lru_cache(maxsize=1)
def get_faiss_index() -> FAISS:

    # Embedding model used during indexing
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )

    # Load FAISS vector index from disk
    return FAISS.load_local(
        settings.faiss_index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


# ============================================================
# Retrieve relevant chunks
# ============================================================

def retrieve_chunks(
    query: str,
    doc_type: str = None,
    policy_tier: str = None,
    k: int = 6,
):

    # Load cached FAISS index
    index = get_faiss_index()

    # Metadata filters
    filter_dict = {}

    if doc_type:
        filter_dict["doc_type"] = doc_type

    if policy_tier:
        filter_dict["policy_tier"] = policy_tier

    # Filtered retrieval
    if filter_dict:
        docs = index.similarity_search(
            query,
            k=k,
            filter=filter_dict,
        )

    # General retrieval
    else:
        docs = index.similarity_search(
            query,
            k=k,
        )

    return docs