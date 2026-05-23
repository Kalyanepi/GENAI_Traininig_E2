import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate

from sentence_transformers import CrossEncoder

# ============================================================
# Load Environment Variables
# ============================================================

load_dotenv()

# ============================================================
# Load Documents
# ============================================================

DATA_PATH = "/home/ubuntu/insurance_lab/rag-lab/module01_reranking/data/docs.txt"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    raw_text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.create_documents([raw_text])

print(f"\nCreated {len(chunks)} chunks")

# ============================================================
# Embeddings + Vector Store
# ============================================================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 8}
)

print("Vector store built successfully.")

# ============================================================
# Cross Encoder Reranker
# ============================================================

print("\nLoading CrossEncoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("CrossEncoder loaded.")

def rerank_documents(query, docs, top_n=3):
    """
    Rerank retrieved documents using CrossEncoder.
    """

    pairs = [(query, doc.page_content) for doc in docs]

    scores = reranker.predict(pairs)

    scored_docs = list(zip(scores, docs))

    scored_docs.sort(
        key=lambda x: x[0],
        reverse=True
    )

    print("\n--- Reranking Scores ---")

    for score, doc in scored_docs:
        snippet = doc.page_content[:70].replace("\n", " ")
        print(f"{score:.4f} | {snippet}...")

    top_docs = [doc for _, doc in scored_docs[:top_n]]

    return top_docs

# ============================================================
# LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an insurance assistant.

Use the context below to answer accurately.

Context:
{context}

Question:
{question}

Answer concisely with specific details from the context.
"""
)

# ============================================================
# RAG WITHOUT RERANKING
# ============================================================

def rag_without_reranking(query):

    raw_docs = retriever.invoke(query)[:3]

    context = "\n\n".join(
        [d.page_content for d in raw_docs]
    )

    response = llm.invoke(
        PROMPT.format(
            context=context,
            question=query
        )
    )

    return response.content

# ============================================================
# RAG WITH RERANKING
# ============================================================

def rag_with_reranking(query):

    raw_docs = retriever.invoke(query)

    print(f"\nRetrieved {len(raw_docs)} docs before reranking")

    reranked_docs = rerank_documents(
        query=query,
        docs=raw_docs,
        top_n=3
    )

    context = "\n\n".join(
        [d.page_content for d in reranked_docs]
    )

    response = llm.invoke(
        PROMPT.format(
            context=context,
            question=query
        )
    )

    return response.content

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    query = "What is the approved amount for Ravi Kumar claim?"

    print("\n===== WITHOUT RERANKING =====")
    answer1 = rag_without_reranking(query)
    print(answer1)

    print("\n===== WITH RERANKING =====")
    answer2 = rag_with_reranking(query)
    print(answer2)