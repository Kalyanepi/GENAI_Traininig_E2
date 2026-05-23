import logging
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate

# ============================================================
# Environment
# ============================================================

load_dotenv()

# ============================================================
# Logging
# ============================================================

logging.basicConfig()

logging.getLogger(
    "langchain.retrievers.multi_query"
).setLevel(logging.INFO)

# ============================================================
# Load Documents
# ============================================================

with open("/home/ubuntu/insurance_lab/rag-lab/module01_reranking/data/docs.txt",
 "r", encoding="utf-8") as f:
    raw_text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.create_documents([raw_text])

# ============================================================
# Vector Store
# ============================================================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

base_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ============================================================
# LLM
# ============================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ============================================================
# Multi Query Retriever
# ============================================================

multi_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

# ============================================================
# Prompt
# ============================================================

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an insurance assistant.

Use the context below.

Context:
{context}

Question:
{question}

Provide a specific and accurate answer.
"""
)

# ============================================================
# Single Query RAG
# ============================================================

def single_query_rag(query):

    docs = base_retriever.invoke(query)

    context = "\n\n".join(
        [d.page_content for d in docs]
    )

    response = llm.invoke(
        PROMPT.format(
            context=context,
            question=query
        )
    )

    return response.content, len(docs)

# ============================================================
# Multi Query RAG
# ============================================================

def multi_query_rag(query):

    docs = multi_retriever.invoke(query)

    context = "\n\n".join(
        [d.page_content for d in docs]
    )

    response = llm.invoke(
        PROMPT.format(
            context=context,
            question=query
        )
    )

    return response.content, len(docs)

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    queries = [
        "What policies cover hospitalization?",
        "Tell me about motor insurance no-claim benefits",
        "What claims are pending surveyor review?"
    ]

    for q in queries:

        print("\n" + "=" * 70)
        print(f"QUERY: {q}")
        print("=" * 70)

        single_answer, single_docs = single_query_rag(q)

        multi_answer, multi_docs = multi_query_rag(q)

        print(f"\nSingle Query ({single_docs} docs)")
        print(single_answer)

        print(f"\nMulti Query ({multi_docs} docs)")
        print(multi_answer)