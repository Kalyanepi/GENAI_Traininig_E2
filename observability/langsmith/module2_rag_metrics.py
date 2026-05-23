from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langsmith import traceable

from deepeval import evaluate as deepeval_evaluate

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from deepeval.test_case import LLMTestCase

# =========================================================
# Documents
# =========================================================

LEGAL_DOCS = [
    "Section 3.1: The Contractor shall deliver all work products within 30 days of contract signing. Late delivery incurs a penalty of 2% per week.",

    "Section 4.2: Payment terms are Net-30 from invoice receipt. Disputes must be raised within 7 business days.",

    "Section 5.1: Either party may terminate this agreement with 60 days written notice. Termination for cause requires 15 days notice.",

    "Section 6.3: All intellectual property created under this contract belongs exclusively to the Client upon full payment.",

    "Section 7.1: Confidential information shall not be disclosed for a period of 3 years after contract termination.",
]

# =========================================================
# Vector Store
# =========================================================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=30
)

chunks = splitter.create_documents(LEGAL_DOCS)

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# =========================================================
# RAG Chain
# =========================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

RAG_PROMPT = """
You are a legal assistant.

Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Answer:
"""

rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT)

rag_chain = rag_prompt | llm | StrOutputParser()

# =========================================================
# RAG Function
# =========================================================

@traceable(name="legal_rag_query")
def rag_query(question: str):

    docs = retriever.invoke(question)

    context = "\n".join([
        d.page_content for d in docs
    ])

    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": answer,
        "retrieved_context": [
            d.page_content for d in docs
        ]
    }

# =========================================================
# Test Cases
# =========================================================

TEST_CASES = [
    {
        "question": "What is the delivery deadline for the contractor?",
        "expected": "The contractor must deliver within 30 days of contract signing."
    },

    {
        "question": "How long does a party need to give notice to terminate?",
        "expected": "Either party must give 60 days written notice to terminate."
    },

    {
        "question": "Who owns the intellectual property?",
        "expected": "The Client owns all IP created under the contract upon full payment."
    },
]

# =========================================================
# DeepEval Cases
# =========================================================

deepeval_cases = []

for tc in TEST_CASES:

    result = rag_query(tc["question"])

    case = LLMTestCase(
        input=tc["question"],
        actual_output=result["answer"],
        expected_output=tc["expected"],
        retrieval_context=result["retrieved_context"],
    )

    deepeval_cases.append(case)

# =========================================================
# Metrics
# =========================================================

metrics = [
    FaithfulnessMetric(
        threshold=0.7,
        model="gpt-4o-mini",
        include_reason=True
    ),

    AnswerRelevancyMetric(
        threshold=0.7,
        model="gpt-4o-mini",
        include_reason=True
    ),

    ContextualRecallMetric(
        threshold=0.6,
        model="gpt-4o-mini",
        include_reason=True
    ),

    ContextualPrecisionMetric(
        threshold=0.6,
        model="gpt-4o-mini",
        include_reason=True
    ),
]

# =========================================================
# Run Evaluation
# =========================================================

print("Running DeepEval metrics...")

deepeval_evaluate(
    test_cases=deepeval_cases,
    metrics=metrics
)

print("DeepEval evaluation complete.")