# ingest/build_index.py

import os
import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import get_settings


# Load application settings
settings = get_settings()


# ============================================================
# Document → doc_type mapping
# ============================================================

DOC_MAP = {
    "CommercialProperty_PolicyWording": "property",
    "PublicEmployersLiability_PolicyWording": "liability",
    "ProfessionalIndemnity_PolicyWording": "pi",
    "CyberLiability_BusinessInterruption": "cyber_bi",
    "Directors_Officers_DOLiability": "do",
    "ClaimsTriage_NotificationGuide": "claims",
    "CommercialInsurance_ProductGuide": "product",
    "CommercialInsurance_Glossary": "glossary",
}


# ============================================================
# Infer document type from filename
# ============================================================

def infer_doc_type(filename: str) -> str:
    for key, dtype in DOC_MAP.items():
        if key in filename:
            return dtype

    return "general"


# ============================================================
# Infer insurance policy tier from text
# ============================================================

def infer_tier(text: str) -> str:
    text_lower = text.lower()

    if "enterprise premier" in text_lower:
        return "enterprise"

    if "corporate shield" in text_lower:
        return "corporate"

    if "sme protect" in text_lower:
        return "sme"

    return "all"


# ============================================================
# Build FAISS vector index
# ============================================================

def build_index():

    # Directory containing PDFs
    pdf_dir = Path("data/pdfs")

    # Text chunking strategy
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Embedding model
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )

    all_docs = []

    # Process each PDF
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):

        print(f"Loading: {pdf_path.name}")

        # Load PDF pages
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        # Split pages into chunks
        chunks = splitter.split_documents(pages)

        # Determine document type
        doc_type = infer_doc_type(pdf_path.name)

        # Add metadata to each chunk
        for i, chunk in enumerate(chunks):

            chunk.metadata.update({
                "doc_type": doc_type,
                "policy_tier": infer_tier(chunk.page_content),
                "section_title": chunk.metadata.get("source", ""),
                "page_num": chunk.metadata.get("page", 0) + 1,
                "source_file": pdf_path.name,
                "chunk_id": str(uuid.uuid4()),
            })

        # Store processed chunks
        all_docs.extend(chunks)

    print(f"Total chunks: {len(all_docs)}")

    # Build FAISS vector index
    index = FAISS.from_documents(all_docs, embeddings)

    # Save index locally
    index.save_local(settings.faiss_index_path)

    print(f"FAISS index saved to {settings.faiss_index_path}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    build_index()