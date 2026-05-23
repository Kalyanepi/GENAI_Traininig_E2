import chromadb
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

chroma = chromadb.PersistentClient(
    path=os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
)

coll = chroma.get_or_create_collection("insurance_claims")

CLAIMS = [
    {
        "id": "CLM-001",
        "text": "Auto accident rear-end collision highway, whiplash injuries, settled $12,500",
        "policy": "AUTO",
        "status": "RESOLVED",
    },
    {
        "id": "CLM-002",
        "text": "Home fire damage kitchen electrical fault, total loss $85,000",
        "policy": "HOME",
        "status": "RESOLVED",
    },
    {
        "id": "CLM-003",
        "text": "Medical hospitalization appendectomy surgery, covered $24,000",
        "policy": "HEALTH",
        "status": "RESOLVED",
    },
    {
        "id": "CLM-004",
        "text": "Auto theft vehicle stolen parking lot, total loss $28,000",
        "policy": "AUTO",
        "status": "PENDING",
    },
    {
        "id": "CLM-005",
        "text": "Flood damage basement home, water damage $15,000",
        "policy": "HOME",
        "status": "RESOLVED",
    },
    {
        "id": "CLM-006",
        "text": "Slip and fall liability claim retail store premises",
        "policy": "LIABILITY",
        "status": "IN_REVIEW",
    },
    {
        "id": "CLM-007",
        "text": "Auto hit and run accident parking garage, uninsured motorist",
        "policy": "AUTO",
        "status": "RESOLVED",
    },
    {
        "id": "CLM-008",
        "text": "Heart attack hospitalisation ICU stay 12 days, $95,000",
        "policy": "HEALTH",
        "status": "RESOLVED",
    },
]


def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding


for claim in CLAIMS:

    coll.upsert(
        ids=[claim["id"]],
        embeddings=[embed(claim["text"])],
        documents=[claim["text"]],
        metadatas=[
            {
                "policy": claim["policy"],
                "status": claim["status"],
                "claim_id": claim["id"],
            }
        ],
    )

    print(f"Seeded: {claim['id']}")

print(f"Total claims in vector DB: {coll.count()}")