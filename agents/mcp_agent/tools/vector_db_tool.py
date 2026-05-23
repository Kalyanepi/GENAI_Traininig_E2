import os
import chromadb

from openai import OpenAI
from dotenv import load_dotenv

from tools import BaseTool

load_dotenv()


class VectorDBTool(BaseTool):

    def __init__(self):

        self._openai = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

        self._chroma = chromadb.PersistentClient(
            path=os.getenv(
                "CHROMA_PERSIST_DIR",
                "./chroma_store"
            )
        )

        self._coll = self._chroma.get_or_create_collection(
            "insurance_claims"
        )

    @property
    def name(self) -> str:
        return "search_claims_vector_db"

    @property
    def schema(self) -> dict:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Search insurance claims vector DB"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        },
                        "top_k": {
                            "type": "integer",
                            "default": 3
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    def run(self, query: str, top_k: int = 3) -> dict:

        response = self._openai.embeddings.create(
            model="text-embedding-3-small",
            input=query,
        )

        embedding = response.data[0].embedding

        results = self._coll.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self._coll.count()),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        hits = []

        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):

            hits.append(
                {
                    "claim_id": meta.get("claim_id"),
                    "policy": meta.get("policy"),
                    "status": meta.get("status"),
                    "summary": doc,
                    "similarity": round(1 - dist, 4),
                }
            )

        return {
            "query": query,
            "results": hits,
            "count": len(hits),
        }