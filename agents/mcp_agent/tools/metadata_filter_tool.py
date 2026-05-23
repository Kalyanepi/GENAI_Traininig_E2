import os
import chromadb

from typing import Optional

from dotenv import load_dotenv

from tools import BaseTool

load_dotenv()


class MetadataFilterTool(BaseTool):

    def __init__(self):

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
    def name(self):
        return "filter_claims_by_metadata"

    @property
    def schema(self):

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "Filter claims by metadata",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "policy_type": {
                            "type": "string"
                        },
                        "status": {
                            "type": "string"
                        },
                    },
                },
            },
        }

    def run(
        self,
        policy_type: Optional[str] = None,
        status: Optional[str] = None,
    ):

        conditions = []

        if policy_type:
            conditions.append(
                {"policy": {"$eq": policy_type.upper()}}
            )

        if status:
            conditions.append(
                {"status": {"$eq": status.upper()}}
            )

        where = None

        if len(conditions) == 1:
            where = conditions[0]

        elif len(conditions) == 2:
            where = {"$and": conditions}

        results = (
            self._coll.get(
                where=where,
                include=["documents", "metadatas"],
            )
            if where
            else self._coll.get(
                include=["documents", "metadatas"]
            )
        )

        claims = []

        for doc, meta in zip(
            results["documents"],
            results["metadatas"],
        ):

            claims.append(
                {
                    "claim_id": meta.get("claim_id"),
                    "policy": meta.get("policy"),
                    "status": meta.get("status"),
                    "summary": doc,
                }
            )

        return {
            "results": claims,
            "count": len(claims),
        }