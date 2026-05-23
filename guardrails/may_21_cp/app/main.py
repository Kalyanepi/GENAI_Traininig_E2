from fastapi import FastAPI, HTTPException

from pydantic import BaseModel

from typing import List, Tuple

import uuid

from app.agent import run_agent
from app.config import settings
from app.middleware import MonitoringMiddleware

app = FastAPI(
    title="Capstone Customer Support Agent",
    version="1.0.0"
)

app.add_middleware(MonitoringMiddleware)


class ChatRequest(BaseModel):

    user_input: str
    chat_history: List[Tuple[str, str]] = []
    session_id: str = ""


class ChatResponse(BaseModel):

    response: str
    session_id: str
    run_id: str
    status: str


@app.on_event("startup")
async def startup_event():

    settings.validate()

    print(
        f"API running in "
        f"{settings.APP_ENV}"
    )


@app.get("/health")
async def health_check():

    return {
        "status": "healthy",
        "env": settings.APP_ENV
    }


@app.post(
    "/chat",
    response_model=ChatResponse
)
async def chat(request: ChatRequest):

    session_id = (
        request.session_id
        or str(uuid.uuid4())
    )

    try:

        result = run_agent(
            user_input=request.user_input,
            chat_history=request.chat_history,
            session_id=session_id,
        )

        return ChatResponse(
            response=result["output"],
            session_id=session_id,
            run_id=result["run_id"],
            status="success",
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )