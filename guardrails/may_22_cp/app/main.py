from fastapi import FastAPI
from pydantic import BaseModel
from app.crag.pipeline import run_crag_pipeline

app = FastAPI()

class ChatRequest(BaseModel):
    query: str
    session_id: str

@app.post("/chat")
def chat(req: ChatRequest):
    return run_crag_pipeline(req.query)
