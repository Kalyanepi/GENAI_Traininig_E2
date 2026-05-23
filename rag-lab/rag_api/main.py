import os
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI
from sse_starlette.sse import EventSourceResponse

from rag_pipeline import retrieve_context
from cache import (
    get_cached_answer,
    set_cached_answer,
    get_cache_stats
)

from typing import AsyncGenerator

load_dotenv()

app = FastAPI(
    title='RAG Query API with SSE + Redis',
    version='2.0.0'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)

sync_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
async_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))


# ---------------- Models ----------------

class QueryRequest(BaseModel):
    question: str
    max_tokens: int = 512
    temperature: float = 0.3


class QueryResponse(BaseModel):
    question: str
    answer: str
    source: str
    context_used: str


# ---------------- Helpers ----------------

def build_rag_prompt(question: str, context: str) -> str:
    return f"""
You are a helpful assistant.

Use ONLY the following context to answer the question.

If unsure, say I do not have enough information.

Context:
{context}

Question:
{question}

Answer:
"""


# ---------------- Routes ----------------

@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/cache/stats')
def cache_stats():
    return get_cache_stats()


# -------- Non-streaming with Redis cache --------

@app.post('/query', response_model=QueryResponse)
def query_rag(req: QueryRequest):

    # 1. Check cache
    cached = get_cached_answer(req.question)

    if cached:
        context = retrieve_context(req.question)

        return QueryResponse(
            question=req.question,
            answer=cached,
            source='redis_cache',
            context_used=context
        )

    # 2. Cache MISS: retrieve context
    context = retrieve_context(req.question)

    prompt = build_rag_prompt(req.question, context)

    # 3. Call OpenAI
    response = sync_client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=req.max_tokens,
        temperature=req.temperature
    )

    answer = response.choices[0].message.content

    # 4. Store in Redis cache
    set_cached_answer(req.question, answer)

    return QueryResponse(
        question=req.question,
        answer=answer,
        source='llm',
        context_used=context
    )


# -------- SSE Streaming with cache-aware logic --------

@app.post('/query/stream')
async def query_rag_stream(req: QueryRequest):

    context = retrieve_context(req.question)

    prompt = build_rag_prompt(req.question, context)

    async def event_generator() -> AsyncGenerator[str, None]:

        # Check cache first
        cached = get_cached_answer(req.question)

        if cached:
            words = cached.split(' ')

            for word in words:
                token = word + ' '

                yield f"data: {json.dumps({'token': token, 'source': 'cache'})}\n\n"

            yield f"data: {json.dumps({'done': True, 'source': 'cache'})}\n\n"

            yield 'data: [DONE]\n\n'

            return

        # Cache MISS
        full_answer = ''

        async with async_client.chat.completions.stream(
            model='gpt-4o-mini',
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=req.max_tokens,
            temperature=req.temperature
        ) as stream:

            async for text in stream.text_stream:
                full_answer += text

                yield f"data: {json.dumps({'token': text, 'source': 'llm'})}\n\n"

        # Store in cache
        set_cached_answer(req.question, full_answer)

        yield f"data: {json.dumps({'done': True, 'source': 'llm', 'cached': True})}\n\n"

        yield 'data: [DONE]\n\n'

    return EventSourceResponse(
        event_generator(),
        media_type='text/event-stream'
    )