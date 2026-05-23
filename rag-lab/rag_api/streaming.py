import json
import os
from typing import AsyncGenerator

from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

async_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))


async def stream_llm_response(
    prompt: str,
    model: str = 'gpt-4o-mini',
    max_tokens: int = 512,
    temperature: float = 0.3
) -> AsyncGenerator[str, None]:
    """Stream tokens from OpenAI as SSE events."""

    full_answer = ''

    async with async_client.chat.completions.stream(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=max_tokens,
        temperature=temperature
    ) as stream:

        async for text in stream.text_stream:
            full_answer += text

            # Yield each token as SSE-formatted JSON
            yield f"data: {json.dumps({'token': text})}\n\n"

    # Signal end of stream
    yield f"data: {json.dumps({'token': '', 'done': True, 'full_answer': full_answer})}\n\n"

    yield 'data: [DONE]\n\n'