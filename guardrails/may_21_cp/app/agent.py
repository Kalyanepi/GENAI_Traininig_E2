import os

from langchain_openai import ChatOpenAI

from langchain.agents import (
    create_openai_tools_agent,
    AgentExecutor
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langchain.callbacks.tracers import (
    LangChainTracer
)

from langchain_core.tracers.context import (
    collect_runs
)

from app.tools import all_tools
from app.prompts import get_prompt_by_tag
from app.config import settings
from app.callbacks import (
    CapstoneMonitoringCallback
)

os.environ["LANGCHAIN_TRACING_V2"] = "true"

os.environ["LANGCHAIN_PROJECT"] = (
    settings.LANGCHAIN_PROJECT
)

os.environ["LANGCHAIN_API_KEY"] = (
    settings.LANGCHAIN_API_KEY
)


def create_agent_executor(
    session_id: str = "default"
):

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.2,
        openai_api_key=settings.OPENAI_API_KEY,
    )

    prompt = get_prompt_by_tag()

    agent = create_openai_tools_agent(
        llm,
        all_tools,
        prompt
    )

    callbacks = [
        LangChainTracer(
            project_name=settings.LANGCHAIN_PROJECT
        ),

        CapstoneMonitoringCallback(
            session_id=session_id
        ),
    ]

    executor = AgentExecutor(
        agent=agent,
        tools=all_tools,
        verbose=False,
        max_iterations=5,
        handle_parsing_errors=True,
        callbacks=callbacks,
    )

    return executor


def run_agent(
    user_input: str,
    chat_history: list,
    session_id: str
):

    executor = create_agent_executor(
        session_id
    )

    messages = []

    for role, content in chat_history:

        if role == "human":
            messages.append(
                HumanMessage(content=content)
            )

        elif role == "ai":
            messages.append(
                AIMessage(content=content)
            )

    with collect_runs() as cb:

        result = executor.invoke({
            "input": user_input,
            "chat_history": messages,
        })

        run_id = (
            str(cb.traced_runs[0].id)
            if cb.traced_runs
            else ""
        )

    return {
        "output": result.get(
            "output",
            "Unable to process request."
        ),
        "run_id": run_id,
    }