from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from utils.tools import extract_claim_fields
from config import MODEL_NAME


def create_intake_agent():

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            'You are a Claims Intake Specialist. '
            'Your job is to extract all structured data from raw claim text. '
            'Always call the extract_claim_fields tool with the full claim text. '
            'Return a clean JSON summary of the extracted fields.'
        ),

        ('human', '{input}'),

        ('placeholder', '{agent_scratchpad}'),
    ])

    agent = create_tool_calling_agent(
        llm,
        [extract_claim_fields],
        prompt
    )

    return AgentExecutor(
        agent=agent,
        tools=[extract_claim_fields],
        verbose=True
    )


def run_intake(raw_claim: str) -> str:

    executor = create_intake_agent()

    result = executor.invoke({
        'input': raw_claim
    })

    return result['output']