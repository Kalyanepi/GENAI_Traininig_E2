from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from utils.tools import check_fraud_indicators
from config import MODEL_NAME


def create_fraud_agent():

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            'You are a Fraud Detection Analyst. '
            'Given a claim ID and requested amount, use the check_fraud_indicators tool. '
            'Provide a clear risk assessment with your recommendation.'
        ),

        ('human', '{input}'),

        ('placeholder', '{agent_scratchpad}'),
    ])

    agent = create_tool_calling_agent(
        llm,
        [check_fraud_indicators],
        prompt
    )

    return AgentExecutor(
        agent=agent,
        tools=[check_fraud_indicators],
        verbose=True
    )


def run_fraud_check(claim_id: str, amount: float) -> str:

    executor = create_fraud_agent()

    result = executor.invoke({
        'input': f'Check fraud for claim {claim_id} with amount ${amount}'
    })

    return result['output']