from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from utils.tools import calculate_settlement
from config import MODEL_NAME


def create_settlement_agent():

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            'You are a Claims Settlement Officer. '
            'Use the calculate_settlement tool to determine the payout. '
            'Explain the settlement decision clearly to the claimant.'
        ),

        ('human', '{input}'),

        ('placeholder', '{agent_scratchpad}'),
    ])

    agent = create_tool_calling_agent(
        llm,
        [calculate_settlement],
        prompt
    )

    return AgentExecutor(
        agent=agent,
        tools=[calculate_settlement],
        verbose=True
    )


def run_settlement(amount: float, risk_score: float) -> str:

    executor = create_settlement_agent()

    result = executor.invoke({
        'input': f'Calculate settlement for amount ${amount} with risk score {risk_score}'
    })

    return result['output']