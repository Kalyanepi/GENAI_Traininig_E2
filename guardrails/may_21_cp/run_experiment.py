from dotenv import load_dotenv

from langsmith.evaluation import evaluate

from langchain_openai import ChatOpenAI

from langchain_core.prompts import (
    ChatPromptTemplate
)

load_dotenv()


def build_chain(prompt_text):

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_text),
        ("human", "{question}")
    ])

    return prompt | llm | (
        lambda msg: msg.content
    )


chain = build_chain(
    "You are support agent."
)


results = evaluate(
    chain,
    data="capstone-support-eval-v1",
)

print(results)