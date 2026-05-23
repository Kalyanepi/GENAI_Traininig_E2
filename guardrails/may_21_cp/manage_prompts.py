from dotenv import load_dotenv

from langsmith import Client

from langchain_core.prompts import (
    ChatPromptTemplate
)

load_dotenv()

client = Client()

PROMPT_V1 = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a support agent."
    ),
    (
        "human",
        "{input}"
    ),
])


def push_prompt_version():

    url = client.push_prompt(
        prompt_identifier="capstone-support-prompt",
        object=PROMPT_V1,
        tags=["v1-concise"],
        description="Version 1",
        is_public=False,
    )

    print(url)


if __name__ == "__main__":

    push_prompt_version()