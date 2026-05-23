from langsmith import Client

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

client = Client()


def get_prompt_by_tag(tag: str = "v1-concise"):

    try:
        prompt = client.pull_prompt(
            "capstone-support-prompt",
            include_model=False,
        )

        print(f"Loaded prompt from Hub ({tag})")

        return prompt

    except Exception as e:

        print(f"Hub unavailable: {e}")

        return fallback_prompt()


def fallback_prompt():

    return ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful customer support agent."
        ),

        MessagesPlaceholder(
            variable_name="chat_history"
        ),

        (
            "human",
            "{input}"
        ),

        MessagesPlaceholder(
            variable_name="agent_scratchpad"
        ),
    ])