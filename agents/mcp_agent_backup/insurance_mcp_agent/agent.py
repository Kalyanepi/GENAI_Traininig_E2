import json
import logging
import os

from openai import OpenAI
from dotenv import load_dotenv

from mcp_server import MCPServer

load_dotenv()

logger = logging.getLogger("agent")


class InsuranceClaimsAgent:

    MAX_TURNS = 6

    def __init__(self):

        self._client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

        self._model = os.getenv(
            "OPENAI_MODEL",
            "gpt-4o"
        )

        self._mcp = MCPServer()

        self._tools = self._mcp.list_tools()

    def _system_prompt(self):

        return (
            "You are an Insurance Claims AI Assistant. "
            "Use tools whenever needed."
        )

    def run(self, user_query: str):

        messages = [
            {
                "role": "system",
                "content": self._system_prompt(),
            },
            {
                "role": "user",
                "content": user_query,
            },
        ]

        for turn in range(self.MAX_TURNS):

            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=self._tools,
                tool_choice="auto",
            )

            msg = response.choices[0].message

            if not msg.tool_calls:
                return msg.content

            messages.append(msg)

            for tool_call in msg.tool_calls:

                tool_name = tool_call.function.name

                tool_args = json.loads(
                    tool_call.function.arguments
                )

                result_json = self._mcp.call_tool(
                    tool_name,
                    tool_args,
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_json,
                    }
                )

        return "Max turns reached."


if __name__ == "__main__":

    agent = InsuranceClaimsAgent()

    print("Insurance Claims Agent Ready")

    while True:

        query = input("You: ").strip()

        if query.lower() in ["quit", "exit", "q"]:
            break

        answer = agent.run(query)

        print(f"Agent: {answer}")