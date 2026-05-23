# stream_app_mcp_handon.py
import streamlit as st
import requests
import openai

MCP_SERVER = "http://localhost:8000"

st.title("💼 Insurance Policy Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.chat_input("Ask about your insurance policy...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Step 1: Discover tools
    tools = requests.get(f"{MCP_SERVER}/tools/list").json()["tools"]

    # Step 2: Use OpenAI function calling to decide tool usage
    functions = [
        {
            "name": tool,
            "description": f"Invoke {tool} for insurance queries",
            "parameters": {"type": "object", "properties": {}}
        }
        for tool in tools
    ]

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=st.session_state.messages,
        functions=functions,
        function_call="auto"
    )

    message = response["choices"][0]["message"]

    if message.get("function_call"):
        tool_name = message["function_call"]["name"]
        tool_args = message["function_call"]["arguments"]

        # Step 3: Call MCP Server tool
        result = requests.post(f"{MCP_SERVER}/tools/call", json={
            "name": tool_name,
            "params": eval(tool_args)
        }).json()

        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Tool Invoked: {tool_name}\nResponse: {result}"
        })
    else:
        st.session_state.messages.append({"role": "assistant", "content": message["content"]})

# Display chat
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])
