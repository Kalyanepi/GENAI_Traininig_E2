from langchain.memory import ConversationBufferMemory


def build_memory():

    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )