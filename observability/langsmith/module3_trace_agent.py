# module3_trace_agent.py

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langsmith import traceable

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2
)

parser = StrOutputParser()

# =========================================================
# Research
# =========================================================

@traceable(name="research_tool")
def research(topic: str):

    prompt = ChatPromptTemplate.from_template(
        "List 5 facts about {topic}"
    )

    return (
        prompt | llm | parser
    ).invoke({
        "topic": topic
    })

# =========================================================
# Summarizer
# =========================================================

@traceable(name="summarizer")
def summarize(facts: str, fail=False):

    if fail:
        raise ValueError("Pipeline failure!")

    prompt = ChatPromptTemplate.from_template(
        "Summarize:\n{facts}"
    )

    return (
        prompt | llm | parser
    ).invoke({
        "facts": facts
    })

# =========================================================
# Critic
# =========================================================

@traceable(name="critic")
def critique(summary: str):

    prompt = ChatPromptTemplate.from_template(
        "Critique:\n{summary}"
    )

    return (
        prompt | llm | parser
    ).invoke({
        "summary": summary
    })

# =========================================================
# Pipeline
# =========================================================

@traceable(name="research_agent_pipeline")
def research_pipeline(topic: str, inject_failure=False):

    facts = research(topic)

    summary = summarize(
        facts if not inject_failure else "",
        fail=inject_failure
    )

    review = critique(summary)

    return {
        "summary": summary,
        "critique": review
    }

# =========================================================
# Run
# =========================================================

print("=== NORMAL RUN ===")

result = research_pipeline("quantum computing")

print(result["summary"])

print("\n=== FAILURE RUN ===")

try:
    research_pipeline(
        "climate change",
        inject_failure=True
    )

except ValueError as e:
    print(e)