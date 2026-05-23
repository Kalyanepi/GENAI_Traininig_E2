from dotenv import load_dotenv
load_dotenv()

from langsmith import Client
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith.evaluation import evaluate, LangChainStringEvaluator

# =========================================================
# Dataset
# =========================================================

DATASET_NAME = "customer_support_eval_v1"

examples = [
    {
        "input": {"question": "What is your refund policy?"},
        "output": "We offer a 30-day money-back guarantee on all items."
    },
    {
        "input": {"question": "How long does standard shipping take?"},
        "output": "Standard shipping takes 5-7 business days."
    },
    {
        "input": {"question": "Can I track my order?"},
        "output": "Yes, you will receive a tracking link via email once your order ships."
    },
    {
        "input": {"question": "Do you ship internationally?"},
        "output": "We ship to over 50 countries. International delivery takes 10-14 business days."
    },
    {
        "input": {"question": "How do I cancel my order?"},
        "output": "You can cancel your order within 24 hours of placement by contacting support."
    },
]

# =========================================================
# Upload dataset
# =========================================================

client = Client()

if not client.has_dataset(dataset_name=DATASET_NAME):
    dataset = client.create_dataset(DATASET_NAME)

    client.create_examples(
        inputs=[e["input"] for e in examples],
        outputs=[{"answer": e["output"]} for e in examples],
        dataset_id=dataset.id,
    )

    print(f"Dataset created: {DATASET_NAME}")

else:
    print(f"Dataset already exists: {DATASET_NAME}")

# =========================================================
# Build Agent
# =========================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

SYSTEM_PROMPT = """
You are a helpful customer support agent for an e-commerce store.

Answer the customer question using the following facts:

- Refund policy: 30-day money-back guarantee.
- Standard shipping: 5-7 business days.
- Order tracking: tracking link sent via email after shipment.
- International shipping: 50+ countries, 10-14 business days.
- Order cancellation: within 24 hours of placement.

Be concise and professional.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

def run_agent(inputs: dict) -> dict:
    answer = chain.invoke({
        "question": inputs["question"]
    })

    return {"answer": answer}

# =========================================================
# Evaluators
# =========================================================

qa_evaluator = LangChainStringEvaluator(
    "qa",
    config={
        "llm": ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )
    },
    prepare_data=lambda run, example: {
        "prediction": run.outputs["answer"],
        "reference": example.outputs["answer"],
        "input": example.inputs["question"],
    }
)

criteria_evaluator = LangChainStringEvaluator(
    "criteria",
    config={
        "criteria": "helpfulness",
        "llm": ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )
    },
    prepare_data=lambda run, example: {
        "prediction": run.outputs["answer"],
        "input": example.inputs["question"],
    }
)

# =========================================================
# Run Evaluation
# =========================================================

results = evaluate(
    run_agent,
    data=DATASET_NAME,
    evaluators=[
        qa_evaluator,
        criteria_evaluator
    ],
    experiment_prefix="support_agent_v1",
)

print("\nEvaluation complete!")
print(f"Experiment URL: {results.experiment_results_url}")