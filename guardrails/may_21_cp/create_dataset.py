from dotenv import load_dotenv

from langsmith import Client

load_dotenv()

client = Client()

dataset = client.create_dataset(
    dataset_name="capstone-support-eval-v1",
    description="Evaluation dataset"
)

examples = [
    {
        "inputs": {
            "question": "Refund policy?"
        },

        "outputs": {
            "expected_keywords": [
                "30 days"
            ]
        }
    }
]

client.create_examples(
    inputs=[e["inputs"] for e in examples],
    outputs=[e["outputs"] for e in examples],
    dataset_id=dataset.id,
)

print("Dataset uploaded")