from fastapi.testclient import TestClient

from unittest.mock import patch

from app.main import app

client = TestClient(app)


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200


@patch(
    "app.main.run_agent",
    return_value={
        "output": "Order shipped",
        "run_id": "123"
    }
)
def test_chat_endpoint_success(mock_agent):

    response = client.post(
        "/chat",
        json={
            "user_input": "Track order",
            "chat_history": [],
            "session_id": "test"
        }
    )

    assert response.status_code == 200