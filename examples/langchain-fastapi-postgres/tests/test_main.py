from unittest.mock import Mock

from fastapi.testclient import TestClient
from main import create_app


def test_chat_endpoint_builds_storage_and_returns_model_response():
    model = Mock()
    model.invoke.return_value.content = "Your favorite color is blue."
    memory = Mock()
    engine = Mock()

    app = create_app(model, memory, engine)

    with TestClient(app) as client:
        response = client.post("/chat", json={"message": "What is my favorite color?"})
        invalid_response = client.post("/chat", json={"message": ""})

    assert response.status_code == 200
    assert response.json() == {"response": "Your favorite color is blue."}
    assert invalid_response.status_code == 422
    model.invoke.assert_called_once_with("What is my favorite color?")
    memory.config.storage.build.assert_called_once_with()
    engine.dispose.assert_called_once_with()
