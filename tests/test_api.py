from fastapi.testclient import TestClient
from app.main import app


def test_health():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_non_streaming_completion():
    client = TestClient(app)
    res = client.post("/v1/chat/completions", json={
        "model": "meta-llama/llama-3.2-3b-instruct",
        "messages": [{"role": "user", "content": "electricity 200"}],
        "stream": False,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["choices"][0]["message"]["content"] == "e|Others"
    assert data["usage"]["prompt_tokens"] > 0
    assert data["usage"]["completion_tokens"] > 0
