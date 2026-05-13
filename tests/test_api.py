from fastapi.testclient import TestClient
from app.main import app

# OpenRouter pricing for meta-llama/llama-3.2-3b-instruct
INPUT_PRICE_PER_1M = 0.051
OUTPUT_PRICE_PER_1M = 0.34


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

    prompt_tokens = data["usage"]["prompt_tokens"]
    completion_tokens = data["usage"]["completion_tokens"]
    assert prompt_tokens > 0
    assert completion_tokens > 0

    cost_usd = (prompt_tokens * INPUT_PRICE_PER_1M + completion_tokens * OUTPUT_PRICE_PER_1M) / 1_000_000

    print(f"\n--- smoke test result ---")
    print(f"input=electricity 200")
    print(f"category={data['choices'][0]['message']['content']}")
    print(f"prompt_tokens={prompt_tokens}")
    print(f"completion_tokens={completion_tokens}")
    print(f"total_tokens={data['usage']['total_tokens']}")
    print(f"cost_usd={cost_usd:.8f}")
    print(f"pricing=input ${INPUT_PRICE_PER_1M}/1M, output ${OUTPUT_PRICE_PER_1M}/1M")


def test_multi_line_items():
    client = TestClient(app)
    raw_input = """Shoes 100
Earrings 200
Necklace 400
Bag 200
Bracelet 588
Paper 3
Printing Cost 35
Psychiatrist 15,000
Spotify 35
Plane Ticket 5000
Book 350
Tuition 35000
Data Plan 222
Fortune Telling 120
Fortune Telling Business 300
Grab bike 100
Grab food 100"""

    res = client.post("/v1/chat/completions", json={
        "model": "meta-llama/llama-3.2-3b-instruct",
        "messages": [{"role": "user", "content": raw_input}],
        "stream": False,
    })
    assert res.status_code == 200
    data = res.json()
    content = data["choices"][0]["message"]["content"]

    prompt_tokens = data["usage"]["prompt_tokens"]
    completion_tokens = data["usage"]["completion_tokens"]
    assert prompt_tokens > 0
    assert completion_tokens > 0

    cost_usd = (prompt_tokens * INPUT_PRICE_PER_1M + completion_tokens * OUTPUT_PRICE_PER_1M) / 1_000_000

    print(f"\n--- multi-line smoke test result ---")
    print(f"input={raw_input}")
    print(f"category={content}")
    print(f"prompt_tokens={prompt_tokens}")
    print(f"completion_tokens={completion_tokens}")
    print(f"total_tokens={data['usage']['total_tokens']}")
    print(f"cost_usd={cost_usd:.8f}")
    print(f"pricing=input ${INPUT_PRICE_PER_1M}/1M, output ${OUTPUT_PRICE_PER_1M}/1M")
