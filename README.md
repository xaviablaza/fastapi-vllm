# fastapi-vllm

FastAPI service exposing OpenRouter/OpenAI-compatible chat completions backed by a local vLLM engine.

It includes a lightweight `rule` engine for local smoke tests and development. Set `ENGINE=vllm` to use vLLM with a local/Hugging Face model.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /api/v1/chat/completions` (OpenRouter-style alias)

Both streaming (`stream: true`) and non-streaming responses are supported.

## Quick local smoke test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions   -H 'Content-Type: application/json'   -d '{
    "model":"meta-llama/llama-3.2-3b-instruct",
    "messages":[
      {"role":"system","content":"You categorize expenses. Reply with ONLY the category name."},
      {"role":"user","content":"electricity 200"}
    ],
    "stream":true
  }'
```

## Run with vLLM

Install the optional vLLM dependency and point the app at a supported local/Hugging Face model:

```bash
pip install -e '.[vllm]'
ENGINE=vllm VLLM_MODEL=meta-llama/Llama-3.2-3B-Instruct uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Useful env vars:

- `ENGINE`: `rule` (default) or `vllm`
- `VLLM_MODEL`: model path or Hugging Face repo for vLLM
- `MODEL_ID`: model ID advertised by `/v1/models` (default: `meta-llama/llama-3.2-3b-instruct`)
- `MAX_MODEL_LEN`: default `4096`
- `VLLM_DTYPE`: default `auto`
- `VLLM_GPU_MEMORY_UTILIZATION`: default `0.90`

## Notes

The default `rule` engine exists so the TypeScript bot sample can be tested on any laptop/CI runner without downloading a multi-GB model. Production deployments should set `ENGINE=vllm`.
