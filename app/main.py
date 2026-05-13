from __future__ import annotations

import json
import os
import time
import uuid
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from .engines import build_engine
from .schemas import ChatCompletionRequest, ModelCard

MODEL_ID = os.environ.get("MODEL_ID", "meta-llama/llama-3.2-3b-instruct")
ENGINE = build_engine()

app = FastAPI(title="fastapi-vllm", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID, "engine": os.environ.get("ENGINE", "rule")}


@app.get("/v1/models")
@app.get("/api/v1/models")
async def models() -> dict[str, object]:
    return {"object": "list", "data": [ModelCard(id=MODEL_ID).model_dump()]}


def chunk_payload(completion_id: str, model: str, content: str | None, finish_reason: str | None = None) -> dict[str, object]:
    delta = {"content": content} if content is not None else {}
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


async def sse_stream(req: ChatCompletionRequest, completion_id: str) -> AsyncIterator[str]:
    async for token in ENGINE.stream(req.messages, temperature=req.temperature, max_tokens=req.max_tokens):
        yield f"data: {json.dumps(chunk_payload(completion_id, req.model, token))}\n\n"
    yield f"data: {json.dumps(chunk_payload(completion_id, req.model, None, finish_reason='stop'))}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
@app.post("/api/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    if req.stream:
        return StreamingResponse(sse_stream(req, completion_id), media_type="text/event-stream")

    content = await ENGINE.generate(req.messages, temperature=req.temperature, max_tokens=req.max_tokens)
    return JSONResponse({
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })
