from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[Any]

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        # Minimal multimodal compatibility: concatenate text parts.
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="meta-llama/llama-3.2-3b-instruct")
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = 0.1
    max_tokens: int = 32
    top_p: float = 1.0


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "local"
