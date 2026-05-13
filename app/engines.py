from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import AsyncIterator

from .schemas import ChatMessage


CATEGORY_SYSTEM_PROMPT = """You categorize expenses. Reply with ONLY the category name.

Allowed categories: Utilities, Food, Transport, Shopping, Entertainment, Health, Other, Income.

Examples:
- salary 5000 -> Income
- water bill 450 -> Utilities
- buy shoes 1200 -> Shopping
- lunch 150 -> Food
- doctor 1000 -> Health
- taxi 80 -> Transport
- netflix 300 -> Entertainment
- electricity 200 -> Utilities

Now classify this expense: {expense}
Category:"""

CATEGORIES = ["Utilities", "Food", "Transport", "Shopping", "Entertainment", "Health", "Other", "Income"]


class GenerationEngine(ABC):
    @abstractmethod
    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> str:
        raise NotImplementedError

    async def stream(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> AsyncIterator[str]:
        text = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        # A category is usually one token, but stream chars to exercise client streaming.
        for ch in text:
            yield ch
            await asyncio.sleep(0)


def latest_user_text(messages: list[ChatMessage]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.text().strip()
    return ""


class RuleBasedCategorizer(GenerationEngine):
    """Tiny local engine for smoke tests; production should use VLLMEngine."""

    patterns: list[tuple[str, list[str]]] = [
        ("Income", ["salary", "bonus", "freelance", "payroll", "income", "deposit", "sweldo"]),
        ("Utilities", ["electricity", "water bill", "meralco", "wifi", "internet", "phone bill", "data plan", "rent", "utility"]),
        ("Food", ["lunch", "dinner", "breakfast", "grocer", "jollibee", "mcdo", "mcdonald", "starbucks", "pad krapao", "ผัด", "essen", "food", "grab food", "restaurant", "meal"]),
        ("Transport", ["taxi", "grab", "angkas", "bus", "train", "lrt", "mrt", "gasoline", "gas ", "fuel", "plane ticket", "flight"]),
        ("Shopping", ["shoes", "shirt", "uniqlo", "lazada", "shopee", "amazon", "book", "jacket", "online store"]),
        ("Entertainment", ["netflix", "spotify", "movie", "cinema", "concert", "steam", "game", "ticket"]),
        ("Health", ["doctor", "pharmacy", "medicine", "hospital", "dental", "dentist", "gym", "clinic", "vet"]),
    ]

    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> str:
        text = latest_user_text(messages).lower()
        # If user sent a full prompt, classify the text after the final marker.
        for marker in ["now classify this expense:", "classify:", "expense:"]:
            if marker in text:
                text = text.split(marker)[-1].strip()
        text = re.sub(r"category:\s*$", "", text).strip()

        for category, needles in self.patterns:
            if any(n in text for n in needles):
                return category
        return "Other"


class VLLMEngine(GenerationEngine):
    def __init__(self) -> None:
        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("vLLM is not installed. Run `pip install -e '.[vllm]'`.") from exc

        self.SamplingParams = SamplingParams
        model = os.environ.get("VLLM_MODEL")
        if not model:
            raise RuntimeError("Set VLLM_MODEL when ENGINE=vllm")

        args = AsyncEngineArgs(
            model=model,
            dtype=os.environ.get("VLLM_DTYPE", "auto"),
            max_model_len=int(os.environ.get("MAX_MODEL_LEN", "4096")),
            gpu_memory_utilization=float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.90")),
        )
        self.engine = AsyncLLMEngine.from_engine_args(args)

    async def _render_prompt(self, messages: list[ChatMessage]) -> str:
        tokenizer = await self.engine.get_tokenizer()
        dict_messages = [{"role": m.role, "content": m.text()} for m in messages]
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(dict_messages, tokenize=False, add_generation_prompt=True)
        # Fallback generic prompt.
        rendered = []
        for m in messages:
            rendered.append(f"{m.role.upper()}: {m.text()}")
        rendered.append("ASSISTANT:")
        return "\n".join(rendered)

    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> str:
        out = ""
        async for chunk in self.stream(messages, temperature=temperature, max_tokens=max_tokens):
            out += chunk
        return out.strip()

    async def stream(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> AsyncIterator[str]:
        prompt = await self._render_prompt(messages)
        sampling = self.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["\n", "<|eot_id|>", "<|end_of_text|>"],
        )
        previous = ""
        request_id = str(uuid.uuid4())
        async for output in self.engine.generate(prompt, sampling, request_id=request_id):
            text = output.outputs[0].text
            delta = text[len(previous):]
            previous = text
            if delta:
                yield delta


def build_engine() -> GenerationEngine:
    engine = os.environ.get("ENGINE", "rule").lower()
    if engine == "vllm":
        return VLLMEngine()
    return RuleBasedCategorizer()


def now_ms() -> int:
    return int(time.time() * 1000)
