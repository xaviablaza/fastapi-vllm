from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import AsyncIterator

from .schemas import ChatMessage


CATEGORY_SYSTEM_PROMPT = """You categorize financial entries. First decide if it is income (money coming in) or expense (money going out), then classify it.

Output format: e|CATEGORY for expenses, i|CATEGORY for income.

Expense categories: Food, Coffee, Transport, Shopping, Car Payment, Subscriptions, Mortgage, Internet, Others
Income categories: Salary, Bonus, Commission, Investment, Business, Freelance, Gifts, Others

Rules:
- If you don't recognize the entry, use e|Others or i|Others. When unsure, default to e|Others.
- "Book", "Paper", "Shoes" -> e|Shopping
- "Fortune Telling Business 300" -> i|Business
- "Fortune Telling" -> e|Others

Examples:
- "salary 5000" -> i|Salary
- "bonus 1000" -> i|Bonus
- "freelance project 300" -> i|Freelance
- "business revenue 500" -> i|Business
- "stock dividends" -> i|Investment
- "lunch 150" -> e|Food
- "starbucks coffee" -> e|Coffee
- "taxi 80" -> e|Transport
- "grab ride" -> e|Transport
- "buy shoes" -> e|Shopping
- "book" -> e|Shopping
- "paper" -> e|Shopping
- "netflix subscription" -> e|Subscriptions
- "car payment 500" -> e|Car Payment
- "mortgage" -> e|Mortgage
- "wifi bill" -> e|Internet
- "Fortune Telling Business 300" -> i|Business
- "Fortune Telling" -> e|Others
- "random unknown thing" -> e|Others

Now classify this entry: {expense}
Tag:"""

CATEGORIES = [
    "e|Food", "e|Coffee", "e|Transport", "e|Shopping", "e|Car Payment",
    "e|Subscriptions", "e|Mortgage", "e|Internet", "e|Others",
    "i|Salary", "i|Bonus", "i|Commission", "i|Investment", "i|Business",
    "i|Freelance", "i|Gifts", "i|Others",
]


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
        ("i|Salary", ["salary", "payroll", "sweldo"]),
        ("i|Bonus", ["bonus"]),
        ("i|Commission", ["commission"]),
        ("i|Investment", ["investment", "dividend", "stock", "crypto", "bitcoin"]),
        ("i|Business", ["business", "revenue", "sales", "selling"]),
        ("i|Freelance", ["freelance", "contract", "consulting", "project"]),
        ("i|Gifts", ["gift", "present", "donation received"]),
        ("e|Food", ["lunch", "dinner", "breakfast", "grocer", "jollibee", "mcdo", "mcdonald", "pad krapao", "ผัด", "essen", "meal", "restaurant", "sinigang", "adobo", "sisig", "food"]),
        ("e|Coffee", ["coffee", "starbucks", "cafe", "latte", "espresso", "kapeng"]),
        ("e|Transport", ["taxi", "angkas", "bus", "train", "lrt", "mrt", "fuel", "gasoline", "uber", "commute", "grab ride", "grab car"]),
        ("e|Shopping", ["shoes", "shirt", "uniqlo", "lazada", "shopee", "amazon", "book", "paper", "jacket", "online store", "buy", "purchase", "shopping"]),
        ("e|Car Payment", ["car payment", "car loan", "auto loan"]),
        ("e|Subscriptions", ["netflix", "spotify", "subscription", "membership", "monthly fee", "disney", "hbo", "prime"]),
        ("e|Mortgage", ["mortgage", "housing loan", "home loan"]),
        ("e|Internet", ["wifi", "internet", "broadband", "data plan", "globe", "pldt", "converge"]),
    ]

    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> str:
        text = latest_user_text(messages).lower()
        # If user sent a full prompt, classify the text after the final marker.
        for marker in ["now classify this entry:", "classify:", "entry:", "expense:"]:
            if marker in text:
                text = text.split(marker)[-1].strip()
        text = re.sub(r"tag:\s*$", "", text).strip()
        text = re.sub(r"category:\s*$", "", text).strip()

        for category, needles in self.patterns:
            if any(n in text for n in needles):
                return category
        return "e|Others"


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
