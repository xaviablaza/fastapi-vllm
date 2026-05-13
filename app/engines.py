from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import AsyncIterator

from .schemas import ChatMessage


def count_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English/Latin text."""
    return max(1, (len(text) + 3) // 4)


class GenerationResult:
    def __init__(self, text: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


CATEGORY_SYSTEM_PROMPT = """You categorize financial entries into expense or income categories.

STRICT OUTPUT RULE: Reply with ONLY the category tag. No quotes, no arrows, no explanations, no extra text.

Expense categories (prefix with e|): Food, Coffee, Transport, Shopping, Car Payment, Subscriptions, Mortgage, Internet, Others
Income categories (prefix with i|): Salary, Bonus, Commission, Investment, Business, Freelance, Gifts, Others

When unsure or unrecognized, default to e|Others.

The model should handle both English and Thai inputs. Examples of CORRECT output format:
- salary 5000 -> i|Salary
- bonus 1000 -> i|Bonus
- freelance project 300 -> i|Freelance
- business revenue 500 -> i|Business
- stock dividends -> i|Investment
- lunch 150 -> e|Food
- starbucks coffee -> e|Coffee
- taxi 80 -> e|Transport
- grab ride -> e|Transport
- buy shoes -> e|Shopping
- book -> e|Shopping
- paper -> e|Shopping
- netflix subscription -> e|Subscriptions
- car payment 500 -> e|Car Payment
- mortgage -> e|Mortgage
- wifi bill -> e|Internet
- Fortune Telling Business 300 -> i|Business
- Fortune Telling -> e|Others
- random unknown thing -> e|Others

Thai examples:
- ข้าว 50 -> e|Food
- ซูชิ 457 -> e|Food
- กระเป๋า 123 -> e|Shopping
- ทีวี 555 -> e|Shopping
- ค่าขี่ม้า 777 -> e|Entertainment
- สวนสนุก 518 -> e|Entertainment
- เลเซอร์หน้า 333 -> e|Health

For multi-line input, output one line per item in the format ITEM_NAME|e|Category or ITEM_NAME|i|Category.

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
    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> GenerationResult:
        raise NotImplementedError

    async def stream(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> AsyncIterator[str | dict]:
        result = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        for ch in result.text:
            yield ch
            await asyncio.sleep(0)
        yield {"usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        }}


def render_prompt(messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for m in messages:
        if m.role == "system":
            parts.append(f"System: {m.text()}")
        elif m.role == "user":
            parts.append(f"User: {m.text()}")
        elif m.role == "assistant":
            parts.append(f"Assistant: {m.text()}")
    return "\n".join(parts)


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
        ("e|Food", ["lunch", "dinner", "breakfast", "grocer", "jollibee", "mcdo", "mcdonald", "pad krapao", "ผัด", "essen", "meal", "restaurant", "sinigang", "adobo", "sisig", "food", "ข้าว", "ซูชิ", "ป๊อปคอร์น", "อาหาร", "ร้านอาหาร", "มื้อเที่ยง", "มื้อเย็น", "มื้อเช้า", "ก๋วยเตี๋ยว", "ส้มตำ"]),
        ("e|Coffee", ["coffee", "starbucks", "cafe", "latte", "espresso", "kapeng", "กาแฟ", "คาเฟ่", "ลาเต้"]),
        ("e|Transport", ["taxi", "angkas", "bus", "train", "lrt", "mrt", "fuel", "gasoline", "uber", "commute", "grab ride", "grab car", "grab bike", "plane ticket", "แท็กซี่", "รถเมล์", "รถไฟ", "รถไฟฟ้า", "น้ำมัน", "เดินทาง", "ตั๋วเครื่องบิน", "ค่าเดินทาง"]),
        ("e|Shopping", ["shoes", "shirt", "uniqlo", "lazada", "shopee", "amazon", "book", "paper", "jacket", "online store", "buy", "purchase", "shopping", "earrings", "necklace", "bag", "bracelet", "กระเป๋า", "รองเท้า", "เสื้อ", "ลาซาด้า", "ช้อปปี้", "ซื้อ", "ช้อป", "ตาข่าย", "ที่แขวนเสื้อ", "ทีวี", "เตารีด", "ตู้เสื้อผ้า", "ทิชชู่", "ผ้าเช็ดตัว", "ตู้เย็น", "เคสมือถือ", "เครื่องใช้ไฟฟ้า", "เฟอร์นิเจอร์"]),
        ("e|Car Payment", ["car payment", "car loan", "auto loan", "ค่ารถ", "ผ่อนรถ"]),
        ("e|Subscriptions", ["netflix", "spotify", "subscription", "membership", "monthly fee", "disney", "hbo", "prime", "เน็ตฟลิกซ์", "สปอติฟาย", "สมัครสมาชิก", "ค่าสมาชิกรายเดือน"]),
        ("e|Mortgage", ["mortgage", "housing loan", "home loan", "ผ่อนบ้าน", "ค่าบ้าน"]),
        ("e|Internet", ["wifi", "internet", "broadband", "data plan", "globe", "pldt", "converge", "เน็ต", "อินเทอร์เน็ต", "ไวไฟ", "ค่าเน็ต"]),
        ("e|Health", ["psychiatrist", "doctor", "medicine", "medical", "hospital", "clinic", "therapy", "counseling", "หมอ", "โรงพยาบาล", "คลินิก", "ยา", "เลเซอร์", "ทำฟัน", "นวด", "สปา", "รักษา"]),
        ("e|Education", ["tuition", "school", "course", "class", "university", "college", "education", "textbook", "printing cost", "ค่าเทอม", "โรงเรียน", "คอร์ส", "มหาวิทยาลัย", "เรียน", "หนังสือเรียน", "ค่าพิมพ์"]),
        ("e|Entertainment", ["movie", "cinema", "concert", "game", "arcade", "amusement", "theme park", "horse riding", "หนัง", "ภาพยนตร์", "คอนเสิร์ต", "เกม", "สวนสนุก", "ค่าขี่ม้า", "โบว์ลิ่ง", "คาราโอเกะ", "เที่ยว"]),
    ]

    def _categorize_single(self, text: str) -> str:
        text_lower = text.lower()
        for category, needles in self.patterns:
            if any(n in text_lower for n in needles):
                return category
        return "e|Others"

    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> GenerationResult:
        text = latest_user_text(messages).strip()
        # If user sent a full prompt, classify the text after the final marker.
        for marker in ["now classify this entry:", "classify:", "entry:", "expense:"]:
            if marker in text.lower():
                text = text.split(marker)[-1].strip()
        text = re.sub(r"tag:\s*$", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"category:\s*$", "", text, flags=re.IGNORECASE).strip()

        lines = [line.strip() for line in text.split("\n") if line.strip()]
        
        if len(lines) <= 1:
            # Single item - return simple tag
            result = self._categorize_single(text)
            prompt = render_prompt(messages)
            return GenerationResult(
                text=result,
                prompt_tokens=count_tokens(prompt),
                completion_tokens=count_tokens(result),
            )
        
        # Multi-line: categorize each line
        results = []
        for line in lines:
            item_name = line
            # Remove price/amount for matching if present
            match_text = re.sub(r'[\d,]+(?:\.\d+)?\s*$', '', line).strip()
            if not match_text:
                match_text = line
            category = self._categorize_single(match_text)
            results.append(f"{item_name}|{category}")
        
        result_text = "\n".join(results)
        prompt = render_prompt(messages)
        return GenerationResult(
            text=result_text,
            prompt_tokens=count_tokens(prompt),
            completion_tokens=count_tokens(result_text),
        )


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

    async def generate(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> GenerationResult:
        prompt = await self._render_prompt(messages)
        sampling = self.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["\n", "<|eot_id|>", "<|end_of_text|>"],
        )
        request_id = str(uuid.uuid4())
        outputs = []
        async for output in self.engine.generate(prompt, sampling, request_id=request_id):
            outputs.append(output)
        final = outputs[-1]
        text = final.outputs[0].text.strip()
        prompt_tokens = len(final.prompt_token_ids)
        completion_tokens = len(final.outputs[0].token_ids)
        return GenerationResult(text=text, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)

    async def stream(self, messages: list[ChatMessage], temperature: float, max_tokens: int) -> AsyncIterator[str | dict]:
        prompt = await self._render_prompt(messages)
        sampling = self.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=["\n", "<|eot_id|>", "<|end_of_text|>"],
        )
        previous = ""
        request_id = str(uuid.uuid4())
        final_output = None
        async for output in self.engine.generate(prompt, sampling, request_id=request_id):
            text = output.outputs[0].text
            delta = text[len(previous):]
            previous = text
            final_output = output
            if delta:
                yield delta
        if final_output is not None:
            prompt_tokens = len(final_output.prompt_token_ids)
            completion_tokens = len(final_output.outputs[0].token_ids)
            yield {"usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }}


def build_engine() -> GenerationEngine:
    engine = os.environ.get("ENGINE", "rule").lower()
    if engine == "vllm":
        return VLLMEngine()
    return RuleBasedCategorizer()


def now_ms() -> int:
    return int(time.time() * 1000)
