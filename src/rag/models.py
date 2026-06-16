from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from src.config import get_settings


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "llama3.2": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = PRICING.get(model, {"input": 0.0, "output": 0.0})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


class LLMClient:
    def __init__(self):
        self.settings = get_settings()

    def generate(
        self,
        prompt: str,
        system: str = "",
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        provider = provider or self.settings.default_model_provider
        model = model or self.settings.default_model

        start = time.perf_counter()
        if provider == "openai":
            result = self._openai(prompt, system, model, temperature)
        elif provider == "anthropic":
            result = self._anthropic(prompt, system, model, temperature)
        elif provider == "ollama":
            result = self._ollama(prompt, system, model, temperature)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        latency_ms = (time.perf_counter() - start) * 1000
        result.latency_ms = latency_ms
        result.cost_usd = estimate_cost(
            model, result.input_tokens, result.output_tokens
        )
        return result

    def _openai(self, prompt: str, system: str, model: str, temperature: float) -> LLMResponse:
        from openai import OpenAI

        if not self.settings.openai_api_key:
            return self._mock_response("openai", model, prompt, system)

        client = OpenAI(api_key=self.settings.openai_api_key)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            provider="openai",
            model=model,
            latency_ms=0,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cost_usd=0,
        )

    def _anthropic(self, prompt: str, system: str, model: str, temperature: float) -> LLMResponse:
        from anthropic import Anthropic

        if not self.settings.anthropic_api_key:
            return self._mock_response("anthropic", model, prompt, system)

        client = Anthropic(api_key=self.settings.anthropic_api_key)
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 1024,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system

        resp = client.messages.create(**kwargs)
        text = "".join(
            block.text for block in resp.content if hasattr(block, "text")
        )
        return LLMResponse(
            text=text,
            provider="anthropic",
            model=model,
            latency_ms=0,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cost_usd=0,
        )

    def _ollama(self, prompt: str, system: str, model: str, temperature: float) -> LLMResponse:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{self.settings.ollama_base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": full_prompt,
                        "stream": False,
                        "options": {"temperature": temperature},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data.get("response", "")
                eval_count = data.get("eval_count", 0)
                prompt_eval = data.get("prompt_eval_count", 0)
        except Exception:
            return self._mock_response("ollama", model, prompt, system)

        return LLMResponse(
            text=text,
            provider="ollama",
            model=model,
            latency_ms=0,
            input_tokens=prompt_eval,
            output_tokens=eval_count,
            cost_usd=0,
        )

    def _mock_response(
        self, provider: str, model: str, prompt: str, system: str
    ) -> LLMResponse:
        import re

        question = ""
        context = ""
        if "Question:" in prompt:
            parts = prompt.split("Question:")
            context = parts[0].replace("Context:", "").strip()
            question = parts[1].split("Answer")[0].strip()

        question_words = set(re.findall(r"\w+", question.lower()))
        sentences: list[str] = []
        citations: list[str] = []

        for block in context.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            source_match = re.match(r"\[([^\]]+)\]\s*(.*)", block, re.DOTALL)
            if source_match:
                source_tag = source_match.group(1)
                body = source_match.group(2)
                citations.append(source_tag)
            else:
                source_tag = "unknown"
                body = block

            for sent in re.split(r"(?<=[.!?])\s+", body):
                sent = sent.strip()
                if not sent or len(sent) < 20:
                    continue
                sent_words = set(re.findall(r"\w+", sent.lower()))
                overlap = len(question_words & sent_words)
                if overlap >= 1 or any(w in sent.lower() for w in question_words if len(w) > 4):
                    sentences.append(f"{sent} [{source_tag}]")

        if not sentences:
            for block in context.split("\n\n")[:3]:
                source_match = re.match(r"\[([^\]]+)\]\s*(.*)", block.strip(), re.DOTALL)
                if source_match:
                    citations.append(source_match.group(1))
                    sentences.append(f"{source_match.group(2)[:200]} [{source_match.group(1)}]")

        answer_body = " ".join(sentences[:3]) if sentences else context[:300]
        if question and answer_body:
            text = f"Regarding your question: {answer_body}"
        else:
            text = answer_body.strip()
        tokens_in = len((system + prompt).split())
        tokens_out = len(text.split())
        return LLMResponse(
            text=text,
            provider=provider,
            model=model,
            latency_ms=0,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=0,
        )
