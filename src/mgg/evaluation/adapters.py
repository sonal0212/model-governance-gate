"""Model adapters.

`MockAdapter` is the default: a deterministic, offline stand-in for an LLM so the
whole governance workflow (and CI) runs without API keys. It solves the synthetic
tasks with simple rules and injects a configurable, hash-seeded error rate, so
different mock "models" score differently but reproducibly.

`OpenAICompatibleAdapter` and `AnthropicAdapter` call real providers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from mgg.errors import ConfigError


@dataclass(frozen=True)
class CompletionRequest:
    prompt: str
    task: str
    # Raw case inputs. Real adapters only use `prompt`; the mock reads these
    # directly so it never has to parse its own prompt template.
    fields: Mapping[str, str] = field(default_factory=dict)
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class Completion:
    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float


class ModelAdapter(Protocol):
    def complete(self, request: CompletionRequest) -> Completion: ...


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def _unit(*parts: str) -> float:
    """Deterministic pseudo-random number in [0, 1) derived from the inputs."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# --------------------------------------------------------------------------- mock


@dataclass(frozen=True)
class MockProfile:
    error_rate: float
    base_latency_ms: float
    usd_per_1k_input: float
    usd_per_1k_output: float


MOCK_PROFILES: dict[str, MockProfile] = {
    "mock-fin-base": MockProfile(0.05, 380.0, 0.0005, 0.0015),
    "mock-fin-pro": MockProfile(0.0, 520.0, 0.003, 0.015),
    "mock-fin-lite": MockProfile(0.30, 90.0, 0.0001, 0.0004),
    "mock-fin-slow": MockProfile(0.0, 2600.0, 0.003, 0.015),
}

_POSITIVE = {
    "beat",
    "beats",
    "raise",
    "raises",
    "raised",
    "record",
    "upgrade",
    "upgrades",
    "surge",
    "surges",
    "jump",
    "jumps",
    "exceed",
    "exceeds",
    "outperform",
    "strong",
    "growth",
    "expands",
    "approval",
    "wins",
}
_NEGATIVE = {
    "miss",
    "misses",
    "cut",
    "cuts",
    "downgrade",
    "downgrades",
    "plunge",
    "plunges",
    "falls",
    "loss",
    "default",
    "warns",
    "warning",
    "probe",
    "lawsuit",
    "layoffs",
    "slumps",
    "impairment",
    "delays",
    "breach",
    "contagion",
    "selloff",
}
_ORDINAL_QUARTER = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}
_QA_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("coupon",), r"coupon (?:rate )?of ([\d.]+%)"),
    (("mature", "maturity"), r"matur\w* (?:in |on )?([A-Z][a-z]+ \d{4})"),
    (("rating", "rated"), r"(?:rated|rating of) ([A-D]{1,3}[+-]?)"),
    (("dividend",), r"dividend of (\$[\d.]+)"),
    (("chief executive", "ceo"), r"(?:chief executive|CEO),? ([A-Z][a-z]+ [A-Z][a-z]+)"),
    (("headquartered", "headquarters"), r"headquartered in ([A-Z][a-z]+(?: [A-Z][a-z]+)?)"),
    (("how much", "size", "raise"), r"(\$[\d.]+ (?:million|billion))"),
)


class MockAdapter:
    """Deterministic offline model. Same inputs always give the same outputs."""

    def __init__(self, model_id: str) -> None:
        if model_id not in MOCK_PROFILES:
            known = ", ".join(sorted(MOCK_PROFILES))
            raise ConfigError(f"unknown mock model '{model_id}'; known: {known}")
        self.model_id = model_id
        self.profile = MOCK_PROFILES[model_id]

    def complete(self, request: CompletionRequest) -> Completion:
        seed = json.dumps(dict(request.fields), sort_keys=True)
        wrong = _unit(self.model_id, "error", seed) < self.profile.error_rate
        if request.task == "classification":
            text = self._classify(request.fields["text"], request.labels, wrong)
        elif request.task == "extraction":
            text = self._extract(request.fields["text"], request.prompt, wrong)
        elif request.task == "qa":
            text = self._answer(request.fields["context"], request.fields["question"], wrong)
        else:
            raise ConfigError(f"mock adapter does not support task '{request.task}'")

        input_tokens = estimate_tokens(request.prompt)
        output_tokens = estimate_tokens(text)
        jitter = 0.85 + 0.3 * _unit(self.model_id, "latency", seed)
        latency = self.profile.base_latency_ms * jitter + 0.5 * output_tokens
        cost = (
            input_tokens / 1000 * self.profile.usd_per_1k_input
            + output_tokens / 1000 * self.profile.usd_per_1k_output
        )
        return Completion(text, round(latency, 2), input_tokens, output_tokens, cost)

    @staticmethod
    def _classify(text: str, labels: tuple[str, ...], wrong: bool) -> str:
        words = re.findall(r"[a-z]+", text.lower())
        score = sum(w in _POSITIVE for w in words) - sum(w in _NEGATIVE for w in words)
        label = "positive" if score > 0 else "negative" if score < 0 else "neutral"
        if wrong and labels:
            label = (
                labels[(labels.index(label) + 1) % len(labels)] if label in labels else labels[0]
            )
        return label

    @staticmethod
    def _extract(text: str, prompt: str, wrong: bool) -> str:
        result: dict[str, Any] = {}
        if m := re.search(r"((?:[A-Z][\w&.-]*\s)+)\(([A-Z]{2,5})\)", text):
            result["company"] = m.group(1).strip()
            result["ticker"] = m.group(2)
        if m := re.search(r"\b(Q[1-4])\s+(?:of\s+)?(?:fiscal\s+)?(\d{4})\b", text):
            result["period"] = f"{m.group(1)} {m.group(2)}"
        elif m := re.search(r"\b(first|second|third|fourth) quarter of (?:fiscal )?(\d{4})", text):
            result["period"] = f"{_ORDINAL_QUARTER[m.group(1)]} {m.group(2)}"
        if m := re.search(r"revenue[^$]{0,30}\$([\d,.]+)\s*(billion|million|bn|m)\b", text):
            amount = float(m.group(1).replace(",", ""))
            result["revenue_musd"] = round(
                amount * (1000 if m.group(2) in ("billion", "bn") else 1), 2
            )
        if wrong and "revenue_musd" in result:
            result["revenue_musd"] = round(result["revenue_musd"] * 10, 2)
        payload = json.dumps(result)
        # The mock only emits bare JSON when the prompt explicitly asks for it,
        # which is how prompt regressions show up as schema-validity failures.
        if "JSON" not in prompt:
            return f"Sure! Here are the extracted details: {payload}"
        return payload

    @staticmethod
    def _answer(context: str, question: str, wrong: bool) -> str:
        if wrong:
            return "The context does not say."
        q = question.lower()
        for keywords, pattern in _QA_RULES:
            if any(k in q for k in keywords) and (m := re.search(pattern, context)):
                return m.group(1)
        return "unknown"


# ------------------------------------------------------------------ real providers


class OpenAICompatibleAdapter:
    """Any /chat/completions endpoint (OpenAI, Azure OpenAI, vLLM, Ollama, ...)."""

    def __init__(self, model_id: str, params: Mapping[str, Any]) -> None:
        self.model_id = model_id
        self.params = dict(params)
        self.base_url = self.params.pop("base_url", None) or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.price_in = float(self.params.pop("usd_per_1k_input", 0.0))
        self.price_out = float(self.params.pop("usd_per_1k_output", 0.0))

    def complete(self, request: CompletionRequest) -> Completion:
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": request.prompt}],
            **self.params,
        }
        started = time.perf_counter()
        response = httpx.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60.0,
        )
        response.raise_for_status()
        latency = (time.perf_counter() - started) * 1000
        data = response.json()
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", estimate_tokens(request.prompt)))
        tokens_out = int(usage.get("completion_tokens", estimate_tokens(text)))
        cost = tokens_in / 1000 * self.price_in + tokens_out / 1000 * self.price_out
        return Completion(text, latency, tokens_in, tokens_out, cost)


class AnthropicAdapter:
    """Anthropic Messages API. Install with `pip install model-governance-gate[anthropic]`.

    Server-side model fallbacks are deliberately not enabled: an evaluation must
    measure the exact model that was registered, so a refusal is scored as a
    failed case rather than silently answered by a different model.
    """

    def __init__(self, model_id: str, params: Mapping[str, Any]) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ConfigError("install the 'anthropic' extra to use provider=anthropic") from exc
        self.client = anthropic.Anthropic()
        self.model_id = model_id
        self.params = dict(params)
        self.max_tokens = int(self.params.pop("max_tokens", 1024))
        self.price_in = float(self.params.pop("usd_per_1k_input", 0.0))
        self.price_out = float(self.params.pop("usd_per_1k_output", 0.0))

    def complete(self, request: CompletionRequest) -> Completion:  # pragma: no cover - network
        started = time.perf_counter()
        message = self.client.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": request.prompt}],
            **self.params,
        )
        latency = (time.perf_counter() - started) * 1000
        if message.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(block.text for block in message.content if block.type == "text")
        tokens_in = message.usage.input_tokens
        tokens_out = message.usage.output_tokens
        cost = tokens_in / 1000 * self.price_in + tokens_out / 1000 * self.price_out
        return Completion(text, latency, tokens_in, tokens_out, cost)


def build_adapter(
    provider: str, model_id: str, params: Mapping[str, Any] | None = None
) -> ModelAdapter:
    params = params or {}
    if provider == "mock":
        return MockAdapter(model_id)
    if provider == "openai":
        return OpenAICompatibleAdapter(model_id, params)
    if provider == "anthropic":
        return AnthropicAdapter(model_id, params)
    raise ConfigError(f"unknown provider '{provider}' (expected mock, openai or anthropic)")
