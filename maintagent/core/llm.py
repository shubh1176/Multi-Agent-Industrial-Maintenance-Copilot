"""LLM + embedding clients.

Providers:
- ``ollama``  local models (default; works fully offline)
- ``openai``  any OpenAI-compatible endpoint (optional, for faster demos)
- ``fake``    deterministic stand-in used by tests and when no model is available

All chat calls can request structured output with a JSON schema, which small local
models follow far more reliably than free-form instructions.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from typing import Any, Callable, Protocol

import httpx
import numpy as np

from maintagent.config import get_settings

log = logging.getLogger(__name__)
EMBED_DIM_FAKE = 384


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def chat(
        self,
        messages: list[dict],
        schema: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        images: list[bytes] | None = None,
        model: str | None = None,
    ) -> Any: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def available(self) -> bool: ...


def _parse_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError(f"model did not return valid JSON: {text[:200]!r}")


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        m = m[None, :]
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


class OllamaLLM:
    def __init__(self, base_url: str, model: str, embed_model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.name = f"ollama:{model}"
        self._client = httpx.Client(timeout=timeout)

    def available(self) -> bool:
        try:
            return self._client.get(f"{self.base_url}/api/version", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def installed_models(self) -> list[str]:
        try:
            r = self._client.get(f"{self.base_url}/api/tags", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except httpx.HTTPError:
            return []

    def chat(self, messages, schema=None, temperature=0.0, max_tokens=800, images=None, model=None):
        msgs = [dict(m) for m in messages]
        if images:
            msgs[-1]["images"] = [base64.b64encode(b).decode() for b in images]
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": msgs,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        if schema:
            payload["format"] = schema
        try:
            r = self._client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"ollama chat failed: {e}") from e
        content = r.json()["message"]["content"]
        return _parse_json(content) if schema else re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        out = []
        for i in range(0, len(texts), 32):
            batch = [t[:6000] for t in texts[i : i + 32]]
            try:
                r = self._client.post(
                    f"{self.base_url}/api/embed", json={"model": self.embed_model, "input": batch}
                )
                r.raise_for_status()
            except httpx.HTTPError as e:
                raise LLMError(f"ollama embed failed: {e}") from e
            out.extend(r.json()["embeddings"])
        return _normalize(np.array(out))


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, embed_model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.name = f"openai:{model}"
        self._client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def available(self) -> bool:
        return True

    def chat(self, messages, schema=None, temperature=0.0, max_tokens=800, images=None, model=None):
        msgs = [dict(m) for m in messages]
        if images:
            parts: list[dict] = [{"type": "text", "text": msgs[-1]["content"]}]
            for b in images:
                parts.append(
                    {"type": "image_url",
                     "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                )
            msgs[-1]["content"] = parts
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": schema},
            }
        try:
            r = self._client.post(f"{self.base_url}/chat/completions", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"chat failed: {e}") from e
        content = r.json()["choices"][0]["message"]["content"]
        return _parse_json(content) if schema else content

    def embed(self, texts: list[str]) -> np.ndarray:
        r = self._client.post(f"{self.base_url}/embeddings", json={"model": self.embed_model, "input": texts})
        r.raise_for_status()
        return _normalize(np.array([d["embedding"] for d in r.json()["data"]]))


def _default_for(schema: dict) -> Any:
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        return {k: _default_for(v) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return []
    if t == "string":
        return ""
    if t in ("number", "integer"):
        return 0
    if t == "boolean":
        return False
    return None


class FakeLLM:
    """Deterministic offline stand-in.

    ``responder(messages, schema)`` may return a value to answer a call; returning None
    falls back to a schema-shaped empty answer. Embeddings are a hashed bag of words, so
    lexical similarity still works for retrieval in tests.
    """

    name = "fake"

    def __init__(self, responder: Callable[[list[dict], dict | None], Any] | None = None):
        self.responder = responder
        self.calls: list[dict] = []

    def available(self) -> bool:
        return True

    def chat(self, messages, schema=None, temperature=0.0, max_tokens=800, images=None, model=None):
        self.calls.append({"messages": messages, "schema": schema, "images": bool(images)})
        if self.responder:
            out = self.responder(messages, schema)
            if out is not None:
                return out
        return _default_for(schema) if schema else "OK"

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), EMBED_DIM_FAKE), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                if len(tok) < 3:
                    continue
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                m[i, h % EMBED_DIM_FAKE] += 1.0
        return _normalize(m) if len(texts) else m


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        s = get_settings()
        if s.llm_provider == "fake":
            _llm = FakeLLM()
        elif s.llm_provider == "openai":
            _llm = OpenAICompatLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.embed_model, s.llm_timeout_s)
        else:
            _llm = OllamaLLM(s.llm_base_url, s.llm_model, s.embed_model, s.llm_timeout_s)
    return _llm


def set_llm(llm: LLM | None) -> None:
    global _llm
    _llm = llm
