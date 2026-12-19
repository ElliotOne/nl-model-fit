"""Microsoft Foundry through its OpenAI-compatible /openai/v1/ endpoint.

Retries, timeouts and authentication live here, in code you can read, rather than inside an SDK.
A provider error (throttling that never clears, a timeout, a 500) is recorded as an error, not as
a wrong answer: it counts against the model's error rate, never its quality.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from .domain import ProviderSpec, Usage

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60.0


class ProviderReply(BaseModel):
    status: str  # "ok" or "error"
    http_status: int | None = None
    text: str | None = None
    refusal: str | None = None
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float | None = None
    attempts: int = 0
    error: str | None = None
    blocked: bool = False  # the content filter refused the prompt or the completion


class ChatProvider(Protocol):
    async def complete(self, body: dict[str, Any]) -> ProviderReply: ...


class TokenSource(Protocol):
    async def header(self) -> dict[str, str]: ...


class KeyAuth:
    def __init__(self, env_name: str, environ: Mapping[str, str]) -> None:
        key = environ.get(env_name)
        if not key:
            raise ProviderConfigError(f"auth is 'key' but {env_name} is not set")
        self._key = key

    async def header(self) -> dict[str, str]:
        return {"api-key": self._key}


class EntraAuth:
    """Microsoft Entra ID token from DefaultAzureCredential (az login, managed identity, ...)."""

    def __init__(self, scope: str, credential: Any | None = None) -> None:
        if credential is None:
            from azure.identity import DefaultAzureCredential

            credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
        self._credential = credential
        self._scope = scope
        self._token: str | None = None
        self._expires_on = 0.0
        self._lock = asyncio.Lock()

    async def header(self) -> dict[str, str]:
        async with self._lock:
            if self._token is None or time.time() > self._expires_on - 300:
                token = await asyncio.to_thread(self._credential.get_token, self._scope)
                self._token, self._expires_on = token.token, float(token.expires_on)
        return {"Authorization": f"Bearer {self._token}"}


class ProviderConfigError(Exception):
    pass


def make_auth(spec: ProviderSpec, environ: Mapping[str, str], credential: Any | None = None) -> TokenSource:
    if spec.auth == "key":
        return KeyAuth(spec.api_key_env, environ)
    return EntraAuth(spec.token_scope, credential)


def retry_delay(attempt: int, headers: Mapping[str, str], rng: random.Random) -> float:
    """Honour the service's own Retry-After when it sends one; otherwise back off exponentially."""
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = headers.get(name)
        if raw:
            try:
                return min(MAX_BACKOFF_SECONDS, max(0.0, float(raw) * scale))
            except ValueError:
                pass
    return min(MAX_BACKOFF_SECONDS, 2.0 ** (attempt - 1)) + rng.uniform(0, 0.5)


class FoundryProvider:
    def __init__(
        self,
        spec: ProviderSpec,
        auth: TokenSource,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._spec = spec
        self._auth = auth
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(spec.timeout_seconds, connect=15.0))
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._url = spec.endpoint + "chat/completions"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(self, body: dict[str, Any]) -> ProviderReply:
        attempts = 0
        last_error = "no attempt made"
        last_status: int | None = None
        while attempts <= self._spec.max_retries:
            attempts += 1
            started = time.perf_counter()
            headers: Mapping[str, str] = {}
            try:
                auth_header = await self._auth.header()
                response = await self._client.post(self._url, json=body, headers={**auth_header, "Content-Type": "application/json"})
            except httpx.TimeoutException:
                last_error, last_status = f"timed out after {self._spec.timeout_seconds:.0f}s", None
            except httpx.TransportError as exc:
                last_error, last_status = f"network error: {type(exc).__name__}", None
            except Exception as exc:  # credential failures and the like are not retryable
                return ProviderReply(status="error", attempts=attempts, error=f"{type(exc).__name__}: {exc}")
            else:
                latency_ms = (time.perf_counter() - started) * 1000
                if response.status_code == 200:
                    return _parse_success(response, latency_ms, attempts)
                last_status = response.status_code
                last_error = _error_message(response)
                headers = response.headers
                if (categories := _content_filter_categories(response)) is not None:
                    detail = f" ({', '.join(categories)})" if categories else ""
                    return ProviderReply(status="error", blocked=True, http_status=last_status, attempts=attempts,
                                         latency_ms=latency_ms, error=f"blocked by the content filter{detail}")
                if response.status_code not in RETRYABLE_STATUS:
                    return ProviderReply(status="error", http_status=last_status, attempts=attempts, error=last_error, latency_ms=latency_ms)
            if attempts <= self._spec.max_retries:
                await self._sleep(retry_delay(attempts, headers, self._rng))
        return ProviderReply(status="error", http_status=last_status, attempts=attempts, error=f"gave up after {attempts} attempts: {last_error}")


def _parse_success(response: httpx.Response, latency_ms: float, attempts: int) -> ProviderReply:
    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        if choice.get("finish_reason") == "content_filter":
            categories = sorted(k for k, v in (choice.get("content_filter_results") or {}).items() if isinstance(v, dict) and v.get("filtered"))
            detail = f" ({', '.join(categories)})" if categories else ""
            return ProviderReply(status="error", blocked=True, http_status=200, latency_ms=latency_ms, attempts=attempts,
                                 error=f"completion blocked by the content filter{detail}")
        return ProviderReply(
            status="ok",
            http_status=200,
            text=message.get("content"),
            refusal=message.get("refusal"),
            finish_reason=choice.get("finish_reason"),
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                cached_input_tokens=int(prompt_details.get("cached_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
            ),
            latency_ms=latency_ms,
            attempts=attempts,
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return ProviderReply(status="error", http_status=200, attempts=attempts, error=f"unexpected response shape: {exc}")


def _content_filter_categories(response: httpx.Response) -> list[str] | None:
    """None if this is not a content filter block; otherwise the categories that were filtered."""
    try:
        err = response.json().get("error") or {}
    except (ValueError, AttributeError):
        return None
    inner = err.get("innererror") or {}
    if err.get("code") != "content_filter" and inner.get("code") != "ResponsibleAIPolicyViolation":
        return None
    results = inner.get("content_filter_result") or {}
    return sorted(k for k, v in results.items() if isinstance(v, dict) and v.get("filtered"))


def _error_message(response: httpx.Response) -> str:
    try:
        err = response.json().get("error") or {}
        code = err.get("code") or ""
        message = (err.get("message") or "").strip()
        text = f"{code}: {message}" if code else message
    except (ValueError, AttributeError):
        text = response.text[:200]
    return f"HTTP {response.status_code} {text}".strip()[:300]


class ReplyCache:
    """Successful replies on disk, keyed by the request hash. Delete the folder to start fresh."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def _path(self, key: str) -> Path:
        return self._folder / key[:2] / f"{key}.json"

    def get(self, key: str) -> ProviderReply | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return ProviderReply.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def put(self, key: str, reply: ProviderReply) -> None:
        if reply.status != "ok":
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(reply.model_dump_json(), encoding="utf-8")
        tmp.replace(path)


def request_key(endpoint: str, body: dict[str, Any], rep: int) -> str:
    """Repetition is part of the key, so three repetitions are three real calls, not one cached reply."""
    from .domain import canonical_hash

    return canonical_hash({"endpoint": endpoint, "body": body, "rep": rep})


def body_preview(body: dict[str, Any]) -> str:
    return json.dumps(body, ensure_ascii=False, indent=2)
