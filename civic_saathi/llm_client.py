"""Provider-neutral LLM client abstraction and Cloudflare Workers AI adapter."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from civic_saathi import config

CLOUDFLARE_CHAT_COMPLETIONS_URL = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
)
CLOUDFLARE_EMBEDDINGS_URL = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
)


class LLMStatusError(RuntimeError):
    """Sanitized HTTP status error without response body or credential details."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Language service returned HTTP {status_code}.")


class LLMClient(Protocol):
    """Minimal chat-completion interface used by Civic Sethu components."""

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str: ...


class CloudflareWorkersAIClient:
    """Single-attempt REST client for Cloudflare Workers AI chat completions."""

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        timeout_seconds: float = 45.0,
        enable_thinking: bool = False,
        http_client: httpx.Client | None = None,
    ) -> None:
        clean_account = account_id.strip()
        clean_token = api_token.strip()
        if not clean_account or not clean_token:
            raise ValueError("Cloudflare Workers AI credentials are not configured.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        self._endpoint = CLOUDFLARE_CHAT_COMPLETIONS_URL.format(
            account_id=clean_account
        )
        self._api_token = clean_token
        self._timeout_seconds = float(timeout_seconds)
        self._enable_thinking = bool(enable_thinking)
        self._http_client = http_client

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Execute one chat completion request and return stripped assistant text."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if not self._enable_thinking:
            # Thinking models (e.g., Gemma 4, GLM 4.7, Qwen 3.8) otherwise spend
            # completion tokens on reasoning_content and leave message.content empty.
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.post(
                        self._endpoint,
                        headers=headers,
                        json=payload,
                    )
        except httpx.TimeoutException as exc:
            raise TimeoutError("Language service request timed out.") from exc
        except httpx.RequestError as exc:
            raise ConnectionError("Could not connect to language service.") from exc

        if response.status_code != 200:
            raise LLMStatusError(response.status_code)

        try:
            body = response.json()
        except ValueError as exc:
            raise ValueError("Language service returned invalid JSON.") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ValueError("Language service returned no choices.")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Language service returned an empty response.")
        return content.strip()


def _l2_normalize(vector: Sequence[Any]) -> list[float]:
    values = [float(item) for item in vector]
    if not values or any(not math.isfinite(item) for item in values):
        raise ValueError("Embedding service returned invalid values.")
    norm = math.sqrt(sum(item * item for item in values))
    if norm <= 0.0:
        raise ValueError("Embedding service returned a zero vector.")
    return [item / norm for item in values]


def embed_texts(
    texts: Sequence[str],
    *,
    model: str | None = None,
    account_id: str | None = None,
    api_token: str | None = None,
    timeout_seconds: float | None = None,
    http_client: httpx.Client | None = None,
) -> list[list[float]]:
    """Generate L2-normalized dense embeddings via Cloudflare Workers AI."""
    if not texts:
        return []
    clean_account = (
        config.CLOUDFLARE_ACCOUNT_ID if account_id is None else account_id
    ).strip()
    clean_token = (
        config.CLOUDFLARE_API_TOKEN if api_token is None else api_token
    ).strip()
    if not clean_account or not clean_token:
        raise ValueError("Cloudflare Workers AI credentials are not configured.")

    selected_model = (model or config.CLOUDFLARE_EMBEDDING_MODEL).strip()
    timeout = (
        config.LLM_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
    )
    endpoint = CLOUDFLARE_EMBEDDINGS_URL.format(
        account_id=clean_account,
        model=selected_model,
    )
    headers = {
        "Authorization": f"Bearer {clean_token}",
        "Content-Type": "application/json",
    }
    payload = {"text": list(texts)}

    try:
        if http_client is not None:
            response = http_client.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        else:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(endpoint, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise TimeoutError("Embedding service request timed out.") from exc
    except httpx.RequestError as exc:
        raise ConnectionError("Could not connect to embedding service.") from exc

    if response.status_code != 200:
        raise LLMStatusError(response.status_code)

    try:
        body = response.json()
    except ValueError as exc:
        raise ValueError("Embedding service returned invalid JSON.") from exc

    result = body.get("result") if isinstance(body, dict) else None
    raw_vectors = result.get("data") if isinstance(result, dict) else None
    if not isinstance(raw_vectors, list) or len(raw_vectors) != len(texts):
        raise ValueError("Embedding service returned an incomplete result.")
    return [_l2_normalize(vector) for vector in raw_vectors]


def create_llm_client(
    *,
    provider: str | None = None,
    account_id: str | None = None,
    api_token: str | None = None,
    timeout_seconds: float | None = None,
    enable_thinking: bool | None = None,
) -> LLMClient:
    """Create the configured AI provider client."""
    selected_provider = (provider or config.AI_PROVIDER).strip().lower()
    if selected_provider == "cloudflare":
        return CloudflareWorkersAIClient(
            account_id=config.CLOUDFLARE_ACCOUNT_ID if account_id is None else account_id,
            api_token=config.CLOUDFLARE_API_TOKEN if api_token is None else api_token,
            timeout_seconds=(
                config.LLM_TIMEOUT_SECONDS
                if timeout_seconds is None
                else timeout_seconds
            ),
            enable_thinking=(
                config.CLOUDFLARE_ENABLE_THINKING
                if enable_thinking is None
                else enable_thinking
            ),
        )
    raise ValueError(f"Unsupported AI provider: {selected_provider!r}")


def _exception_chain(error: Exception) -> list[Exception]:
    chain: list[Exception] = []
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        cause = current.__cause__ or current.__context__
        if isinstance(cause, Exception):
            pending.append(cause)
    return chain


def _status_code(error: Exception) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
        if isinstance(candidate, str) and candidate.isdigit():
            return int(candidate)
    return None


def llm_error_category(error: Exception) -> str:
    """Classify provider exceptions without exposing sensitive details."""
    chain = _exception_chain(error)
    markers = [
        (
            type(item).__name__.casefold(),
            re.sub(r"[^a-z0-9]", "", status.casefold())
            if isinstance((status := getattr(item, "status", None)), str)
            else "",
        )
        for item in chain
    ]

    if any(_status_code(item) == 429 for item in chain) or any(
        marker in name or re.sub(r"[^a-z0-9]", "", marker) in status
        for name, status in markers
        for marker in ("resourceexhausted", "ratelimit", "quota")
    ):
        return "quota"
    if any(_status_code(item) in {401, 403} for item in chain) or any(
        marker in name or re.sub(r"[^a-z0-9]", "", marker) in status
        for name, status in markers
        for marker in ("authentication", "unauthenticated", "permissiondenied", "forbidden")
    ):
        return "authentication"
    if any(
        isinstance(item, TimeoutError) or _status_code(item) in {408, 504}
        for item in chain
    ) or any(
        marker in name or re.sub(r"[^a-z0-9]", "", marker) in status
        for name, status in markers
        for marker in ("timeout", "deadline_exceeded", "timed_out")
    ):
        return "timeout"
    if any(isinstance(item, ConnectionError) for item in chain) or any(
        marker in name
        for name, _ in markers
        for marker in ("connection", "network", "connecterror", "dns")
    ):
        return "connection"
    return "unexpected"


def citizen_facing_llm_error(
    error: Exception,
    *,
    timeout_seconds: float | None = None,
) -> str:
    """Return a safe, citizen-facing message for an LLM provider error."""
    category = llm_error_category(error)
    if category == "quota":
        return "Civic Sethu's language service is busy. Please try again later."
    if category == "authentication":
        return (
            "Civic Sethu could not authenticate with its language service. "
            "Please contact the demo administrator."
        )
    if category == "timeout":
        seconds = int(
            config.LLM_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        return (
            f"Civic Sethu's language service did not respond within {seconds} seconds. "
            "Please try again later."
        )
    if category == "connection":
        return (
            "Civic Sethu could not connect to its language service. "
            "Please check the connection and try again."
        )
    return (
        "Civic Sethu encountered an unexpected language-service error. "
        "Please try again later."
    )
