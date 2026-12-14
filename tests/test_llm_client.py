import json

import httpx
import pytest

from civic_saathi import config
from civic_saathi.llm_client import (
    CloudflareWorkersAIClient,
    LLMStatusError,
    citizen_facing_llm_error,
    create_llm_client,
    embed_texts,
    llm_error_category,
)


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cloudflare_client_sends_openai_compatible_payload_with_thinking_disabled():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers["Authorization"]
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  Record of Rights details  "}}]},
        )

    client = CloudflareWorkersAIClient(
        account_id="acct-123",
        api_token="tok-secret",
        timeout_seconds=30.0,
        enable_thinking=False,
        http_client=_mock_client(handler),
    )
    text = client.complete(
        model="@cf/google/gemma-4-26b-a4b-it",
        system_prompt="Translate query.",
        user_prompt="RTC vivara",
        max_tokens=400,
        temperature=0.0,
        json_mode=True,
    )

    assert text == "Record of Rights details"
    assert (
        captured["url"]
        == "https://api.cloudflare.com/client/v4/accounts/acct-123/ai/v1/chat/completions"
    )
    assert captured["auth"] == "Bearer tok-secret"
    body = json.loads(captured["body"])
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"] == {"type": "json_object"}
    assert body["model"] == "@cf/google/gemma-4-26b-a4b-it"


def test_cloudflare_client_maps_timeout_and_http_errors_without_leaking_secrets():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("secret-token-should-not-leak", request=request)

    timeout_client = CloudflareWorkersAIClient(
        account_id="acct-123",
        api_token="tok-secret",
        http_client=_mock_client(timeout_handler),
    )
    with pytest.raises(TimeoutError) as timeout_exc:
        timeout_client.complete(
            model="test-model",
            system_prompt="sys",
            user_prompt="usr",
        )
    assert llm_error_category(timeout_exc.value) == "timeout"
    assert "tok-secret" not in citizen_facing_llm_error(timeout_exc.value, timeout_seconds=45)
    assert "45 seconds" in citizen_facing_llm_error(timeout_exc.value, timeout_seconds=45)

    def auth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"errors": [{"message": "private-detail"}]})

    auth_client = CloudflareWorkersAIClient(
        account_id="acct-123",
        api_token="tok-secret",
        http_client=_mock_client(auth_handler),
    )
    with pytest.raises(LLMStatusError) as auth_exc:
        auth_client.complete(
            model="test-model",
            system_prompt="sys",
            user_prompt="usr",
        )
    assert auth_exc.value.status_code == 401
    assert llm_error_category(auth_exc.value) == "authentication"
    assert "private-detail" not in citizen_facing_llm_error(auth_exc.value)


def test_create_llm_client_uses_centralized_config(monkeypatch):
    monkeypatch.setattr(config, "AI_PROVIDER", "cloudflare")
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "acct-cfg")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "tok-cfg")
    monkeypatch.setattr(config, "LLM_TIMEOUT_SECONDS", 45.0)
    monkeypatch.setattr(config, "CLOUDFLARE_ENABLE_THINKING", False)

    client = create_llm_client()
    assert isinstance(client, CloudflareWorkersAIClient)


def test_create_llm_client_rejects_missing_credentials(monkeypatch):
    monkeypatch.setattr(config, "AI_PROVIDER", "cloudflare")
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "")

    with pytest.raises(ValueError, match="not configured"):
        create_llm_client()


def test_embed_texts_normalizes_cloudflare_bge_m3_vectors():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.read().decode("utf-8"))
        return httpx.Response(200, json={"result": {"data": [[3.0, 4.0]]}})

    vectors = embed_texts(
        ["Record of Rights"],
        model="@cf/baai/bge-m3",
        account_id="acct-123",
        api_token="tok-secret",
        http_client=_mock_client(handler),
    )

    assert captured["url"].endswith("/accounts/acct-123/ai/run/@cf/baai/bge-m3")
    assert captured["body"] == {"text": ["Record of Rights"]}
    assert vectors == [[pytest.approx(0.6), pytest.approx(0.8)]]
