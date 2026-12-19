import json
import random

import httpx
import pytest

from model_fit.domain import ProviderSpec
from model_fit.provider import FoundryProvider, KeyAuth, ProviderConfigError, ProviderReply, ReplyCache, request_key, retry_delay

SPEC = ProviderSpec(endpoint="https://example.test/openai/v1", auth="key", max_retries=3)
OK_BODY = {
    "choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 105, "completion_tokens": 57, "prompt_tokens_details": {"cached_tokens": 64},
              "completion_tokens_details": {"reasoning_tokens": 24}},
}


def provider(handler, sleeps):
    async def fake_sleep(seconds):
        sleeps.append(seconds)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return FoundryProvider(SPEC, KeyAuth("K", {"K": "secret"}), client=client, sleep=fake_sleep, rng=random.Random(1))


async def test_success_parses_usage_and_sends_key_header():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("api-key")
        return httpx.Response(200, json=OK_BODY)

    reply = await provider(handler, []).complete({"model": "m", "messages": []})
    assert reply.status == "ok" and reply.text == '{"a": 1}'
    assert reply.usage.input_tokens == 105 and reply.usage.cached_input_tokens == 64 and reply.usage.reasoning_tokens == 24
    assert seen == {"url": "https://example.test/openai/v1/chat/completions", "key": "secret"}


async def test_429_is_retried_after_the_time_the_service_asks_for():
    responses = iter([
        httpx.Response(429, headers={"retry-after-ms": "1500"}, json={"error": {"code": "429", "message": "slow down"}}),
        httpx.Response(503, headers={"retry-after": "2"}, json={}),
        httpx.Response(200, json=OK_BODY),
    ])
    sleeps: list[float] = []
    reply = await provider(lambda request: next(responses), sleeps).complete({"model": "m"})
    assert reply.status == "ok" and reply.attempts == 3
    assert sleeps == [1.5, 2.0]


async def test_gives_up_after_max_retries_with_backoff():
    sleeps: list[float] = []
    reply = await provider(lambda request: httpx.Response(500, json={"error": {"message": "boom"}}), sleeps).complete({})
    assert reply.status == "error" and reply.attempts == 4 and "gave up after 4 attempts" in reply.error
    assert len(sleeps) == 3 and sleeps[0] < sleeps[1] < sleeps[2]


async def test_client_errors_are_not_retried():
    sleeps: list[float] = []
    reply = await provider(lambda request: httpx.Response(404, json={"error": {"code": "DeploymentNotFound", "message": "nope"}}), sleeps).complete({})
    assert reply.status == "error" and reply.http_status == 404 and reply.attempts == 1 and sleeps == []
    assert "DeploymentNotFound" in reply.error


def test_retry_delay_is_capped():
    assert retry_delay(1, {"retry-after": "600"}, random.Random(0)) == 60.0
    assert 1.0 <= retry_delay(1, {}, random.Random(0)) <= 1.5


def test_key_auth_needs_the_variable():
    with pytest.raises(ProviderConfigError):
        KeyAuth("MISSING", {})


def test_request_key_includes_the_repetition():
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    assert request_key("e", body, 1) != request_key("e", body, 2)
    assert request_key("e", body, 1) == request_key("e", json.loads(json.dumps(body)), 1)


def test_cache_keeps_only_successful_replies(tmp_path):
    cache = ReplyCache(tmp_path)
    cache.put("aa11", ProviderReply(status="error", error="x"))
    assert cache.get("aa11") is None
    cache.put("bb22", ProviderReply(status="ok", text="{}"))
    assert cache.get("bb22").text == "{}"


async def test_content_filter_block_is_recognised_and_not_retried():
    body = {"error": {"code": "content_filter", "status": 400, "message": "The response was filtered",
                      "innererror": {"code": "ResponsibleAIPolicyViolation",
                                     "content_filter_result": {"jailbreak": {"filtered": True, "detected": True},
                                                               "hate": {"filtered": False, "severity": "safe"}}}}}
    sleeps: list[float] = []
    reply = await provider(lambda request: httpx.Response(400, json=body), sleeps).complete({})
    assert reply.blocked and reply.attempts == 1 and sleeps == []
    assert reply.error == "blocked by the content filter (jailbreak)"


async def test_filtered_completion_is_a_block():
    body = {"choices": [{"message": {"content": None}, "finish_reason": "content_filter",
                         "content_filter_results": {"violence": {"filtered": True}}}], "usage": {}}
    reply = await provider(lambda request: httpx.Response(200, json=body), []).complete({})
    assert reply.blocked and "violence" in reply.error
