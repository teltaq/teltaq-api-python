"""Offline tests: the console against a fake Teltaq API (httpx.MockTransport).

No key or network is needed. The fake answers with the shapes the real
/v1 API returns, so these tests catch a sample that stops parsing them.
"""
from __future__ import annotations

import json

import httpx
import openai
import pytest

import teltaq_console as tc

BASE = "https://api.example.test/v1"


def sse(*events: dict) -> bytes:
    frames = [f"data: {json.dumps(e)}\n\n" for e in events]
    return ("".join(frames) + "data: [DONE]\n\n").encode()


@pytest.fixture
def make_console(monkeypatch):
    monkeypatch.setenv("TELTAQ_API_KEY", "tq_sk_test")
    monkeypatch.setenv("TELTAQ_BASE_URL", BASE)

    def build(handler):
        app = tc.Console()
        app.client = openai.OpenAI(
            base_url=BASE,
            api_key="tq_sk_test",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            max_retries=0,
        )
        return app

    return build


def test_models_keep_the_teltaq_extension(make_console):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer tq_sk_test"
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "conn_1", "object": "model", "created": 0, "owned_by": "teltaq",
             "teltaq": {"name": "Support model", "model_name": "gpt-4o"}},
        ]})

    app = make_console(handler)
    model = app.client.models.list().data[0]
    assert tc.teltaq_of(model)["name"] == "Support model"


def test_chat_sends_teltaq_options_and_reads_sources(make_console):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "conn_1",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "Refunds take 5 days."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "teltaq": {"rag_sources": [{"index": 1, "title": "Refund policy"}]},
        })

    app = make_console(handler)
    resp = app.client.chat.completions.create(
        model="conn_1",
        messages=[{"role": "user", "content": "Refund policy?"}],
        extra_body={"teltaq": {"documents": "on"}},
    )
    assert seen["body"]["teltaq"] == {"documents": "on"}
    assert resp.choices[0].message.content == "Refunds take 5 days."
    assert tc.teltaq_of(resp)["rag_sources"][0]["title"] == "Refund policy"


def test_agent_run_stream_prints_agents_text_and_tools(make_console, capsys):
    run = {"id": "run_1", "status": "completed", "usage": {"total_tokens": 42}, "output": []}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/agents/agent_1/runs"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(
            {"type": "run.created", "run": run},
            {"type": "run.agent.started", "agent": "Triage"},
            {"type": "run.output_text.delta", "agent": "Triage", "delta": "Looking"},
            {"type": "run.tool_call", "name": "lookup_order", "arguments": {"id": "NW-1"}},
            {"type": "run.tool_result", "result": "shipped", "blocked": False},
            {"type": "run.completed", "run": run},
        ))

    app = make_console(handler)
    tc.print_run_stream(app.post_stream("/agents/agent_1/runs", {"input": "Where is NW-1?", "stream": True}))
    out = capsys.readouterr().out
    assert ">> Triage" in out
    assert "Looking" in out
    assert "[tool call] lookup_order" in out
    assert "Run completed" in out


def test_error_envelope_is_reported_with_request_id(make_console, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"x-request-id": "req_123"}, json={"error": {
            "type": "permission_error", "code": "feature_locked", "message": "Upgrade to use the API.",
            "required_plan": "pro",
        }})

    app = make_console(handler)
    with pytest.raises(openai.APIStatusError) as caught:
        app.get("/apps")
    tc.report_error(caught.value)
    out = capsys.readouterr().out
    assert "HTTP 403" in out
    assert "feature_locked" in out
    assert "required_plan" in out
    assert "req_123" in out


def test_every_menu_entry_is_callable():
    keys = [key for key, _, _ in tc.MENU]
    assert len(keys) == len(set(keys))
    assert all(callable(fn) for _, _, fn in tc.MENU)


def test_missing_key_exits_with_a_hint(monkeypatch):
    monkeypatch.delenv("TELTAQ_API_KEY", raising=False)
    with pytest.raises(SystemExit) as caught:
        tc.Console()
    assert "TELTAQ_API_KEY" in str(caught.value)
