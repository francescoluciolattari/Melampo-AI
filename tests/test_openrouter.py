"""The one OpenRouter client (``melampo.models.openrouter``, 29 November 2026): the chat of the benches and probes,
and the call every router of the knowledge's workflows shares."""

import io
import json
import urllib.error

import pytest

from melampo.models import openrouter as orc
from melampo.models.openrouter import OpenRouterError as EncoderError


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b"{}"))


def _http_error_with(code, headers):
    return urllib.error.HTTPError("u", code, "err", headers, io.BytesIO(b"{}"))


def test_chat_client_drops_the_reasoning_hint_after_a_400(monkeypatch):
    bodies = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        bodies.append(body)
        if "reasoning" in body:
            raise _http_error(400)
        return _Response(
            json.dumps({"choices": [{"message": {"content": "3"}}]}).encode()
        )

    monkeypatch.setattr(orc.urllib.request, "urlopen", fake_urlopen)
    chat = orc.OpenRouterChat("m", "k", sleep=lambda s: None)
    assert chat("ciao") == "3"
    assert "reasoning" in bodies[0] and "reasoning" not in bodies[1]

def test_chat_client_retries_429_then_gives_up_without_leaking_the_key(monkeypatch):
    def always_429(request, timeout):
        raise _http_error(429)

    monkeypatch.setattr(orc.urllib.request, "urlopen", always_429)
    chat = orc.OpenRouterChat("m", "SECRET-KEY", sleep=lambda s: None, retries=1)
    with pytest.raises(EncoderError) as error:
        chat("x")
    assert "SECRET-KEY" not in str(error.value)

def test_chat_client_rejects_an_unreadable_payload(monkeypatch):
    monkeypatch.setattr(
        orc.urllib.request, "urlopen", lambda r, timeout: _Response(b'{"nope": 1}')
    )
    with pytest.raises(EncoderError, match="unreadable"):
        orc.OpenRouterChat("m", "k")("x")

def test_chat_client_waits_as_long_as_the_server_says_and_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def flaky(request, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error_with(429, {"Retry-After": "7"})
        return _Response(
            json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        )

    waits = []
    monkeypatch.setattr(orc.urllib.request, "urlopen", flaky)
    chat = orc.OpenRouterChat("m", "k", sleep=waits.append, retries=4)
    assert chat("x") == "ok"
    assert waits == [7.0, 7.0]

def test_chat_client_backoff_doubles_and_is_capped(monkeypatch):
    monkeypatch.setattr(
        orc.urllib.request,
        "urlopen",
        lambda r, timeout: (_ for _ in ()).throw(_http_error(429)),
    )
    waits = []
    chat = orc.OpenRouterChat("m", "k", sleep=waits.append, retries=6, max_wait=10.0)
    with pytest.raises(EncoderError):
        chat("x")
    assert waits == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0]

def test_chat_client_keeps_a_minimum_interval_between_requests(monkeypatch):
    monkeypatch.setattr(
        orc.urllib.request,
        "urlopen",
        lambda r, timeout: _Response(
            json.dumps({"choices": [{"message": {"content": "1"}}]}).encode()
        ),
    )
    waits = []
    chat = orc.OpenRouterChat("m", "k", sleep=waits.append, min_interval=5.0)
    chat("a")
    chat("b")
    assert len(waits) == 1 and 0 < waits[0] <= 5.0

def test_chat_client_retries_an_empty_reply_and_then_returns_it(monkeypatch):
    replies = iter(["", "", "YES"])

    def fake(request, timeout):
        return _Response(
            json.dumps({"choices": [{"message": {"content": next(replies)}}]}).encode()
        )

    monkeypatch.setattr(orc.urllib.request, "urlopen", fake)
    chat = orc.OpenRouterChat("m", "k", sleep=lambda s: None)
    assert chat("x") == "YES"
    always_empty = lambda r, timeout: _Response(
        json.dumps({"choices": [{"message": {"content": ""}}]}).encode()
    )
    monkeypatch.setattr(orc.urllib.request, "urlopen", always_empty)
    assert orc.OpenRouterChat("m", "k", sleep=lambda s: None)("x") == ""


def test_no_credit_stops_at_once_for_every_caller(monkeypatch):
    calls = []

    def refuse(request, timeout):
        calls.append(1)
        raise _http_error(402)

    monkeypatch.setattr(orc.urllib.request, "urlopen", refuse)
    with pytest.raises(orc.OverBudget):
        orc.post_chat("k", {"model": "m", "messages": []})
    with pytest.raises(EncoderError):                     # OverBudget is an OpenRouterError: the probes stop too
        orc.OpenRouterChat("m", "k", sleep=lambda s: None)("x")
    assert len(calls) == 2                                # never asked again


def test_a_router_failure_is_an_empty_answer_after_three_attempts_and_the_key_is_not_printed(monkeypatch, capsys):
    waits = []
    monkeypatch.setattr(orc.urllib.request, "urlopen", lambda r, timeout: (_ for _ in ()).throw(_http_error(503)))
    assert orc.post_chat("SECRET", {"model": "m", "messages": [], "reasoning": {"enabled": True}}, sleep=waits.append) == {}
    assert waits == [5.0, 10.0] and "SECRET" not in capsys.readouterr().err


def test_the_scripts_routers_share_the_one_client_and_its_over_budget():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("reference_sources", "disease_profiles", "literature_reader_bench"):
        spec = importlib.util.spec_from_file_location(f"{name}_for_test", root / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.OverBudget is orc.OverBudget and module.post_chat is orc.post_chat
