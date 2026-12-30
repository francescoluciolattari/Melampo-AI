"""Tests for scripts/bench_chat.py: how the benches of the mechanisms ask a model."""

import importlib.util
import json
import urllib.error
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "bench_chat.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("bench_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script():
    return _load_script()


# --------------------------------------------------------------------------
# Budget and timeouts are bounded
# --------------------------------------------------------------------------


def test_preflight_timeout_is_shorter_than_the_call_timeout(script):
    """Preflight exists to fail fast; a longer timeout would defeat it."""
    assert script.PREFLIGHT_TIMEOUT_SECONDS < script.CALL_TIMEOUT_SECONDS


# --------------------------------------------------------------------------
# Malformed provider responses: the defect a real run actually hit
# --------------------------------------------------------------------------


class _FakeResponse:
    """Stands in for the object urllib.request.urlopen's context manager yields."""

    def __init__(self, payload):
        self._body = (
            json.dumps(payload).encode("utf-8")
            if not isinstance(payload, (bytes, str))
            else (payload.encode("utf-8") if isinstance(payload, str) else payload)
        )

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _mocked_urlopen(monkeypatch, payload):
    import urllib.request

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _FakeResponse(payload)
    )


def test_an_empty_choices_list_is_diagnosed_not_crashed(script, monkeypatch):
    """The actual defect: OpenRouter can return HTTP 200 with choices: []
    when no endpoint serves the requested model."""
    _mocked_urlopen(monkeypatch, {"choices": []})
    reachable, reason = script._preflight("t", "http://fake", "k", "some/model")
    assert reachable is False
    assert "no choices" in reason.lower()


def test_an_error_field_in_a_200_response_is_diagnosed(script, monkeypatch):
    _mocked_urlopen(
        monkeypatch, {"error": {"message": "no endpoints found", "code": 404}}
    )
    reachable, reason = script._preflight("t", "http://fake", "k", "some/model")
    assert reachable is False
    assert "no endpoints found" in reason


def test_a_non_object_response_body_is_diagnosed(script, monkeypatch):
    _mocked_urlopen(monkeypatch, [1, 2, 3])
    reachable, reason = script._preflight("t", "http://fake", "k", "some/model")
    assert reachable is False
    assert "not a json object" in reason.lower()


def test_a_message_without_content_is_diagnosed(script, monkeypatch):
    _mocked_urlopen(monkeypatch, {"choices": [{"message": {}}]})
    reachable, reason = script._preflight("t", "http://fake", "k", "some/model")
    assert reachable is False
    assert "no text content" in reason.lower()


def test_bind_degrades_a_malformed_response_to_empty_text_not_a_crash(
    script, monkeypatch
):
    """_bind is what the actual bench calls use; it must never propagate."""
    _mocked_urlopen(monkeypatch, {"choices": []})
    call = script._bind(script._http_chat_completion, "http://fake", "k", "some/model")
    assert call("any prompt") == ""


# --------------------------------------------------------------------------
# Rate-limit retry: what actually failed the first live run (Mistral 429)
# --------------------------------------------------------------------------


def test_a_429_is_retried_once_honouring_retry_after(script, monkeypatch):
    import urllib.error

    calls = {"n": 0}

    def flaky(request, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                "http://fake", 429, "Too Many Requests", {"Retry-After": "0.01"}, None
            )
        return _FakeResponse({"choices": [{"message": {"content": "final(ok)"}}]})

    monkeypatch.setattr("urllib.request.urlopen", flaky)
    result = script._http_chat_completion("http://fake", "k", "m", "test", timeout=5)
    assert result == "final(ok)"
    assert calls["n"] == 2


def test_two_consecutive_429s_propagate_rather_than_retrying_forever(
    script, monkeypatch
):
    import urllib.error

    calls = {"n": 0}

    def always_429(request, timeout):
        calls["n"] += 1
        raise urllib.error.HTTPError(
            "http://fake", 429, "Too Many Requests", {"Retry-After": "0.01"}, None
        )

    monkeypatch.setattr("urllib.request.urlopen", always_429)
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        script._http_chat_completion("http://fake", "k", "m", "test", timeout=5)
    assert excinfo.value.code == 429
    assert calls["n"] == 2, (
        "one original attempt plus exactly one retry, not an unbounded loop"
    )


def test_retry_after_is_capped_rather_than_waited_out_in_full(script):
    assert script._parse_retry_after("999") == script.RATE_LIMIT_MAX_WAIT_SECONDS


def test_a_missing_retry_after_falls_back_to_the_default_wait(script):
    assert script._parse_retry_after(None) == script.RATE_LIMIT_DEFAULT_WAIT_SECONDS


def test_a_malformed_retry_after_falls_back_rather_than_raising(script):
    assert (
        script._parse_retry_after("not-a-number")
        == script.RATE_LIMIT_DEFAULT_WAIT_SECONDS
    )


# --------------------------------------------------------------------------
# The reasoning-disable hint: OpenRouter only, never the direct Mistral call
# --------------------------------------------------------------------------


def test_disable_reasoning_adds_the_openrouter_parameter(script, monkeypatch):
    captured = {}

    def capture(request, timeout):
        captured["body"] = __import__("json").loads(request.data.decode())
        return _FakeResponse({"choices": [{"message": {"content": "final(x)"}}]})

    monkeypatch.setattr("urllib.request.urlopen", capture)
    script._http_chat_completion(
        "http://fake", "k", "m", "p", timeout=5, disable_reasoning=True
    )
    assert captured["body"]["reasoning"] == {"enabled": False}


def test_without_the_flag_no_reasoning_parameter_is_sent(script, monkeypatch):
    captured = {}

    def capture(request, timeout):
        captured["body"] = __import__("json").loads(request.data.decode())
        return _FakeResponse({"choices": [{"message": {"content": "final(x)"}}]})

    monkeypatch.setattr("urllib.request.urlopen", capture)
    script._http_chat_completion(
        "http://fake", "k", "m", "p", timeout=5, disable_reasoning=False
    )
    assert "reasoning" not in captured["body"]


def test_max_tokens_was_raised_after_the_first_run_showed_zero_completion(
    script, monkeypatch
):
    captured = {}

    def capture(request, timeout):
        captured["body"] = __import__("json").loads(request.data.decode())
        return _FakeResponse({"choices": [{"message": {"content": "final(x)"}}]})

    monkeypatch.setattr("urllib.request.urlopen", capture)
    script._http_chat_completion("http://fake", "k", "m", "p", timeout=5)
    assert captured["body"]["max_tokens"] == 1024


# --------------------------------------------------------------------------
# New candidates: verified slugs, not guesses
# --------------------------------------------------------------------------


def test_qwen_3_5_uses_the_corrected_slug_not_the_invented_one(script):
    """Slugs live in CANDIDATE_MODELS, the top-of-file table, not inline in
    build_candidates -- that is the point of the top-of-file reorganisation."""
    slugs = {model for _, model, _ in script.CANDIDATE_MODELS}
    assert "qwen/qwen3.5-plus-02-15" in slugs
    assert "qwen/qwen-3.5-72b-instruct" not in slugs


def test_new_model_families_are_present_in_the_openrouter_candidate_list(script):
    slugs = {model for _, model, _ in script.CANDIDATE_MODELS}
    for expected_slug in (
        "google/gemma-4-31b-it",
        "google/gemma-4-26b-a4b-it",
        "z-ai/glm-5.3",
        "moonshotai/kimi-k2.6",
        "deepseek/deepseek-v4-flash",
        "meta-llama/llama-4-maverick",
        "meta-llama/llama-4-scout",
    ):
        assert expected_slug in slugs, f"{expected_slug} missing from CANDIDATE_MODELS"
    assert any(model.startswith("x-ai/grok-4-fast") for model in slugs)


# --------------------------------------------------------------------------
# HTTP 400 fallback: some providers reject the reasoning-disable hint outright
# --------------------------------------------------------------------------


def test_a_400_with_the_reasoning_hint_retries_once_without_it(script, monkeypatch):
    """The exact mechanism hypothesised for glm-5.3, gpt-6-astra, qwen-3.8 and
    claude-fable-5.1 all returning HTTP 400 on the first live run."""
    calls = []

    def rejects_reasoning_hint(request, timeout):
        body = json.loads(request.data.decode())
        calls.append(body.get("reasoning"))
        if "reasoning" in body:
            raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)
        return _FakeResponse({"choices": [{"message": {"content": "final(ok)"}}]})

    monkeypatch.setattr("urllib.request.urlopen", rejects_reasoning_hint)
    result = script._http_chat_completion(
        "http://fake", "k", "z-ai/glm-5.3", "test", timeout=5, disable_reasoning=True
    )
    assert result == "final(ok)"
    assert calls == [{"enabled": False}, None], "hint sent once, then omitted on retry"


def test_a_400_without_the_reasoning_hint_is_not_retried(script, monkeypatch):
    """The fallback is specific to the reasoning hint; an unrelated 400 must
    still propagate rather than being silently swallowed."""

    def always_400(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", always_400)
    with pytest.raises(urllib.error.HTTPError):
        script._http_chat_completion(
            "http://fake", "k", "m", "test", timeout=5, disable_reasoning=False
        )


def test_the_400_fallback_happens_at_most_once(script, monkeypatch):
    """If the retry without the hint still fails, that failure propagates --
    this is one fallback, not a loop."""
    calls = {"n": 0}

    def always_400(request, timeout):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", always_400)
    with pytest.raises(urllib.error.HTTPError):
        script._http_chat_completion(
            "http://fake", "k", "m", "test", timeout=5, disable_reasoning=True
        )
    assert calls["n"] == 2, (
        "one attempt with the hint, one retry without, then propagate"
    )


def test_a_429_and_a_400_fallback_can_both_occur_in_one_call(script, monkeypatch):
    """The two retry mechanisms are independent and must compose."""
    sequence = iter(
        [
            lambda: (_ for _ in ()).throw(
                urllib.error.HTTPError("u", 429, "", {"Retry-After": "0.01"}, None)
            ),
            lambda: (_ for _ in ()).throw(
                urllib.error.HTTPError("u", 400, "", {}, None)
            ),
            lambda: _FakeResponse({"choices": [{"message": {"content": "final(ok)"}}]}),
        ]
    )

    def flaky(request, timeout):
        return next(sequence)()

    monkeypatch.setattr("urllib.request.urlopen", flaky)
    result = script._http_chat_completion(
        "http://fake", "k", "m", "test", timeout=5, disable_reasoning=True
    )
    assert result == "final(ok)"


# --------------------------------------------------------------------------
# Grok slug: corrected after a real 404
# --------------------------------------------------------------------------


def test_grok_uses_the_free_suffix_verified_after_a_live_404(script):
    grok_entries = [
        (name, model)
        for name, model, _ in script.CANDIDATE_MODELS
        if name == "grok-4-fast"
    ]
    assert grok_entries == [("grok-4-fast", "x-ai/grok-4-fast:free")]


# --------------------------------------------------------------------------
# Model/engine configuration lives at the top of the file
# --------------------------------------------------------------------------


def test_every_candidate_models_entry_has_the_expected_shape(script):
    for entry in script.CANDIDATE_MODELS:
        assert len(entry) == 3
        name, slug, disable_reasoning = entry
        assert isinstance(name, str) and name
        assert isinstance(slug, str) and "/" in slug
        assert isinstance(disable_reasoning, bool) or disable_reasoning == script.REASONING_ON


def test_no_duplicate_candidate_names(script):
    names = [name for name, _, _ in script.CANDIDATE_MODELS]
    assert len(names) == len(set(names))


def test_mistral_direct_model_is_a_separate_named_constant(script):
    assert script.MISTRAL_DIRECT_MODEL == "mistral-small-latest"


# --------------------------------------------------------------------------
# Parallel matrix support: one candidate per job
# --------------------------------------------------------------------------


def test_list_candidates_names_every_candidate_including_mistral_direct(script):
    names = script.all_candidate_names()
    assert "mistral-small-3.1" in names
    assert "claude-sonnet-5" in names
    assert len(names) == len(set(names)), "no duplicate names"
    assert len(names) == 1 + len(script.CANDIDATE_MODELS)


# --------------------------------------------------------------------------
# Candidates added for the focused comparison workflow's expanding roster
# --------------------------------------------------------------------------


def test_mistral_small_verified_slug_matches_the_existing_registry_entry(script):
    """Explicitly re-verified against OpenRouter (mistralai/mistral-small-2603,
    confirmed by multiple independent sources) rather than assumed unchanged;
    it matches what was already in CANDIDATE_MODELS, so no slug correction
    was needed here, unlike qwen-3.5's history."""
    entries = [
        (name, model)
        for name, model, _ in script.CANDIDATE_MODELS
        if name == "mistral-small-openrouter"
    ]
    assert entries == [("mistral-small-openrouter", "mistralai/mistral-small-2603")]


def test_grok_4_6_is_present_alongside_grok_4_fast(script):
    names = {name for name, _, _ in script.CANDIDATE_MODELS}
    assert "grok-4-fast" in names
    assert "grok-4.6" in names


def test_gemini_is_the_first_google_candidate_that_is_not_gemma(script):
    """Every prior Google entry (gemma-3-27b, gemma-4-31b, gemma-4-26b-a4b)
    is the open-weight Gemma family; gemini-3-pro-preview is the first time
    Google's proprietary Gemini has ever been benched."""
    google_entries = [
        (name, model)
        for name, model, _ in script.CANDIDATE_MODELS
        if "gemini" in model or "gemma" in model
    ]
    gemini_entries = [item for item in google_entries if "gemini" in item[1]]
    assert gemini_entries == [("gemini-3-pro-preview", "google/gemini-3.1-pro-preview")]


def test_nemotron_super_is_present(script):
    entries = [
        model
        for name, model, _ in script.CANDIDATE_MODELS
        if name == "nemotron-3-super"
    ]
    assert entries == ["nvidia/nemotron-3-super-120b-a12b"]


def test_gemini_slug_was_corrected_after_a_live_404_deprecation(script):
    """google/gemini-3-pro-preview (without .1) was shut down by Google on
    March 9, 2026, after this candidate was first added -- a live run's
    HTTP 404 caught it. google/gemini-3.1-pro-preview is the confirmed
    successor."""
    entries = [
        model
        for name, model, _ in script.CANDIDATE_MODELS
        if name == "gemini-3-pro-preview"
    ]
    assert entries == ["google/gemini-3.1-pro-preview"]
    assert "gemini-3-pro-preview" not in entries[0], (
        "the deprecated slug must not resurface"
    )


def test_gpt_oss_120b_is_in_the_shared_registry(script):
    entries = [
        model for name, model, _ in script.CANDIDATE_MODELS if name == "gpt-oss-120b"
    ]
    assert entries == ["openai/gpt-oss-120b"]
