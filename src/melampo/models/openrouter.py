"""OpenRouter, the one client of every bench and of the knowledge's workflows (29 November 2026).

Until then four copies of the same call lived apart -- ``evaluation.linking_bench.OpenRouterChat`` (the probes and
the CT-RATE benches), the routers of ``scripts/reference_sources.py`` (the systematic review of each disease, the
reference values), ``scripts/disease_profiles.py`` and ``scripts/literature_reader_bench.py`` -- each with its own
retries and its own ``OverBudget``. Here once:

* ``post_chat``: one chat completion, with the rules every copy had -- a 400 to a request that asks for (or
  against) reasoning is asked again without it; 401 or 402 (no key, no credit) stops at once (``OverBudget``),
  since every further call would fail the same way; the other failures are asked again after a pause, up to the
  attempts given; then either an error (``strict``) or an empty answer, as each caller had it;
* ``OpenRouterChat``: one model as a function of its prompt, with a pace between calls (a rate limit is per
  model), the server's ``Retry-After``, an empty reply taken as a failed call, the provider's routing (the weights'
  precision is part of the model measured) and what the calls cost.

The patients' reports never go through here: their reading uses local interpreters only (``local_only``). What
goes is public: corpora, publications, synthetic texts.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
RETRYABLE = frozenset({429, 500, 502, 503, 504})
NO_CREDIT = (401, 402)


class OpenRouterError(RuntimeError):
    """A call that did not give an answer (the key is never in the message)."""


class OverBudget(OpenRouterError):
    """No more calls: the budget is reached, or OpenRouter says there is no key or no credit."""


def _pause(attempt: int, error: Exception | None) -> float:
    return 5.0 * (attempt + 1)


def content_of(payload: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """The answer of a payload, read leniently: its text, why it finished, the whole message."""
    choice = (payload.get("choices") or [{}])[0] if isinstance(payload, dict) else {}
    message = choice.get("message") or {}
    return str(message.get("content") or ""), str(choice.get("finish_reason") or ""), message


def post_chat(key: str, body: dict[str, Any], *, endpoint: str = CHAT_URL, timeout: float = 900.0,
              attempts: int = 3, sleep: Callable[[float], None] = time.sleep,
              retry_codes: frozenset[int] | None = None, backoff: Callable[[int, Exception | None], float] = _pause,
              drop_reasoning: bool = True, empty_retries: int = 0, strict: bool = False, label: str = "",
              before: Callable[[], None] | None = None,
              on_payload: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """One chat completion. ``retry_codes`` None: every failure is asked again; a set: only those HTTP codes, the
    others end the call. ``backoff(attempt, error)``: the pause before the next attempt (``error`` None after an
    empty reply). ``empty_retries``: an empty reply asked again that many times. ``strict``: a failure is an
    ``OpenRouterError``; otherwise it is printed (never the key) and the answer is empty (``{}``)."""
    body = dict(body)
    empty = 0
    label = label or str(body.get("model", ""))
    for attempt in range(attempts):
        last = attempt == attempts - 1
        if before is not None:
            before()
        request = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 400 and drop_reasoning and "reasoning" in body:
                body.pop("reasoning")              # a provider that does not take the reasoning switch
                continue
            if error.code in NO_CREDIT:
                raise OverBudget(f"OpenRouter answered {error.code}: no credit or no key") from error
            if (retry_codes is None or error.code in retry_codes) and not last:
                sleep(backoff(attempt, error))
                continue
            try:                                   # what OpenRouter says is wrong (never the key, which is not
                said = error.read().decode("utf-8", errors="replace")[:400]   # in the answer)
            except Exception:  # noqa: BLE001
                said = ""
            if strict:
                raise OpenRouterError(f"HTTP {error.code} from {label}: {said}") from error
            print(f"  {label}: {error} {said}", file=sys.stderr)
            return {}
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if not last:
                sleep(backoff(attempt, error))
                continue
            if strict:
                raise OpenRouterError(f"{type(error).__name__} calling {label}") from error
            print(f"  {label}: {error}", file=sys.stderr)
            return {}
        if isinstance(payload, dict) and on_payload is not None:
            on_payload(payload)
        if empty_retries:
            try:
                text = str(payload["choices"][0]["message"]["content"] or "")
            except (KeyError, IndexError, TypeError) as error:
                raise OpenRouterError(f"{label} returned an unreadable chat payload") from error
            if not text.strip() and empty < empty_retries:
                empty += 1                         # an empty reply is a failed call, not an answer
                sleep(backoff(attempt, None))
                continue
        return payload
    if strict:
        raise OpenRouterError(f"no response from {label}")
    return {}


class OpenRouterChat:
    """One model as a function of its prompt (temperature 0)."""

    def __init__(self, slug: str, api_key: str, *, endpoint: str = CHAT_URL, timeout: float = 90.0, retries: int = 2,
                 sleep: Callable[[float], None] = time.sleep, max_tokens: int = 200, min_interval: float = 0.0,
                 max_wait: float = 60.0, empty_retries: int = 2, provider: dict | None = None,
                 reasoning: bool = False) -> None:
        self.slug = slug
        # reasoning (13 November 2026): asked on, for a model that reasons before answering; otherwise the hint
        # asks it off, and is dropped for a model that rejects it
        self.reasoning = reasoning
        self._api_key = api_key
        self.endpoint = endpoint
        self.timeout = timeout
        self.retries = retries
        self._sleep = sleep
        self.max_tokens = max_tokens
        # pacing: at least ``min_interval`` seconds between two requests of this model, whichever thread sends them
        self.min_interval = min_interval
        self.max_wait = max_wait
        self.empty_retries = empty_retries
        # provider routing, e.g. {"quantizations": ["fp8"], "allow_fallbacks": False}
        self.provider = provider
        self._pace = threading.Lock()
        self._last = 0.0
        # what the calls cost (14 November 2026): every call counted, an empty reply too (it is paid)
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        self._usage_lock = threading.Lock()

    def _count(self, payload: dict) -> None:
        u = payload.get("usage") or {}
        with self._usage_lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            self.usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
            self.usage["cost"] += float(u.get("cost") or 0.0)

    def _wait_for_turn(self) -> None:
        if self.min_interval <= 0:
            return
        with self._pace:
            pause = self._last + self.min_interval - time.monotonic()
            if pause > 0:
                self._sleep(pause)
            self._last = time.monotonic()

    def _backoff(self, attempt: int, error: Exception | None) -> float:
        """The server's Retry-After when it gives one, else doubling, capped; after a broken connection, doubling."""
        if error is not None and not isinstance(error, urllib.error.HTTPError):
            return float(2**attempt)
        header = getattr(error, "headers", None)
        said = header.get("Retry-After") if header is not None else None
        try:
            if said is not None:
                return min(max(float(said), 0.0), self.max_wait)
        except (TypeError, ValueError):
            pass
        return min(float(2**attempt), self.max_wait)

    def __call__(self, prompt: str) -> str:
        body = {"model": self.slug, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": self.max_tokens, "reasoning": {"enabled": bool(self.reasoning)},
                **({"provider": self.provider} if self.provider else {}),
                **({"usage": {"include": True}} if "openrouter.ai" in self.endpoint else {})}
        payload = post_chat(self._api_key, body, endpoint=self.endpoint, timeout=self.timeout,
                            attempts=self.retries + 2, sleep=self._sleep, retry_codes=RETRYABLE,
                            backoff=self._backoff, drop_reasoning=not self.reasoning,
                            empty_retries=self.empty_retries, strict=True, label=self.slug,
                            before=self._wait_for_turn, on_payload=self._count)
        try:
            return str(payload["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as error:
            raise OpenRouterError(f"{self.slug} returned an unreadable chat payload") from error


__all__ = ["CHAT_URL", "MODELS_URL", "OpenRouterChat", "OpenRouterError", "OverBudget", "content_of", "post_chat"]
