"""How the benches of the mechanisms ask a model (OpenRouter, Mistral): the roster, one call, one short check.

Taken out of the bench of the navigation models on 30 December 2026, when that bench was removed with the recursive
search it measured. Used by ``run_mechanism_bench.py`` and ``run_vetting_bench.py``. The caller always gives its own
system prompt: a prompt written for one task, sent to another, was once the cause of three failed runs.
"""

import json
import sys
import time
import urllib.error
import urllib.request

# The one candidate called at its own first-party endpoint rather than through
# OpenRouter. "latest" is a Mistral-hosted alias that follows their own
# updates, so unlike a dated slug it does not need editing here as new Small
# releases ship -- verify occasionally that "latest" still points where you
# expect, since an alias can also jump to a size/price tier you did not choose.
MISTRAL_DIRECT_MODEL = "mistral-small-latest"

# name, OpenRouter slug, disable_reasoning. Every slug here was checked
# against a primary or independently-verified source before being added --
# qwen-3.5 previously carried an invented slug that never existed, which is
# the reason for that discipline, not a formality. Grouped by family for
# readability; order has no effect on the bench, which runs every reachable
# candidate against every case.
CANDIDATE_MODELS: tuple[tuple[str, str, bool], ...] = (
    # Anthropic. Called via OpenRouter (see recursive_engine_decision_record.md
    # for why a third-party gateway offering direct Claude access was
    # evaluated and rejected). Commercial terms need review before shipping.
    ("claude-sonnet-5", "anthropic/claude-sonnet-5", True),
    ("claude-opus-5", "anthropic/claude-opus-5", True),
    ("claude-fable-5.1", "anthropic/claude-fable-5.1", True),
    # OpenAI.
    ("gpt-6-astra", "openai/gpt-6-astra", True),
    # Qwen (Alibaba), Apache 2.0.
    ("qwen-3.5", "qwen/qwen3.5-plus-02-15", True),
    ("qwen-3.7", "qwen/qwen3.7-max", True),
    ("qwen-3.8", "qwen/qwen3.8-max", True),
    # Z.ai, GLM. glm-5 is MIT; glm-5.3's terms were not directly confirmed at
    # the time it was added (see LICENCE_UNVERIFIED in rlm_model_adapter.py).
    # glm-5.3's own listing states reasoning "is always on and cannot be
    # disabled" -- disable_reasoning is still requested here because the 400
    # fallback makes the attempt free, not because it is expected to succeed.
    ("glm-5", "z-ai/glm-5", True),
    ("glm-5.3", "z-ai/glm-5.3", True),
    # Meta, Llama. 3.3 is unaffected by the Llama 4 EU Acceptable Use Policy
    # restriction; 4-Maverick and 4-Scout are benched for comparison only --
    # that restriction governs adoption regardless of this bench's result.
    ("llama-3.3-70b", "meta-llama/llama-3.3-70b-instruct", True),
    ("llama-4-maverick", "meta-llama/llama-4-maverick", True),
    ("llama-4-scout", "meta-llama/llama-4-scout", True),
    # Google, Gemma. Gemma 4 shipped under Apache 2.0, resolving Gemma 3's
    # licence-review flag in the same release that made it newer.
    ("gemma-3-27b", "google/gemma-3-27b-it", True),
    ("gemma-4-31b", "google/gemma-4-31b-it", True),
    ("gemma-4-26b-a4b", "google/gemma-4-26b-a4b-it", True),
    # Mistral, via OpenRouter as a second path: the direct API's free tier
    # rate-limited on the first live run (HTTP 429), and OpenRouter's
    # pass-through has separate limits, so this is redundancy, not duplication.
    ("mistral-large-openrouter", "mistralai/mistral-large-2512", True),
    ("mistral-small-openrouter", "mistralai/mistral-small-2603", True),
    # Three families outside those already covered, from a survey of what
    # exists as of September 2026. Licences not directly confirmed for any of
    # the three; see LICENCE_UNVERIFIED.
    ("kimi-k2.6", "moonshotai/kimi-k2.6", True),
    ("deepseek-v4-flash", "deepseek/deepseek-v4-flash", True),
    # xAI. ":free" confirmed working via an independent, reproducible example
    # (Simon Willison, simonwillison.net/tags/openrouter/) after the bare
    # "x-ai/grok-4-fast" slug returned HTTP 404 on the first live run of this
    # bench -- some accounts or plans appear to need the explicit free-tier
    # route for this model rather than the unsuffixed slug.
    ("grok-4-fast", "x-ai/grok-4-fast:free", True),
    # xAI's current flagship: an August 2026 post-training refresh of the
    # Grok 4.5 base, not a new foundation model. Verified slug, unlike the
    # earlier unconfirmed reference to "Grok 4.5" that grok-4-fast's own note
    # once carried.
    ("grok-4.6", "x-ai/grok-4.6", True),
    # First Gemini candidate in this registry -- every prior Google entry was
    # Gemma, the open-weight sibling; Gemini itself was never benched before.
    # Reasoning cannot be fully disabled (only a High/Low effort choice), so
    # the reasoning-disable hint is sent as a best-effort attempt, same as
    # for glm-5.3.
    # google/gemini-3-pro-preview (without .1) was deprecated and shut down
    # by Google on March 9, 2026; calls to it now 404. gemini-3.1-pro-preview
    # is the confirmed current successor, listed on OpenRouter's own Google
    # provider page alongside the 3.6/3.7/3.8 Flash tiers. Corrected here
    # after a real live run's HTTP 404 -- the same discipline as qwen-3.5's
    # slug correction: a live failure is verified against a primary source
    # before the fix, not assumed.
    ("gemini-3-pro-preview", "google/gemini-3.1-pro-preview", True),
    # NVIDIA's own description names "cross-document reasoning" and
    # "multi-step task planning" specifically -- closer to this bench's
    # actual demands than most candidates' general capability marketing.
    ("nemotron-3-super", "nvidia/nemotron-3-super-120b-a12b", True),
    # Meta Superintelligence Labs' first open-weight release, and the first
    # Meta entry here under Apache 2.0 rather than the Llama Community
    # Licence with its EU acceptable-use restriction. 30B dense, distilled
    # from the proprietary Muse Spark, described for "long-horizon agentic
    # workflows, multi-step reasoning, reliable tool use, failure recovery" --
    # close to this bench's actual demands. Muse Spark itself is deliberately
    # not benched: it is closed-weight, and its cheap "contributor" tier
    # states that prompts and outputs may be used to improve Meta's products,
    # which is not a habit worth forming even on synthetic documents.
    ("muse-glimmer-30b", "meta/muse-glimmer-30b", True),
    # OpenAI's first open-weight release since GPT-2. Apache 2.0 plus OpenAI's
    # own usage policy, on-premise deployable, 117B MoE with 5.1B active
    # parameters -- runs on a single H100. Verified but never benched: raised
    # as a candidate for the vetting role specifically (never tested on
    # anything in this project), not as a navigation candidate.
    ("gpt-oss-120b", "openai/gpt-oss-120b", True),
    # The readers of the reports (14 November 2026), benched as the root for one set of models across Melampo:
    # Nemotron 3 Ultra and Muse Spark Open, each without and with reasoning (REASONING_ON: asked on, with the
    # room and the time a reasoning answer needs), beside gemma-4-31b above.
    ("nemotron-3-ultra", "nvidia/nemotron-3-ultra-550b-a55b", True),
    ("nemotron-3-ultra-reasoning", "nvidia/nemotron-3-ultra-550b-a55b", "on"),
    ("muse-spark-open", "meta/muse-spark-open", True),
    ("muse-spark-open-reasoning", "meta/muse-spark-open", "on"),
)

# The third field of a candidate: True asks reasoning off, False says nothing, REASONING_ON asks it on.
REASONING_ON = "on"

REASONING_MAX_TOKENS = 8000

REASONING_CALL_TIMEOUT_SECONDS = 180

# The run that motivated these constants took 10.5 minutes and ended in
# failure because most or all candidates were unreachable (bad key, wrong
# model slug) -- and every one of them was still given the full 3 cases x up
# to 12 iterations x 60s-per-call budget before the failure became visible.
# A single bad candidate should fail in seconds, not minutes.
PREFLIGHT_TIMEOUT_SECONDS = 15

CALL_TIMEOUT_SECONDS = 30

RATE_LIMIT_MAX_RETRIES = 1

RATE_LIMIT_DEFAULT_WAIT_SECONDS = 5.0

RATE_LIMIT_MAX_WAIT_SECONDS = 20.0


def _http_chat_completion(
    endpoint: str, api_key: str, model: str, prompt: str, *, timeout: int, disable_reasoning: bool | str = False,
    system_prompt: str = "",
) -> str:
    """Minimal OpenAI-compatible chat completion call, stdlib only.

    Mistral, OpenRouter and most inference gateways implement this shape.

    ``disable_reasoning`` sends OpenRouter's own ``reasoning: {enabled: false}``
    parameter (documented at openrouter.ai/docs/use-cases/reasoning-tokens),
    best-effort: models that always reason (GLM-5.3's listing states this
    explicitly) will ignore it, and models without a reasoning mode at all are
    unaffected either way. Scoped to OpenRouter calls only -- the direct
    Mistral endpoint's tolerance for unrecognised top-level fields is not
    verified from here, so the hint is not sent there.

    A 429 is retried once, honouring the provider's own ``Retry-After`` header
    when present rather than guessing a wait. Mistral's free evaluation tier in
    particular has conservative per-second limits and documents that it
    returns this header on every 429; ignoring it and failing immediately
    turns a transient, self-resolving condition into a permanently skipped
    candidate. One retry, not a backoff loop: this is a preflight-scale
    utility, not a production client, and a candidate that is rate-limited
    twice in a row is more informatively reported as such than retried
    indefinitely.
    """
    # REASONING_ON (14 November 2026): the model reasons before its action, with the room and the time for it
    reasoning_on = disable_reasoning == REASONING_ON
    if reasoning_on:
        timeout = max(timeout, REASONING_CALL_TIMEOUT_SECONDS)

    def _build_body(with_reasoning_hint: bool) -> bytes:
        return json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                # Raised from 256 after a first live run showed 0% completion on
                # two model families that used well-formed actions the entire
                # time (100% adherence). GLM-5.3's own listing states its
                # reasoning "is always on and cannot be disabled"; several other
                # candidates here are reasoning-capable by default. If hidden
                # reasoning tokens are consuming the completion budget before the
                # visible action line is ever written, 256 tokens may simply not
                # have left room for both -- and there is no way to tell that
                # apart from "genuinely stuck" without more room to see the whole
                # output. 1024 gives that room while staying a small fraction of
                # a cent per call at every candidate's pricing.
                "max_tokens": REASONING_MAX_TOKENS if reasoning_on else 1024,
                **({"reasoning": {"enabled": reasoning_on}} if with_reasoning_hint else {}),
            }
        ).encode("utf-8")

    def _request(with_reasoning_hint: bool) -> urllib.request.Request:
        return urllib.request.Request(
            endpoint,
            data=_build_body(with_reasoning_hint),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )

    rate_limit_attempt = 0
    reasoning_hint_active = disable_reasoning
    reasoning_fallback_used = False
    while True:
        try:
            with urllib.request.urlopen(_request(reasoning_hint_active), timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return _extract_content(payload)
        except urllib.error.HTTPError as error:
            if error.code == 429 and rate_limit_attempt < RATE_LIMIT_MAX_RETRIES:
                wait = _parse_retry_after(error.headers.get("Retry-After") if error.headers else None)
                print(f"  [rate limit] {model}: HTTP 429, waiting {wait:.0f}s before one retry", file=sys.stderr)
                time.sleep(wait)
                rate_limit_attempt += 1
                continue
            if error.code == 400 and reasoning_hint_active and not reasoning_fallback_used:
                # Some providers reject the reasoning-disable hint outright for
                # models that cannot honour it, rather than ignoring it as most
                # OpenAI-compatible fields are ignored when unrecognised. GLM-5.3
                # documents reasoning as permanently on; the first live run
                # returned exactly this HTTP 400 for it and three other
                # candidates. One retry without the hint distinguishes "this
                # model rejects the override" from "this model or key is
                # actually broken" instead of losing the candidate to the first
                # explanation without checking the second.
                print(f"  [400] {model}: retrying once without the reasoning-disable hint", file=sys.stderr)
                reasoning_hint_active = False
                reasoning_fallback_used = True
                continue
            raise


def _parse_retry_after(header_value: str | None) -> float:
    """Read Retry-After as seconds, capped, falling back when absent or malformed.

    RFC 7231 also allows an HTTP-date in this header; that form is not parsed
    here -- on the small set of providers this script calls, a delta-seconds
    value is what has been documented, and an unparseable value falls back to
    the default wait rather than raising, since a malformed header should not
    prevent the retry it announces.
    """
    if header_value is None:
        return RATE_LIMIT_DEFAULT_WAIT_SECONDS
    try:
        seconds = float(header_value)
    except ValueError:
        return RATE_LIMIT_DEFAULT_WAIT_SECONDS
    return max(0.0, min(seconds, RATE_LIMIT_MAX_WAIT_SECONDS))


class ProviderResponseError(Exception):
    """The provider answered (no network or HTTP-status failure) but the body
    was not a usable completion. Distinct from a connectivity failure because
    the two need different fixes: this one usually means the model is
    unavailable or was rejected, not that the key or the network is broken.
    """


def _extract_content(payload: object) -> str:
    """Pull the completion text out of a chat-completion response body.

    OpenRouter and similar aggregators return HTTP 200 even when the request
    could not be served -- no endpoint available for the model, content
    filtered, upstream provider error -- with the failure described inside
    the JSON body instead of the status code. ``payload["choices"][0]`` on an
    empty list is a real response shape, not a hypothetical one, and it must
    raise something the callers already catch rather than an IndexError or
    TypeError that was never in their except clause. Every failure mode here
    raises ProviderResponseError, so one exception type covers all of them.
    """
    if not isinstance(payload, dict):
        raise ProviderResponseError(f"response body is not a JSON object: {type(payload).__name__}")
    if error := payload.get("error"):
        raise ProviderResponseError(f"provider returned an error: {error}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderResponseError(f"no choices in response: {json.dumps(payload)[:300]}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ProviderResponseError(f"no text content in first choice: {json.dumps(choices[0])[:300]}")
    return content


def all_candidate_names() -> list[str]:
    """Every candidate name this bench could run, in the order they are declared.

    Used by the workflow's matrix-preparation step to fan out one job per
    candidate without duplicating the roster in YAML: the list lives once,
    in CANDIDATE_MODELS and the Mistral direct entry above, and this reads it
    back rather than keeping a second copy in sync by hand.
    """
    return ["mistral-small-3.1", *(name for name, _, _ in CANDIDATE_MODELS)]


def _bind(fn, endpoint, key, model, *, disable_reasoning=False, system_prompt=""):
    def _call(prompt: str) -> str:
        try:
            return fn(
                endpoint, key, model, prompt, timeout=CALL_TIMEOUT_SECONDS,
                disable_reasoning=disable_reasoning, system_prompt=system_prompt,
            )
        except urllib.error.HTTPError as error:
            print(f"  [warn] {model}: HTTP {error.code} {error.reason}", file=sys.stderr)
            return ""
        except (urllib.error.URLError, ProviderResponseError, KeyError, json.JSONDecodeError, TimeoutError) as error:
            # A provider error becomes empty text, which the engine already
            # treats as model_emitted_no_action -- consistent with how the
            # adapter treats a refused SafeModelClient call.
            print(f"  [warn] {model}: {type(error).__name__}: {error}", file=sys.stderr)
            return ""
        except Exception as error:  # noqa: BLE001 - see module docstring: any failure here
            # degrades to an empty response, it never crashes the script. A
            # provider integration talks to code we do not control, and its
            # failure modes are open-ended -- the case that motivated this
            # clause was OpenRouter returning HTTP 200 with an empty choices
            # list, which is neither a network error nor a KeyError.
            print(f"  [warn] {model}: unexpected {type(error).__name__}: {error}", file=sys.stderr)
            return ""

    return _call


def _preflight(name: str, endpoint: str, key: str, model: str, *, disable_reasoning: bool = False) -> tuple[bool, str]:
    """One short, short-timeout call per candidate before committing to the full bench.

    The run that motivated this function spent 10.5 minutes discovering that
    most candidates were unreachable, because each one was given the full
    per-case budget before its failure became visible. A bad key or an
    unrecognised model slug almost always fails fast (an auth or not-found
    response arrives in well under a second); a preflight call with a short
    timeout catches that in seconds per candidate instead of minutes.

    Returns (reachable, reason) so the reason survives into the results file
    rather than existing only as a line on stderr -- when every candidate
    fails, that reason is the entire useful output of the run.
    """
    try:
        # the preflight asks only whether the model is there: a reasoning answer would outlast its timeout
        response = _http_chat_completion(
            endpoint, key, model, "Reply with the single word: ready",
            timeout=PREFLIGHT_TIMEOUT_SECONDS,
            disable_reasoning=True if disable_reasoning == REASONING_ON else disable_reasoning,
        )
        if not response.strip():
            print(f"  [preflight] {model}: reachable but returned empty text", file=sys.stderr)
            return True, "reachable, empty response to preflight"
        return True, "reachable"
    except urllib.error.HTTPError as error:
        # Distinguished from a generic URLError because the status code is the
        # single most useful diagnostic: 401/403 means the key, 404 means the
        # model slug, 429 means rate limiting. Guessing between those from a
        # generic message is what makes a failed run hard to act on.
        detail = f"HTTP {error.code} {error.reason}"
        print(f"  [preflight] {model}: unreachable ({detail}), skipping the full bench for it", file=sys.stderr)
        return False, detail
    except (urllib.error.URLError, ProviderResponseError, KeyError, json.JSONDecodeError, TimeoutError) as error:
        detail = f"{type(error).__name__}: {error}"
        print(f"  [preflight] {model}: unreachable ({detail}), skipping the full bench for it", file=sys.stderr)
        return False, detail
    except Exception as error:  # noqa: BLE001 - see _bind: any unexpected provider
        # behaviour must degrade to a reported, catchable outcome, never a
        # script crash. This is the same defensive posture as _bind's final
        # clause, kept here too because _preflight has its own except chain
        # rather than calling through _bind.
        detail = f"unexpected {type(error).__name__}: {error}"
        print(f"  [preflight] {model}: unreachable ({detail}), skipping the full bench for it", file=sys.stderr)
        return False, detail
