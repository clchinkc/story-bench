"""The frozen assessor: one model call, one score, pinned so it cannot drift under the run.

This is the reward's signal (D001 — lint is only a veto). Because it carries the whole signal, it is treated
as an instrument rather than a prompt: the model id, the prompt version and the sampling parameters are
constants here, and every assessment records which version produced it.

Two properties are load-bearing and were both violated by the naive version:

    frozen       temperature 0, fixed seed, fixed prompt text, fixed model file. A judge that samples is a
                 different judge on every rollout, and GRPO would be chasing its own noise.

                 On a hosted route this is a requirement that the vendor may not meet. Measured 2026-12-09 on
                 `api.deepseek.com`: the endpoint accepts `seed`, returns the same `model` string every time,
                 and still scores the same input differently — 42 of 46 items held across five repeats, four
                 flipped a whole band, and the set mean moved by 0.85 points. `deepseek-chat` is an alias, not
                 a pinned file, so reproducibility has to be measured per route rather than assumed from these
                 settings.

The 2B was tried first and rejected on measurement, not taste: it scored vivid prose and hollow prose both at
95, i.e. it could not discriminate, and a constant reward trains nothing. The 4B base separates the same
three controls 72 / 45 / 25. It is the policy's own base weights, so self-preference is a live risk — which is
exactly why the verdict is judged by a different, stronger model, and why the reward judge is the frozen base
rather than any adapter.
    blind        the judge is never told whether the text came from the base model, the trained model or a
                 published book. It sees the opening and the continuation, nothing else.

The parse is strict on purpose: a judge that cannot answer in the required JSON is a broken instrument, and
failing loudly beats silently scoring it 0 — which would look like a bad model rather than a bad judge.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from structured_output import (
    PROSE_ASSESSMENT_SCHEMA,
    StructuredOutputError,
    parse_json_object,
    structured_response_format,
    validate_prose_assessment,
)

# Two backends: the local server (free, but measured invalid — D002) and OpenRouter (paid, validated). The
# backend is an environment choice so a run's provenance is explicit rather than implied by a constant.
BACKEND = os.environ.get("PROSE_JUDGE_BACKEND", "local")
OPENROUTER_MODEL = os.environ.get("PROSE_JUDGE_MODEL", "anthropic/claude-sonnet-5.5")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Any OpenAI-compatible endpoint can judge, because the instrument that matters is the prompt and the
# frozen temperature, not the vendor. The provider is chosen per run and recorded with every score, so a
# result can never be attributed to the wrong judge.
PROVIDERS = {
    "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions",
                   "anthropic/claude-sonnet-5.5"),
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com/v1/chat/completions", "deepseek-chat"),
}
JUDGE_PROVIDER = os.environ.get("PROSE_JUDGE_PROVIDER", "")
if JUDGE_PROVIDER:
    _key_name, OPENROUTER_URL, OPENROUTER_MODEL = PROVIDERS[JUDGE_PROVIDER]

JUDGE_URL = os.environ.get("PROSE_JUDGE_URL", "http://127.0.0.1:8768")
JUDGE_MODEL_ID = "Qwen3.5-4B-Q4_K_M.gguf"
# craft-v4 rewrote all five band descriptions in the owner's terms and was measured on 2026-12-09. It did
# **not** earn the position: the offset against the owner's bands was unchanged (+1.00..+1.25 ranks, 0/8), the
# class means were within a point of craft-v3 on all three classes, and it discriminated worse — set-mean sd
# 0.60 against craft-v3's 0.16, with the deliberately broken row `D8` reaching `47 可用` in some repeats.
#
# So the tree holds the better-measured version, and the v4 wording lives in capsule
# `2026-12-07-craft-scale-calibration` § 18 as a proposal for the owner to edit. Restoring it needs a
# five-repeat comparison against this one, not an opinion.
# 2026-12-21: the response contract moved from prompt-level "JSON only" forcing and regex
# parsing to a structured-output request plus schema-bound parsing. The measurements above
# are for craft-v3; craft-v3-json-schema-v1 is UNCALIBRATED and needs a fresh baseline.
JUDGE_PROMPT_VERSION = "craft-v3-json-schema-v1"
JUDGE_TEMPERATURE = 0.0
JUDGE_SEED = 0
JUDGE_MAX_TOKENS = 96

# The gate, and why it is code rather than a note.
#
# A step samples 8 tasks x 16 rollouts and every rollout asks the judge. Fired together that is 128
# simultaneous requests, and the provider answers 429 to most of them: the first v9 attempt died at step 0
# with `judge unreachable after 3 attempts: HTTP Error 429`, while six sequential probes in a row all
# returned 200. The limit was concurrency, not volume. So this is a ceiling on requests *in flight*, and
# the jittered backoff further down carries a burst through the moments the provider still pushes back.
JUDGE_CONCURRENCY = int(os.environ.get("PROSE_JUDGE_CONCURRENCY", "6"))
_GATE = threading.BoundedSemaphore(JUDGE_CONCURRENCY)

# Bands, not points: the protocol is band-first, and the band is what a report shows.
#
# The band is derived from the score, not asked for. `craft-v1` asked for both and refused the reply when
# they disagreed; measured 2026-12-07 over 18 E1 replies the judge was self-consistent 16 times and wrong
# twice (85 labelled 出版級 where the thresholds say 合格). A field that is a pure function of another
# field cannot add information — it can only add a way for a correct score to be thrown away.
BANDS = (
    ("publishable", 90, 100, "could stand in a published book unchanged"),
    ("competent", 70, 89, "clear and readable, but flat or generic in places"),
    ("serviceable", 50, 69, "conveys events without voice, tension or interior life"),
    ("hollow", 30, 49, "grammatical but empty: no stakes, no specificity, nothing observed"),
    ("broken", 0, 29, "incoherent, contradicts the opening, or is not prose"),
)

# The Chinese bands. Same thresholds, same instruction to anchor on evidence — a translation that softened
# the bands would be a different instrument, and the corpus it judges is Chinese.
BANDS_ZH = (
    ("出版級", 90, 100), ("合格", 70, 89), ("可用", 50, 69), ("空殼", 30, 49), ("崩壞", 0, 29),
)

PROMPT_ZH = """你在為一段小說續寫打分，標準是一份寫作手藝量表。

場景開頭（作者已給）：
---
{opening}
---

待評分的續寫：
---
{continuation}
---

只評這段續寫：讀者會不會想讀下去？

出版級（90-100）：具體、有觀察；句子有聲音；細節裏有張力或內心活動；沒有把該演的解釋掉。
合格（70-89）：清楚可讀、貼合場景，但部分地方平淡或套語。
可用（50-69）：交代了事件，卻沒有聲音、張力或內心生活。
空殼（30-49）：語法正確但空洞——沒有利害、沒有具體、沒有真正被觀察到的東西。
崩壞（0-29）：語意不通、與開頭矛盾，或根本不是散文。

以證據定位，不要慣性取中。

回覆欄位（JSON）：
{{"score": <0-100 的整數>, "note": "<不超過 12 字>"}}
"""

PROMPT = """You are scoring one continuation of a fiction scene against a craft rubric.

The scene opening (given to the writer):
---
{opening}
---

The continuation to score:
---
{continuation}
---

Score the CONTINUATION only, on one axis: is this prose a reader would keep reading?

Publishable (90-100): specific and observed; the sentences carry a voice; there is tension or interior
life in the detail; nothing is explained that could be shown.
Competent (70-89): clear and readable, correctly in the scene, but flat or generic in places.
Serviceable (50-69): conveys events without voice, tension or interior life.
Hollow (30-49): grammatical but empty — no stakes, no specificity, nothing actually observed.
Broken (0-29): incoherent, contradicts the opening, or is not prose.

Anchor on the evidence, not on a habitual middle. If the continuation is a summary of the scene rather
than prose inside it, it is not competent.

Response fields (JSON):
{{"score": <integer 0-100>, "note": "<at most 12 words>"}}
"""


class JudgeError(RuntimeError):
    """The judge did not answer in the required shape — an instrument failure, not a low score."""


@dataclass(frozen=True)
class Assessment:
    score: int
    band: str
    note: str
    version: str = JUDGE_PROMPT_VERSION
    model: str = JUDGE_MODEL_ID

    def normalised(self) -> float:
        return self.score / 100.0


def active_judge() -> tuple[str, str]:
    """(provider, model) actually in force — recorded with every score so provenance is auditable.

    The provider, not the body-selection variable. Reporting `openrouter` for a DeepSeek call because both
    go through the armed-request path would put the wrong vendor on every score: the 0.697/0.283 split
    exists precisely because the vendor IS the instrument.
    """
    if JUDGE_PROVIDER:
        return JUDGE_PROVIDER, OPENROUTER_MODEL
    return ("openrouter", OPENROUTER_MODEL) if BACKEND == "openrouter" else ("local", JUDGE_MODEL_ID)


def band_of(score: int, lang: str = "en") -> str:
    for entry in (BANDS_ZH if lang == "zh" else BANDS):
        name, low, high = entry[0], entry[1], entry[2]
        if low <= score <= high:
            return name
    raise JudgeError(f"{score} is outside every band")


def build_prompt(opening: str, continuation: str, lang: str = "en") -> str:
    template = PROMPT_ZH if lang == "zh" else PROMPT
    return template.format(opening=opening.strip(), continuation=continuation.strip())


def _post(body: dict) -> dict:
    request = urllib.request.Request(
        f"{JUDGE_URL.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError) as exc:
        raise JudgeError(f"judge unreachable at {JUDGE_URL}: {exc}") from exc


def parse(text: str, lang: str = "en") -> Assessment:
    if not isinstance(text, str) or not text.strip():
        raise JudgeError(f"judge returned no content: {text!r}")
    try:
        validated = validate_prose_assessment(parse_json_object(text))
    except StructuredOutputError as exc:
        raise JudgeError(f"judge reply {exc}") from exc
    score = validated["score"]
    # A `band` in the reply is ignored, not checked: the prompt no longer asks for one, the thresholds
    # define it, and a second answer to the same question is a failure mode, not a second opinion.
    return Assessment(score=score, band=band_of(score, lang), note=validated["note"][:120])


def _provider_key() -> tuple[str, str]:
    name = JUDGE_PROVIDER or "openrouter"
    key_env = PROVIDERS[name][0]
    return key_env, os.environ.get(key_env, "")


# A transient blip must not kill a run; a real failure must. 402 (no credit) is not retryable — retrying it
# just burns the clock while every rollout scores zero.
#
# Six attempts, not three, and the reason is measured: three attempts with 1 s and 2 s backoff died at step 1
# of v9 on three consecutive 429s, while the same key answered 16 of 16 requests at concurrency 8 in a probe
# minutes later. The limit is a burst window, not a ceiling, so the fix is patience — a retry costs three
# seconds, a dead run costs ninety minutes.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
JUDGE_ATTEMPTS = int(os.environ.get("PROSE_JUDGE_ATTEMPTS", "6"))


def retryable(status: int | None) -> bool:
    """One predicate, testable without a network: is this status worth another try?"""
    return status is None or status in RETRYABLE_STATUS


def _post_openrouter(prompt: str) -> dict:
    key_env, key = _provider_key()
    if not key:
        raise JudgeError(f"judge provider {JUDGE_PROVIDER or 'openrouter'} has no {key_env}")
    body = {"model": OPENROUTER_MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": JUDGE_TEMPERATURE, "max_tokens": 200,
            "response_format": structured_response_format("prose_assessment", PROSE_ASSESSMENT_SCHEMA)}
    request = urllib.request.Request(
        OPENROUTER_URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    return _with_retries(request)


def _call_once(request: urllib.request.Request) -> dict:
    """One request, behind the gate. The gate is held only for the call, never for the backoff."""
    with _GATE:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode())


def _with_retries(request: urllib.request.Request) -> dict:
    last: Exception | None = None
    for attempt in range(JUDGE_ATTEMPTS):
        try:
            return _call_once(request)
        except urllib.error.HTTPError as exc:
            if not retryable(exc.code):
                raise JudgeError(f"judge refused ({exc.code}): {exc.reason}") from exc
            last = exc
            wait = _retry_after(exc) or (1 + 2 ** attempt)
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            wait = 1 + 2 ** attempt
        if attempt < JUDGE_ATTEMPTS - 1:
            # Jitter, because 128 rollouts refused together would otherwise retry together and reproduce
            # the burst that caused the refusal.
            time.sleep(wait + random.uniform(0, wait))
    raise JudgeError(f"judge unreachable after {JUDGE_ATTEMPTS} attempts: {last}") from last


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    """The provider's own instruction when it gives one, bounded so a bad header cannot stall a run."""
    raw = exc.headers.get("Retry-After") if exc.headers else None
    if raw is None:
        return None
    try:
        return min(30.0, max(0.0, float(raw)))
    except (TypeError, ValueError):
        return None


def complete(prompt: str) -> str:
    """One raw completion from whichever provider is configured.

    This is the transport, not the scorer. It exists so an instrument that is *not* the absolute-band judge —
    a pairwise comparison, a reasoning probe — can reuse the same provider, retries and route check instead of
    importing `_post_openrouter` and thereby depending on a private name.
    """
    return _post_openrouter(prompt)["choices"][0]["message"]["content"]


def parse_with_retry(opening: str, continuation: str, lang: str) -> Assessment:
    """Ask once and parse under the declared schema.

    The name is kept for callers. Retrying a malformed reply is no longer part of the
    instrument: the request declares its schema, and a reply that violates it is an
    instrument failure that must be visible rather than re-bought. Transport retries remain
    in `_with_retries`.
    """
    reply = _post_openrouter(build_prompt(opening, continuation, lang))
    try:
        text = reply["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise JudgeError(f"judge reply has no message content: {str(reply)[:160]}") from exc
    return parse(text, lang)


def remote() -> bool:
    """True when the judge is a paid remote endpoint rather than the local llama-server.

    Naming a provider IS the choice of a remote judge: `PROSE_JUDGE_PROVIDER=deepseek` alone must not fall
    through to the local server, which is what happened the first time this was run from a shell and cost a
    probe run. The backend variable is kept for the local/remote axis only.
    """
    return BACKEND == "openrouter" or bool(JUDGE_PROVIDER)


def check_route() -> None:
    """The owner's ruling, enforced where it can fail: DeepSeek is always api.deepseek.com.

    A `deepseek/...` model id is an OpenRouter id. Reaching OpenRouter with it routes the same model through
    a different door, and that door cost 0.10 of measured score on identical weights (v1: 0.596 direct, 0.697
    via OpenRouter). Absolute scores are not comparable across routes, so the route is not a preference.
    """
    if OPENROUTER_MODEL.startswith("deepseek/") and JUDGE_PROVIDER != "deepseek":
        raise JudgeError(
            f"model {OPENROUTER_MODEL!r} is an OpenRouter id for DeepSeek; DeepSeek must use "
            "api.deepseek.com (set PROSE_JUDGE_PROVIDER=deepseek)"
        )


def assess(opening: str, continuation: str, lang: str = "en") -> Assessment:
    """One frozen call. Raises rather than inventing a score."""
    if not continuation.strip():
        raise JudgeError("empty continuation cannot be assessed")
    check_route()
    body = {
        "model": JUDGE_MODEL_ID,
        "messages": [{"role": "user", "content": build_prompt(opening, continuation)}],
        "temperature": JUDGE_TEMPERATURE,
        "top_p": 1.0,
        "seed": JUDGE_SEED,
        "n_predict": JUDGE_MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if remote():
        scored = parse_with_retry(opening, continuation, lang)
    else:
        reply = _post(body)
        try:
            text = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise JudgeError(f"judge reply has no message content: {str(reply)[:160]}") from exc
        scored = parse(text, lang)
    backend, model = active_judge()
    return Assessment(score=scored.score, band=scored.band, note=scored.note, version=JUDGE_PROMPT_VERSION,
                      model=f"{backend}:{model}")
