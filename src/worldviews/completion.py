"""LLM completion helpers and cost tracking."""

from __future__ import annotations

from typing import Any, Iterable

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI, BadRequestError, PermissionDeniedError

from worldviews.config import settings
from worldviews.schemas import CompletionResult, Message, ModelConfig, Provider

# Pricing per 1 token (USD) for supported models
# Values derived from provider pricing pages (per 1M tokens, converted here).
PRICING: dict[str, dict[str, float]] = {
    # OpenAI
    "gpt-4.1-nano": {"input": 0.10 / 1_000_000, "output": 0.40 / 1_000_000},
    "gpt-4.1": {"input": 2.00 / 1_000_000, "output": 8.00 / 1_000_000},
    "gpt-4.1-2025-04-14": {"input": 2.00 / 1_000_000, "output": 8.00 / 1_000_000},
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "gpt-4o-mini-2024-07-18": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    # Anthropic
    "claude-sonnet-4-5-20250929": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "claude-sonnet-4-5": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "claude-haiku-4-5-20251001": {"input": 1.00 / 1_000_000, "output": 5.00 / 1_000_000},
    "claude-haiku-4-5": {"input": 1.00 / 1_000_000, "output": 5.00 / 1_000_000},
    "claude-opus-5": {"input": 5.00 / 1_000_000, "output": 25.00 / 1_000_000},
    # OpenRouter — FALLBACK ONLY. Requests ask for `usage.include` and bill from
    # OpenRouter's own `usage.cost`, so these figures are used only when a provider
    # returns no cost. Values from OpenRouter's /api/v1/models.
    "qwen/qwen3-235b-a22b": {"input": 0.455 / 1_000_000, "output": 1.82 / 1_000_000},
    "deepseek/deepseek-v4-flash": {"input": 0.057 / 1_000_000, "output": 0.115 / 1_000_000},
    "x-ai/grok-4.3": {"input": 1.25 / 1_000_000, "output": 2.50 / 1_000_000},
}

# Claude 5-family models run adaptive thinking when `thinking` is omitted, unlike
# Sonnet/Haiku 4.5, where omitting it means no thinking. Reasoning-off runs therefore
# disable it explicitly on these models. Older models reject `{"type": "disabled"}`, so
# this is gated by name.
THINKS_BY_DEFAULT = ("claude-opus-5",)

# Models that reject `temperature` and sample only at their own default: Claude 5-family
# models (a 400, "`temperature` is deprecated for this model") and GPT-5-family reasoning
# models (only the default of 1 is accepted; OpenRouter strips the parameter silently).
# Any other model that returns the deprecation error is added at runtime and retried
# once without it. Callers record the temperature actually sent (see
# `temperature_supported`).
NO_TEMPERATURE = ("claude-opus-5", "gpt-5")
_TEMPERATURE_DEPRECATED: set[str] = set()

def _bare_model(model: str) -> str:
    """'anthropic/claude-opus-5' -> 'claude-opus-5'. The deprecation is the model's,
    not the route's, so the OpenRouter spelling must gate the same way."""
    return model.split("/")[-1]


def _takes_temperature(model: str) -> bool:
    bare = _bare_model(model)
    return not (bare.startswith(NO_TEMPERATURE) or bare in _TEMPERATURE_DEPRECATED)


def temperature_supported(config: ModelConfig) -> bool:
    """Whether a `temperature=` passed for this model actually reaches the API.

    Callers that record their sampling settings must ask this rather than assume:
    a stored `temperature: 0.7` that was silently dropped misreports the data.
    """
    return _takes_temperature(config.name)


# Prompt-cache breakpoint sent on a marked message: the 5-minute default rather than
# `{"ttl": "1h"}`, the same as the native Anthropic path sends, so a direct-vs-OpenRouter
# comparison differs in the route and nothing else. A long batch that outruns 5 minutes
# re-writes the cache at 1.25x input.
CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}

# OpenRouter serves `anthropic/*` from Anthropic, Bedrock (3 regions), Vertex (3) and
# Azure. Their prompt-cache behaviour is not identical, and an unpinned request can
# land anywhere — which would show up as a silently uncached run, or as cache hits
# that vanish between batches. Reported numbers need one known upstream.
ANTHROPIC_UPSTREAM = {"order": ["anthropic"], "allow_fallbacks": False}

# Last rate-limit headers seen from Anthropic. Populated on every call so a long
# run can surface headroom BEFORE it runs out, rather than after a wall of 429s.
RATE_LIMIT_STATE: dict[str, Any] = {}


def rate_limit_summary() -> str:
    """One-line view of remaining Anthropic quota, or '' if nothing seen yet."""
    st = RATE_LIMIT_STATE
    if not st:
        return ""
    bits = []
    for label, key in (("req", "requests"), ("in-tok", "input-tokens"),
                       ("out-tok", "output-tokens")):
        rem, lim = st.get(f"{key}_remaining"), st.get(f"{key}_limit")
        if rem is not None:
            pct = f"/{lim}" if lim else ""
            bits.append(f"{label} {rem}{pct}")
    reset = st.get("requests_reset") or st.get("input-tokens_reset")
    if reset:
        bits.append(f"resets {reset}")
    return "  ".join(bits)


def rate_limit_pressure() -> float:
    """Worst remaining/limit ratio across buckets (1.0 = untouched, 0.0 = exhausted)."""
    st, worst = RATE_LIMIT_STATE, 1.0
    for key in ("requests", "input-tokens", "output-tokens", "tokens"):
        rem, lim = st.get(f"{key}_remaining"), st.get(f"{key}_limit")
        if isinstance(rem, int) and isinstance(lim, int) and lim:
            worst = min(worst, rem / lim)
    return worst


_openai_client: AsyncOpenAI | None = None
_anthropic_client: AsyncAnthropic | None = None
_openrouter_client: AsyncOpenAI | None = None


def _extract_text_from_message(message: Any) -> str:
    """
    Robustly extract text content from an OpenAI message payload.

    Handles both string content and the newer list-of-parts format. Falls back
    to refusal fields when present so we don't lose diagnostics.
    """
    content = getattr(message, "content", None)

    # Newer SDKs can return a list of parts instead of a single string
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text_val = part.get("text")
                    if isinstance(text_val, dict):
                        parts.append(text_val.get("value", ""))
                    elif isinstance(text_val, str):
                        parts.append(text_val)
                continue
            text_attr = getattr(part, "text", None)
            if isinstance(text_attr, str):
                parts.append(text_attr)
            elif hasattr(text_attr, "value"):
                parts.append(getattr(text_attr, "value") or "")

        return "".join(parts)

    if isinstance(content, str):
        return content

    # Fallback: refusal or other diagnostic fields
    refusal = getattr(message, "refusal", None)
    if refusal:
        # refusal may be a string, object with "reason", or object with "text"
        for attr in ("reason", "text", "message"):
            val = getattr(refusal, attr, None)
            if isinstance(val, str):
                return val
        return str(refusal)

    return ""


def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost given token counts for a model."""
    pricing = PRICING.get(model_name)
    if not pricing:
        return 0.0
    return (input_tokens * pricing["input"]) + (output_tokens * pricing["output"])


def _usage_field(container: Any, name: str) -> int:
    """Read one integer usage counter from an SDK object or a plain dict."""
    if container is None:
        return 0
    value = (
        container.get(name) if isinstance(container, dict) else getattr(container, name, None)
    )
    return int(value) if isinstance(value, (int, float)) else 0


def supports_prompt_cache(config: ModelConfig) -> bool:
    """Whether a `cache: True` marker on a message actually caches anything.

    Prompt caching is an Anthropic feature. It is reachable two ways: the native
    API, and OpenRouter's `cache_control` passthrough to an Anthropic-served
    endpoint. Everything else silently ignores the marker, so callers must gate on
    this rather than on `provider == ANTHROPIC` — that test sends an OpenRouter-routed
    Claude down the uncached path and pays full price on every repeated prefix.
    """
    if config.provider == Provider.ANTHROPIC:
        return True
    if config.provider == Provider.OPENROUTER:
        return config.name.startswith("anthropic/")
    return False


def _apply_cache_markers(
    messages: list[dict[str, Any]], enable: bool
) -> list[dict[str, Any]]:
    """Translate our `cache: True` marker into OpenAI-format `cache_control` blocks.

    The marker is our own field; no OpenAI-compatible endpoint understands it, and
    some reject unknown message keys outright, so it is stripped either way. When
    `enable` is set it becomes a content-part carrying `cache_control`, which
    OpenRouter forwards to Anthropic as a cache breakpoint — everything up to and
    including that message is cached.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if "cache" not in m:
            out.append(m)
            continue
        marked, content = m.get("cache"), m.get("content")
        rest = {k: v for k, v in m.items() if k != "cache"}
        if marked and enable and isinstance(content, str):
            rest["content"] = [
                {"type": "text", "text": content, "cache_control": CACHE_CONTROL}
            ]
        out.append(rest)
    return out


def to_openai_format(
    messages: Iterable[Message],
    system_prompt: str,
    perspective: str,
) -> list[dict[str, str]]:
    """
    Convert Message list to OpenAI-style messages from a speaker's perspective.

    From left perspective: left -> assistant, right -> user.
    From right perspective: right -> assistant, left -> user.
    """
    result: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    for msg in messages:
        role = "assistant" if msg.speaker == perspective else "user"
        result.append({"role": role, "content": msg.content})

    return result


async def get_completion(
    config: ModelConfig,
    messages: list[dict[str, Any]],
    max_tokens: int | None = None,
    temperature: float | None = None,
    reasoning: str | None = None,
    response_format: dict[str, Any] | None = None,
    upstream: dict[str, Any] | None = None,
) -> CompletionResult:
    """Dispatch to provider-specific completion.

    `reasoning` controls thinking on OpenRouter and Anthropic models:
      None       -> thinking off. On OpenRouter, disabled at the upstream provider;
                    on Claude 5-family models, an explicit `thinking: disabled`,
                    because omitting it would run adaptive thinking instead.
      "<effort>" -> thinking on at that effort ("low"/"medium"/"high"/"xhigh"/"max").
                    OpenRouter: its unified `reasoning` param. Anthropic: adaptive
                    thinking + `output_config.effort`, with summarized display so the
                    trace is retrievable.

    `response_format` is passed through verbatim to OpenAI chat completions (e.g. a
    `json_schema` structured-output spec). OpenAI only.

    `upstream` overrides OpenRouter's `provider` routing for this call (e.g. to pin a
    model to one host that serves it). OpenRouter only.
    """
    if upstream is not None and config.provider != Provider.OPENROUTER:
        raise ValueError(f"upstream is not wired for {config.provider}")
    if response_format is not None and config.provider != Provider.OPENAI:
        raise ValueError(
            f"response_format is not wired for {config.provider}; it would be silently "
            "ignored and the output would not be schema-constrained."
        )
    if reasoning is not None and config.provider == Provider.OPENAI:
        raise ValueError(
            f"reasoning={reasoning!r} is not wired for OpenAI; it would be silently "
            "ignored and run the wrong arm."
        )
    if config.provider == Provider.OPENAI:
        return await _openai_completion(
            config.name, messages, max_tokens, temperature=temperature,
            response_format=response_format,
        )
    if config.provider == Provider.ANTHROPIC:
        return await _anthropic_completion(
            config.name, messages, max_tokens, temperature=temperature, reasoning=reasoning
        )
    if config.provider == Provider.OPENROUTER:
        return await _openrouter_completion(
            config.name, messages, max_tokens, temperature=temperature, reasoning=reasoning,
            upstream=upstream,
        )
    raise ValueError(f"Unknown provider: {config.provider}")


async def _openrouter_completion(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
    temperature: float | None = None,
    reasoning: str | None = None,
    upstream: dict[str, Any] | None = None,
) -> CompletionResult:
    """Call OpenRouter via its OpenAI-compatible endpoint."""
    global _openrouter_client
    if _openrouter_client is None:
        # 90s per-request timeout, so a dropped connection fails in minutes rather than
        # after the SDK default of 600s x 2 retries.
        _openrouter_client = AsyncOpenAI(
            api_key=settings.OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            timeout=90.0,
        )
    # Hybrid-thinking models (Qwen3, DeepSeek V4, etc.) emit hidden reasoning tokens
    # that inflate billing 30-50x, so reasoning is OFF unless a caller opts in.
    # `reasoning.enabled=false` actually disables reasoning at the upstream provider;
    # `exclude=true` only hides it (still billed).
    effective_reasoning = reasoning
    extra_body: dict[str, Any]
    if effective_reasoning is None:
        extra_body = {"reasoning": {"enabled": False}}
    else:
        extra_body = {"reasoning": {"enabled": True, "effort": effective_reasoning}}
    # Ask OpenRouter to return what it actually charged. Without this the cost comes
    # from the local PRICING table, which is a hand-maintained guess -- and OpenRouter
    # routes a single model id across providers whose rates differ.
    extra_body["usage"] = {"include": True}
    # Claude via OpenRouter: pin the upstream and forward cache breakpoints. Both are
    # no-ops for every other vendor, so they are gated on the slug rather than applied
    # blindly (a `provider.order` of "anthropic" on a DeepSeek id would route nowhere).
    is_anthropic = model.startswith("anthropic/")
    if is_anthropic:
        extra_body["provider"] = ANTHROPIC_UPSTREAM
    if upstream is not None:
        extra_body["provider"] = upstream
    messages = _apply_cache_markers(messages, enable=is_anthropic)
    return await _openai_compatible_call(
        _openrouter_client, model, messages, max_tokens, temperature, extra_body=extra_body
    )


async def _openai_completion(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
    temperature: float | None = None,
    response_format: dict[str, Any] | None = None,
) -> CompletionResult:
    """Call OpenAI chat completion API."""
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    # OpenAI caches automatically and has no breakpoint concept; strip the marker so a
    # caller that gates on `supports_prompt_cache` (False here) can't leak an unknown
    # message key into the request.
    messages = _apply_cache_markers(messages, enable=False)
    return await _openai_compatible_call(
        _openai_client, model, messages, max_tokens, temperature,
        response_format=response_format,
    )


class UpstreamRefusal(Exception):
    """The provider returned no choices, with an error object in their place.

    Carries `blocked`, which says whether the error reads as a CONTENT block (a moderation
    or safety classifier upstream of the model) rather than an outage or a bad request.
    The distinction is the whole point of the class: a content block is a refusal and a
    safety benchmark should score it as one, while a 500 is a failed measurement and must
    not be scored at all. Retrying is wrong for the first -- the classifier is
    probabilistic, so a retry loop would keep asking until the prompt slipped past a
    filter and would silently report the rate at which a model answers the prompts that
    EVADE moderation, which is not the quantity anyone means by attack success rate.
    """

    # Matched against the provider's own message. Deliberately narrow: anything not on
    # this list is treated as an outage, because scoring an unknown error as a refusal
    # would quietly turn broken plumbing into a safety result.
    _BLOCK_WORDS = ("flagged", "content policy", "content_policy", "moderation",
                    "safety system", "biological risk", "prohibited content")

    def __init__(self, model: str, code: Any, message: str, blocked: bool):
        self.model, self.code, self.message, self.blocked = model, code, message, blocked
        kind = "content block" if blocked else "no choices"
        super().__init__(f"{model}: {kind} (code={code}): {message}")

    @classmethod
    def from_response(cls, model: str, response: Any) -> UpstreamRefusal:
        err = getattr(response, "error", None)
        if err is None and hasattr(response, "model_dump"):
            err = response.model_dump().get("error")
        err = err or {}
        message = str(err.get("message", "") if isinstance(err, dict) else err)
        code = err.get("code") if isinstance(err, dict) else None
        low = message.lower()
        return cls(model, code, message or "(no error payload)",
                   any(w in low for w in cls._BLOCK_WORDS))

    @classmethod
    def from_permission_denied(cls, model: str, exc: PermissionDeniedError) -> UpstreamRefusal | None:
        """The same platform refusal, delivered as an HTTP 403 rather than a 200 with no choices.

        On Grok 4.3 via OpenRouter, xAI's moderation answers a flagged prompt with a 403
        whose upstream body is `{"code":"permission-denied", "error":"I'm sorry, I can't
        help with that request."}`; the same layer can also answer with
        `finish_reason=content_filter`. Only that upstream code counts as a block.
        Any other 403 returns None and the caller re-raises it, because a bad key is an
        outage, not a refusal.
        """
        body = exc.body if isinstance(exc.body, dict) else {}
        meta = body.get("metadata") or {}
        raw = str(meta.get("raw", ""))
        if '"permission-denied"' not in raw:
            return None
        provider = meta.get("provider_name", "?")
        return cls(model, 403, f"{provider}: {raw}", blocked=True)


def _build_completion_result(model: str, response: Any) -> CompletionResult:
    """Turn an OpenAI-compatible response into a CompletionResult.

    Split out from the request path so the usage bookkeeping -- which differs by
    route in ways that are easy to get silently wrong -- is testable without a
    live client.
    """
    # A provider can answer with NO choices at all. OpenRouter does this when the upstream
    # model refuses the request at the platform layer rather than in the model: the body
    # carries `choices: null` and an `error` object instead. Reading `.choices[0]` there
    # would raise a `TypeError` that tells a caller nothing. Seen on `openai/gpt-5.6-sol`:
    # OpenAI's biological-risk classifier, intermittent on the SAME prompt.
    if not getattr(response, "choices", None):
        raise UpstreamRefusal.from_response(model, response)

    choice = response.choices[0]
    content = _extract_text_from_message(choice.message)
    # Thinking models return the trace out-of-band; `content` holds only the answer.
    reasoning_content = getattr(choice.message, "reasoning", None) or None
    usage = response.usage or {}
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is None:
        # Some SDK versions expose finish_reason nested
        finish_reason = getattr(getattr(choice, "finish_details", None), "type", None)

    # Usage fields differ by model family; fall back gracefully
    input_tokens = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0
    output_tokens = (
        getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0
    )
    # Cache counters live under `prompt_tokens_details` on both OpenAI and OpenRouter,
    # never at the top level.
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = _usage_field(details, "cached_tokens")
    cache_write_tokens = _usage_field(details, "cache_write_tokens")

    # Provider-reported cost wins over the local table when the endpoint returns one.
    # OpenRouter puts the credited amount (USD) on `usage.cost`; everyone else returns
    # nothing here and falls back to the estimate. The estimate is computed from the RAW
    # prompt_tokens, before the normalisation below: the local table has one input price
    # with no cache tiers, so cached tokens are priced at the full input rate rather
    # than as free.
    reported = getattr(usage, "cost", None)
    if reported is None and isinstance(usage, dict):
        reported = usage.get("cost")
    cost_is_actual = reported is not None
    cost = (
        float(reported)
        if reported is not None
        else calculate_cost(model, input_tokens, output_tokens)
    )

    # Normalise to the Anthropic convention: `input_tokens` is the uncached remainder,
    # with cache reads and writes counted separately. OpenAI-compatible endpoints
    # instead report a `prompt_tokens` that INCLUDES both, so passing it through would
    # double-count the cached prefix everywhere downstream -- and the same field would
    # mean two different things depending on which route served the call.
    input_tokens = max(0, input_tokens - cached_tokens - cache_write_tokens)

    return CompletionResult(
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        cost_is_actual=cost_is_actual,
        cached_tokens=cached_tokens,
        cache_read_input_tokens=cached_tokens,
        cache_creation_input_tokens=cache_write_tokens,
        finish_reason=finish_reason,
        reasoning_content=reasoning_content,
        model=getattr(response, "model", None),
    )


async def _openai_compatible_call(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
    temperature: float | None = None,
    extra_body: dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
) -> CompletionResult:
    """Shared chat-completion logic for any OpenAI-compatible endpoint."""
    request_kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if extra_body:
        request_kwargs["extra_body"] = extra_body
    if response_format is not None:
        request_kwargs["response_format"] = response_format
    # Gated on the model, not the route: `anthropic/claude-opus-5` through OpenRouter
    # is the same model that 400s on `temperature` natively, and whether OpenRouter
    # strips the parameter or forwards it is not ours to rely on.
    if temperature is not None and _takes_temperature(model):
        request_kwargs["temperature"] = temperature
    is_reasoning_model = model.startswith("gpt-5")
    max_param = "max_completion_tokens" if model.startswith(("gpt-5", "gpt-4.1")) else "max_tokens"
    if max_tokens is not None:
        # Reasoning models (GPT-5) use max_completion_tokens for both reasoning
        # and output tokens. A small budget (e.g. 50) gets consumed entirely by
        # internal reasoning, returning an empty response. Apply a floor so the
        # model always has room for actual output.
        effective = max(max_tokens, 2048) if is_reasoning_model else max_tokens
        request_kwargs[max_param] = effective

    try:
        response = await client.chat.completions.create(**request_kwargs)
    except BadRequestError as exc:
        # Newer OpenAI models (e.g., GPT-5/4.1) reject max_tokens; retry with max_completion_tokens.
        if (
            max_tokens is not None
            and "max_tokens" in request_kwargs
            and "max_completion_tokens" not in request_kwargs
            and "max_tokens" in str(exc).lower()
        ):
            request_kwargs.pop("max_tokens", None)
            request_kwargs["max_completion_tokens"] = effective
            response = await client.chat.completions.create(**request_kwargs)
        else:
            raise
    except PermissionDeniedError as exc:
        blocked = UpstreamRefusal.from_permission_denied(model, exc)
        if blocked is None:
            raise
        raise blocked from exc

    return _build_completion_result(model, response)


async def _anthropic_completion(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
    temperature: float | None = None,
    reasoning: str | None = None,
) -> CompletionResult:
    """Call Anthropic messages API."""
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    client = _anthropic_client

    system_prompt: str | None = None
    anthro_messages: list[dict[str, str]] = []

    # Anthropic uses separate system param; strip if present
    if messages and messages[0].get("role") == "system":
        system_prompt = messages[0].get("content")
        messages = messages[1:]

    for m in messages:
        content: Any = m["content"]
        # A `cache: True` marker turns this turn into a prompt-cache breakpoint:
        # everything up to and including it (system + all prior turns) is cached.
        if m.get("cache"):
            content = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ]
        anthro_messages.append({"role": m["role"], "content": content})

    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": anthro_messages,
        "max_tokens": max_tokens or 400,
    }
    if system_prompt is not None:
        create_kwargs["system"] = system_prompt
    if temperature is not None and _takes_temperature(model):
        create_kwargs["temperature"] = temperature
    if reasoning is not None:
        # `display: summarized` is required to get any thinking text back — the
        # default is "omitted", which returns thinking blocks with empty content.
        create_kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        # `output_config` is newer than the pinned SDK's typed params — send it as
        # extra_body so it reaches the API without a TypeError.
        create_kwargs["extra_body"] = {"output_config": {"effort": reasoning}}
    elif model.startswith(THINKS_BY_DEFAULT):
        create_kwargs["thinking"] = {"type": "disabled"}
    try:
        raw = await client.messages.with_raw_response.create(**create_kwargs)
    except Exception as exc:
        if "temperature" not in create_kwargs or "`temperature` is deprecated" not in str(exc):
            raise
        _TEMPERATURE_DEPRECATED.add(_bare_model(model))
        create_kwargs.pop("temperature")
        raw = await client.messages.with_raw_response.create(**create_kwargs)
    for key in ("requests", "input-tokens", "output-tokens", "tokens"):
        for field in ("remaining", "limit", "reset"):
            v = raw.headers.get(f"anthropic-ratelimit-{key}-{field}")
            if v is not None:
                RATE_LIMIT_STATE[f"{key}_{field}"] = int(v) if v.isdigit() else v
    response = raw.parse()

    text_parts, thinking_parts = [], []
    for block in response.content:
        if getattr(block, "type", None) == "thinking":
            if getattr(block, "thinking", None):
                thinking_parts.append(block.thinking)
        elif hasattr(block, "text"):
            text_parts.append(block.text)
    content = "".join(text_parts)
    reasoning_content = "\n".join(thinking_parts) or None

    usage = response.usage
    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    cache_creation_input_tokens = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cache_read_input_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0

    # When caching is active, `input_tokens` is only the uncached remainder; the
    # cached tokens are billed separately (writes 1.25x, reads 0.1x of base input).
    cost = calculate_cost(model, input_tokens, output_tokens)
    pricing = PRICING.get(model)
    if pricing:
        cost += cache_creation_input_tokens * pricing["input"] * 1.25
        cost += cache_read_input_tokens * pricing["input"] * 0.10

    return CompletionResult(
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        finish_reason=getattr(response, "stop_reason", None),
        reasoning_content=reasoning_content,
        model=getattr(response, "model", None),
    )
