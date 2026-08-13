# SPDX-License-Identifier: Apache-2.0
"""Minimal async judge client for the LLM-as-a-judge reward.

Wraps ``openai.AsyncOpenAI`` (already a slime dependency) with the pieces the
reward needs: a concurrency bound, structured output, token accounting, and
graceful degradation when a server rejects an optional parameter.

Any OpenAI-compatible endpoint works. To judge with a locally served model::

    python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000

then set ``judge.api_base: http://127.0.0.1:30000/v1`` in the config.

API keys are read from the environment (``MBPP_JUDGE_API_KEY``, else
``OPENAI_API_KEY``) and never from the config file -- slime copies ``args`` into
the W&B run config, so a key placed in the YAML would be uploaded with the run.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

ZERO_USAGE: dict[str, float] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

# Parameters a server may reject. On the first failure we drop the offending
# one and retry, then remember the decision for the rest of the run so we are
# not paying for a doomed request every single call.
_OPTIONAL_PARAMS = ("response_format", "reasoning_effort", "temperature", "top_logprobs", "logprobs")

_clients: dict[tuple, Any] = {}
_client_lock = threading.Lock()

_semaphore: asyncio.Semaphore | None = None
_semaphore_lock = threading.Lock()

_unsupported: set[tuple[str | None, str, str]] = set()


@dataclass
class JudgeResponse:
    """What the reward needs back from one judge call."""

    content: str | None
    raw: Any
    usage: dict[str, float]


def get_client(cfg) -> Any:
    """Return a cached ``AsyncOpenAI`` for this judge config.

    ``OPENAI_API_KEY`` is used only for OpenAI's own endpoint. A custom base
    URL receives ``MBPP_JUDGE_API_KEY`` when explicitly set, otherwise a dummy
    token suitable for an unauthenticated local server. This prevents an
    OpenAI credential from being forwarded to an arbitrary endpoint.
    """
    from openai import AsyncOpenAI

    explicit_key = os.environ.get("MBPP_JUDGE_API_KEY")
    if cfg.api_base:
        api_key = explicit_key or "local"
    else:
        api_key = explicit_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("No judge API key. Set MBPP_JUDGE_API_KEY or OPENAI_API_KEY.")
    key = (cfg.api_base, api_key, cfg.max_retries, cfg.timeout_s)
    client = _clients.get(key)
    if client is not None:
        return client
    with _client_lock:
        if key not in _clients:
            _clients[key] = AsyncOpenAI(
                base_url=cfg.api_base,
                api_key=api_key,
                max_retries=cfg.max_retries,
                timeout=cfg.timeout_s,
            )
    return _clients[key]


def get_judge_semaphore(limit: int) -> asyncio.Semaphore:
    """Bound concurrent judge calls, separately from sandbox concurrency."""
    global _semaphore
    if _semaphore is None:
        with _semaphore_lock:
            if _semaphore is None:
                _semaphore = asyncio.Semaphore(max(1, limit))
    return _semaphore


def _response_format(schema_model: type[BaseModel] | None) -> dict[str, Any] | None:
    if schema_model is None:
        return None
    schema = schema_model.model_json_schema()
    schema["additionalProperties"] = False
    return {
        "type": "json_schema",
        "json_schema": {"name": schema_model.__name__, "schema": schema, "strict": True},
    }


def _usage_dict(response: Any, cfg) -> dict[str, float]:
    """Token counts, plus cost when per-token prices are configured."""
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or 0

    cost = 0.0
    if cfg.price_per_1m_input is not None:
        cost += prompt_tokens * cfg.price_per_1m_input / 1_000_000
    if cfg.price_per_1m_output is not None:
        cost += completion_tokens * cfg.price_per_1m_output / 1_000_000

    result = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if cfg.price_per_1m_input is not None or cfg.price_per_1m_output is not None:
        result["cost"] = cost
    return result


def _build_kwargs(cfg, messages, schema_model, logprobs, top_logprobs) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"model": cfg.model, "messages": messages}

    if cfg.temperature is not None:
        kwargs["temperature"] = cfg.temperature
    rf = _response_format(schema_model)
    if rf is not None:
        kwargs["response_format"] = rf
    # reasoning_effort is an OpenAI-family parameter; a local server that has
    # never heard of it would 400 on every call.
    if cfg.reasoning_effort and not cfg.is_local:
        kwargs["reasoning_effort"] = cfg.reasoning_effort
    if logprobs:
        kwargs["logprobs"] = True
        if top_logprobs is not None:
            kwargs["top_logprobs"] = top_logprobs

    for param in list(kwargs):
        if (cfg.api_base, cfg.model, param) in _unsupported:
            kwargs.pop(param, None)
    return kwargs


def _drop_candidate(kwargs: dict[str, Any], error: Exception) -> str | None:
    """Return an explicitly named unsupported parameter, never a guess.

    Authentication, rate-limit, timeout, transport, and 5xx failures must not
    mutate request semantics or multiply potentially billable retries.
    """
    status = getattr(error, "status_code", None)
    if status is not None and status != 400:
        return None
    lowered = str(error).lower()
    if status is None and not any(marker in lowered for marker in ("unsupported", "unknown", "unexpected")):
        return None
    for param in _OPTIONAL_PARAMS:
        if param in kwargs and param in lowered:
            return param
    return None


async def judge_complete(
    cfg,
    messages: list[dict[str, str]],
    schema_model: type[BaseModel] | None = None,
    *,
    logprobs: bool = False,
    top_logprobs: int | None = None,
) -> JudgeResponse:
    """One judge call, returning content plus usage.

    On a rejected optional parameter the call is retried without it, and that
    decision is cached for the rest of the run. Structured output degrades to
    plain text this way; the parsers fall back to extracting the first JSON
    object, so a server without json_schema support still works.
    """
    client = get_client(cfg)
    semaphore = get_judge_semaphore(cfg.concurrency)
    kwargs = _build_kwargs(cfg, messages, schema_model, logprobs, top_logprobs)

    async with semaphore:
        for _ in range(len(_OPTIONAL_PARAMS) + 1):
            try:
                response = await client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                dropped = _drop_candidate(kwargs, e)
                if dropped is None:
                    raise
                # top_logprobs is special: some servers return null logprobs for
                # low-ranked tokens and fail validation, but work at k=1.
                if dropped == "top_logprobs" and kwargs.get("top_logprobs", 1) > 1:
                    logger.warning("Judge call failed with top_logprobs=%s; retrying with 1.", kwargs["top_logprobs"])
                    kwargs["top_logprobs"] = 1
                    continue
                if dropped == "logprobs":
                    raise RuntimeError("The configured judge endpoint does not support required logprobs.") from e
                logger.warning("Judge rejected %r (%s); retrying without it.", dropped, type(e).__name__)
                _unsupported.add((cfg.api_base, cfg.model, dropped))
                kwargs.pop(dropped, None)
        else:  # pragma: no cover - only if every optional param was rejected
            raise RuntimeError(f"Judge call to {cfg.model!r} failed after dropping every optional parameter.")

    content = None
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError):
        logger.warning("Judge response had no message content.")

    return JudgeResponse(content=content, raw=response, usage=_usage_dict(response, cfg))
