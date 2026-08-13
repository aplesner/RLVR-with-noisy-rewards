# SPDX-License-Identifier: Apache-2.0
"""slime entry points for the MBPP RLVR reward.

This is the only module slime is pointed at. Everything it exports is referenced
by dotted path from a run script::

    --custom-rm-path                        examples.mbpp_rlvr.rewards.reward_func
    --custom-config-path                    examples/mbpp_rlvr/configs/unittests.yaml
    --rollout-sample-hook-path              examples.mbpp_rlvr.rewards.tag_phase
    --custom-rollout-log-function-path      examples.mbpp_rlvr.rewards.log_rollout_data
    --custom-eval-rollout-log-function-path examples.mbpp_rlvr.rewards.log_eval_rollout_data

Two reward entry points exist because slime reaches the reward by two different
call shapes and ``--custom-rm-path`` is a single string:

* without ``--group-rm``, only ``async_rm(args, sample)`` fires -> ``reward_func``
* with ``--group-rm``, only ``batched_async_rm(args, samples)`` fires -> ``group_reward_func``

Point ``--custom-rm-path`` at whichever matches your config. Only the two
group-level noise modes need the group form.

Configuration arrives via ``--custom-config-path``: slime loads that YAML and
``setattr``s every top-level key onto ``args``, so ``mbpp_rlvr:`` shows up as
``args.mbpp_rlvr``. Note slime also copies ``args.__dict__`` into the W&B run
config, which is handy for reproducibility and exactly why API keys must come
from the environment instead.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass, field, replace
from typing import Any

from .unittests import NO_CODE_BLOCK_SCORE, SandboxConfig, compute_unittests_reward

logger = logging.getLogger(__name__)

VARIANTS = ("unittests", "noisy", "laaj")

#: Set by the ``tag_phase`` sample hook; read when deciding whether to collect
#: judge-quality metrics (which requires running the ground-truth tests).
PHASE_METADATA_KEY = "mbpp_phase"
VARIANT_METADATA_KEY = "mbpp_variant"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseConfig:
    type: str = "unit_test"
    p: float = 0.0
    fixed: bool = False


@dataclass(frozen=True)
class JudgeConfig:
    model: str = "gpt-5-nano"
    api_base: str | None = None
    temperature: float = 0.0
    reasoning_effort: str | None = "low"
    scoring_mode: str = "binary"
    batch_judge: bool = True
    top_logprobs: int = 5
    concurrency: int = 96
    max_retries: int = 5
    timeout_s: float = 300.0
    run_ground_truth_tests: bool = True
    price_per_1m_input: float | None = None
    price_per_1m_output: float | None = None
    metrics_jsonl: str | None = None

    @property
    def is_local(self) -> bool:
        return bool(self.api_base)


@dataclass(frozen=True)
class MbppConfig:
    variant: str = "unittests"
    no_code_block_score: float = NO_CODE_BLOCK_SCORE
    max_concurrency: int = 96
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise TypeError(f"mbpp_rlvr.{key} must be a mapping, got {type(value).__name__}")
    return value


def _build_config(raw: dict[str, Any], args: Any) -> MbppConfig:
    """Build a config from the ``mbpp_rlvr`` mapping, with fallbacks.

    Precedence: the nested ``mbpp_rlvr`` mapping, then flat ``args`` attributes
    of the same name (so a fork that defines real CLI flags keeps working), then
    the dataclass defaults. Secrets and host-specific paths come from the
    environment and are never read from the YAML.
    """

    def pick(key: str, default: Any, section: dict[str, Any] | None = None) -> Any:
        source = raw if section is None else section
        if key in source and source[key] is not None:
            return source[key]
        flat = getattr(args, key, None)
        return default if flat is None else flat

    sandbox_raw = _section(raw, "sandbox")
    noise_raw = _section(raw, "noise")
    judge_raw = _section(raw, "judge")

    sandbox = SandboxConfig(
        mode=pick("mode", "wasm", sandbox_raw),
        wasm_python_path=sandbox_raw.get("wasm_python_path") or os.environ.get("MBPP_WASM_PYTHON_PATH"),
        timeout_seconds=int(pick("timeout_seconds", 3, sandbox_raw)),
        memory_kb=int(pick("memory_kb", 100_000, sandbox_raw)),
        max_output_bytes=int(pick("max_output_bytes", 1_000_000, sandbox_raw)),
    )
    noise = NoiseConfig(
        type=pick("type", "unit_test", noise_raw),
        p=float(pick("p", 0.0, noise_raw)),
        fixed=bool(pick("fixed", False, noise_raw)),
    )
    judge = JudgeConfig(
        model=pick("model", JudgeConfig.model, judge_raw),
        api_base=judge_raw.get("api_base") or getattr(args, "judge_api_base", None),
        temperature=float(pick("temperature", 0.0, judge_raw)),
        reasoning_effort=judge_raw.get("reasoning_effort", "low"),
        scoring_mode=pick("scoring_mode", "binary", judge_raw),
        batch_judge=bool(pick("batch_judge", True, judge_raw)),
        top_logprobs=int(pick("top_logprobs", 5, judge_raw)),
        concurrency=int(pick("concurrency", 96, judge_raw)),
        max_retries=int(pick("max_retries", 5, judge_raw)),
        timeout_s=float(pick("timeout_s", 300.0, judge_raw)),
        run_ground_truth_tests=bool(pick("run_ground_truth_tests", True, judge_raw)),
        price_per_1m_input=judge_raw.get("price_per_1m_input"),
        price_per_1m_output=judge_raw.get("price_per_1m_output"),
        metrics_jsonl=judge_raw.get("metrics_jsonl"),
    )
    cfg = MbppConfig(
        variant=pick("variant", "unittests"),
        no_code_block_score=float(pick("no_code_block_score", NO_CODE_BLOCK_SCORE)),
        max_concurrency=int(pick("max_concurrency", 96)),
        sandbox=sandbox,
        noise=noise,
        judge=judge,
    )

    if cfg.variant not in VARIANTS:
        raise ValueError(f"mbpp_rlvr.variant must be one of {VARIANTS}, got {cfg.variant!r}")
    if cfg.sandbox.mode not in ("wasm", "auto", "subprocess"):
        raise ValueError(f"Unknown sandbox mode {cfg.sandbox.mode!r}")
    if min(cfg.max_concurrency, cfg.sandbox.timeout_seconds, cfg.sandbox.memory_kb, cfg.sandbox.max_output_bytes) <= 0:
        raise ValueError("mbpp_rlvr concurrency and sandbox limits must be positive")
    if cfg.noise.type not in ("unit_test", "sample_rollout", "group_unit_test", "group_rollout"):
        raise ValueError(f"Unknown mbpp_rlvr.noise.type {cfg.noise.type!r}")
    if not 0.0 <= cfg.noise.p <= 1.0:
        raise ValueError("mbpp_rlvr.noise.p must be between 0 and 1")
    if cfg.judge.scoring_mode not in ("binary", "confidence", "logprob", "combined"):
        raise ValueError(f"Unknown mbpp_rlvr.judge.scoring_mode {cfg.judge.scoring_mode!r}")
    if cfg.judge.top_logprobs <= 0:
        raise ValueError("mbpp_rlvr.judge.top_logprobs must be positive")
    if cfg.judge.concurrency <= 0 or cfg.judge.max_retries < 0 or cfg.judge.timeout_s <= 0:
        raise ValueError("mbpp_rlvr judge concurrency/timeout must be positive and max_retries non-negative")
    return cfg


_CONFIG_CACHE_ATTR = "_mbpp_rlvr_resolved_config"


def _build_and_log(args: Any) -> MbppConfig:
    raw = getattr(args, "mbpp_rlvr", None) or {}
    if not isinstance(raw, dict):
        raise TypeError("args.mbpp_rlvr must be a mapping; check --custom-config-path")
    return _build_config(raw, args)


def resolve_config(args: Any) -> MbppConfig:
    """Resolve and memoise the config directly on slime's args namespace."""
    cached = getattr(args, _CONFIG_CACHE_ATTR, None)
    if isinstance(cached, MbppConfig):
        return cached

    cached = _build_and_log(args)
    try:
        setattr(args, _CONFIG_CACHE_ATTR, cached)
    except (AttributeError, TypeError):
        pass  # immutable/custom args objects simply rebuild on the next call
    logger.info(
        "mbpp_rlvr config: variant=%s sandbox=%s noise=%s judge_model=%s",
        cached.variant,
        cached.sandbox.mode,
        cached.noise if cached.variant == "noisy" else "n/a",
        cached.judge.model if cached.variant == "laaj" else "n/a",
    )
    return cached


# ---------------------------------------------------------------------------
# Process-scoped resources
#
# slime's custom_rm_path hook gets no setup/teardown callbacks, so the example
# owns these itself. One temp dir and one semaphore per worker process.
# ---------------------------------------------------------------------------

_run_cwd: str | None = None
_run_cwd_lock = threading.Lock()

_sandbox_semaphore: asyncio.Semaphore | None = None
_sandbox_semaphore_limit: int | None = None
_semaphore_lock = threading.Lock()


def get_run_cwd() -> str:
    """A scratch directory for subprocess execution, cleaned up at exit."""
    global _run_cwd
    if _run_cwd is not None and os.path.isdir(_run_cwd):
        return _run_cwd
    with _run_cwd_lock:
        if _run_cwd is None or not os.path.isdir(_run_cwd):
            _run_cwd = tempfile.mkdtemp(prefix="mbpp_rlvr_")
            atexit.register(shutil.rmtree, _run_cwd, ignore_errors=True)
    return _run_cwd


def reset_run_cwd_if_dirty(max_entries: int = 256) -> None:
    """Recreate the scratch dir if generated code has been littering in it.

    Nothing reads its contents, but model-generated code can write files, and
    over thousands of steps that accumulates.
    """
    global _run_cwd
    with _run_cwd_lock:
        if _run_cwd is None or not os.path.isdir(_run_cwd):
            return
        try:
            if len(os.listdir(_run_cwd)) <= max_entries:
                return
        except OSError:
            return
        stale, _run_cwd = _run_cwd, None
        shutil.rmtree(stale, ignore_errors=True)


def get_sandbox_semaphore(limit: int) -> asyncio.Semaphore:
    """Bound concurrent sandbox invocations.

    slime applies no concurrency limit of its own around reward calls -- the
    generation semaphore is released before the reward runs -- so without this
    an entire rollout batch would fan out into simultaneous subprocesses.

    Created lazily inside the running loop, and never resized: changing
    ``max_concurrency`` mid-run has no effect.
    """
    global _sandbox_semaphore, _sandbox_semaphore_limit
    if _sandbox_semaphore is None:
        with _semaphore_lock:
            if _sandbox_semaphore is None:
                _sandbox_semaphore = asyncio.Semaphore(limit)
                _sandbox_semaphore_limit = limit
    elif _sandbox_semaphore_limit != limit:
        logger.warning(
            "Sandbox semaphore already created with limit %s; ignoring new limit %s.",
            _sandbox_semaphore_limit,
            limit,
        )
    return _sandbox_semaphore


def _run_kwargs(cfg: MbppConfig) -> dict[str, Any]:
    return {
        "semaphore": get_sandbox_semaphore(cfg.max_concurrency),
        "run_cwd": get_run_cwd(),
        "sandbox": cfg.sandbox,
        "no_code_block_score": cfg.no_code_block_score,
    }


# ---------------------------------------------------------------------------
# Sample metadata helpers
# ---------------------------------------------------------------------------


def _metadata(sample: Any) -> dict[str, Any]:
    metadata = getattr(sample, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _variant_for(sample: Any, cfg: MbppConfig) -> str:
    """Per-sample variant override, so one eval run can score under several rewards."""
    variant = _metadata(sample).get(VARIANT_METADATA_KEY) or cfg.variant
    if variant not in VARIANTS:
        raise ValueError(f"{VARIANT_METADATA_KEY}={variant!r} is not one of {VARIANTS}")
    return variant


def _phase_for(sample: Any) -> str:
    return _metadata(sample).get(PHASE_METADATA_KEY) or "rollout"


def tag_phase(args, sample, *, rollout_id=None, evaluation: bool = False):
    """Sample hook: record whether this sample came from training or eval.

    slime never passes ``evaluation`` to the reward, but it *does* pass it here,
    and this hook runs before the reward. Wire it with
    ``--rollout-sample-hook-path examples.mbpp_rlvr.rewards.tag_phase``.
    """
    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
    metadata.setdefault(PHASE_METADATA_KEY, "eval" if evaluation else "rollout")
    if rollout_id is not None:
        metadata.setdefault("mbpp_rollout_id", rollout_id)
    sample.metadata = metadata
    return sample


# ---------------------------------------------------------------------------
# Reward entry points
# ---------------------------------------------------------------------------


async def _score_one(args, sample, cfg: MbppConfig) -> float:
    variant = _variant_for(sample, cfg)
    response = getattr(sample, "response", "") or ""
    label = getattr(sample, "label", None) or {}

    if variant == "unittests":
        return await compute_unittests_reward(response, label, **_run_kwargs(cfg))

    if variant == "noisy":
        from .noisy_unittests import compute_noisy_unittests_reward

        return await compute_noisy_unittests_reward(
            response,
            label,
            noise_type=cfg.noise.type,
            noise_p=cfg.noise.p,
            fixed_noise=cfg.noise.fixed,
            **_run_kwargs(cfg),
        )

    from .unittests_laaj import compute_unittests_laaj_reward

    return await compute_unittests_laaj_reward(
        response,
        label,
        judge=cfg.judge,
        phase=_phase_for(sample),
        run_kwargs=_run_kwargs(cfg),
    )


async def reward_func(args, sample, **kwargs) -> float:
    """Per-sample reward. Use when ``--group-rm`` is NOT set.

    The parameter names are fixed by slime's plugin contract test.
    """
    cfg = resolve_config(args)
    if isinstance(sample, list):
        # A custom generate function can fan one prompt out into a list even
        # without --group-rm; score them independently.
        return await asyncio.gather(*[_score_one(args, s, cfg) for s in sample])
    return await _score_one(args, sample, cfg)


async def group_reward_func(args, samples, **kwargs) -> list[float]:
    """Whole-group reward. Use when ``--group-rm`` IS set.

    Required for the ``group_unit_test`` and ``group_rollout`` noise modes,
    which draw one flip decision per group. Every other variant is scored
    per-sample, matching slime's own default batched behaviour.
    """
    cfg = resolve_config(args)
    if not isinstance(samples, list):
        return await _score_one(args, samples, cfg)

    from .noisy_unittests import GROUP_NOISE_TYPES, batched_compute_noisy_unittests_reward

    variants = {_variant_for(s, cfg) for s in samples}
    if variants == {"noisy"} and cfg.noise.type in GROUP_NOISE_TYPES:
        return await batched_compute_noisy_unittests_reward(
            [getattr(s, "response", "") or "" for s in samples],
            [getattr(s, "label", None) or {} for s in samples],
            noise_type=cfg.noise.type,
            noise_p=cfg.noise.p,
            fixed_noise=cfg.noise.fixed,
            **_run_kwargs(cfg),
        )

    return list(await asyncio.gather(*[_score_one(args, s, cfg) for s in samples]))


# Convenience aliases for per-eval-dataset `custom_rm_path:` entries, so an eval
# config can score the same jsonl under more than one reward in a single run.
async def unittests_reward_func(args, sample, **kwargs) -> float:
    """Force the plain unit-test reward regardless of the configured variant."""
    cfg = replace(resolve_config(args), variant="unittests")
    return await _score_one(args, sample, cfg)


async def laaj_reward_func(args, sample, **kwargs) -> float:
    """Force the LLM-as-a-judge reward regardless of the configured variant."""
    cfg = replace(resolve_config(args), variant="laaj")
    return await _score_one(args, sample, cfg)


# ---------------------------------------------------------------------------
# Per-step metric flush
# ---------------------------------------------------------------------------


def _flush_judge_metrics(args, phase: str, step: Any) -> bool:
    """Log judge-quality metrics for one step. Always returns False.

    Returning falsy tells slime to still run its own default logging, so these
    hooks add to the picture rather than replacing it. They are no-ops unless
    the LAAJ variant actually recorded something, which is why they are safe to
    leave wired up in every run script.
    """
    try:
        from .unittests_laaj import get_and_reset_judge_metrics
    except ImportError:  # pragma: no cover - only if optional deps are missing
        return False

    metrics = get_and_reset_judge_metrics(phase)
    if not metrics:
        return False

    try:
        from slime.utils.metric_utils import compute_rollout_step

        step = compute_rollout_step(args, step)
    except (AttributeError, ImportError, TypeError):
        pass

    logger.info("mbpp_rlvr judge metrics (phase=%s step=%s): %s", phase, step, metrics)

    cfg = resolve_config(args)
    if cfg.judge.metrics_jsonl:
        try:
            with open(cfg.judge.metrics_jsonl, "a") as f:
                f.write(json.dumps({"step": step, "phase": phase, **metrics}) + "\n")
        except OSError:
            logger.warning("Could not append judge metrics to %s", cfg.judge.metrics_jsonl, exc_info=True)

    if getattr(args, "use_wandb", False):
        try:
            from slime.utils import logging_utils

            step_key = "eval/step" if phase == "eval" else "rollout/step"
            prefix = "eval/mbpp_judge" if phase == "eval" else "rollout/mbpp_judge"
            logging_utils.log(
                args, {step_key: step, **{f"{prefix}/{k}": v for k, v in metrics.items()}}, step_key=step_key
            )
        except Exception:
            logger.warning("Could not log judge metrics to W&B", exc_info=True)

    return False


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """``--custom-rollout-log-function-path`` hook."""
    args.logged_rollout_id = rollout_id  # part of slime's runtime-hook contract
    reset_run_cwd_if_dirty()
    return _flush_judge_metrics(args, "rollout", rollout_id)


def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool:
    """``--custom-eval-rollout-log-function-path`` hook."""
    args.logged_eval_rollout_id = rollout_id  # part of slime's runtime-hook contract
    return _flush_judge_metrics(args, "eval", rollout_id)
