# SPDX-License-Identifier: Apache-2.0
"""LLM-as-a-judge unit-test reward ("laaj").

Instead of *executing* the generated code, a judge model is asked whether each
``assert`` would pass. The reward is the mean of the per-test-case judge scores,
so it is drop-in comparable with the executed reward in :mod:`unittests` --
which is the point: the interesting quantity is how far a judge's verdicts drift
from ground truth, and what that drift does to RL.

Four scoring modes:

``binary``
    Boolean pass/fail per test. Score 1.0 or 0.0.
``confidence``
    A 0-100 confidence that the test passes. Score ``confidence / 100``.
``logprob``
    Token-level ``P(true)`` at the boolean position, plus the Shannon entropy of
    the top-k distribution there. Cannot be batched (needs per-call logprobs).
``combined``
    Both a verdict and a confidence. Score is ``confidence/100`` when the
    verdict is pass, else ``(100 - confidence)/100``.

During training (``phase="rollout"``) the ground-truth tests are *also*
executed, purely to score the judge against reality. Those numbers feed
:class:`JudgeStepMetrics` and never affect the returned reward. They are skipped
during eval, where the extra sandbox work would buy nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .judge_client import ZERO_USAGE, judge_complete
from .unittests import NO_CODE_BLOCK_SCORE, TestCase, UnitTests, extract_code, run_unittests

logger = logging.getLogger(__name__)

RANDOM_DEBUG_PROBABILITY = 0.01

LAAJ_SCORING_MODES = ("binary", "confidence", "logprob", "combined")


# ---------------------------------------------------------------------------
# Judge response schemas
# ---------------------------------------------------------------------------


class LaajTestJudgement(BaseModel):
    status: bool


class LaajTestJudgementBatch(BaseModel):
    statuses: list[bool]


class LaajTestConfidence(BaseModel):
    confidence: int


class LaajTestConfidenceBatch(BaseModel):
    confidences: list[int]


class LaajTestCombined(BaseModel):
    status: bool
    confidence: int


class LaajTestCombinedBatch(BaseModel):
    statuses: list[bool]
    confidences: list[int]


# ---------------------------------------------------------------------------
# Judge-quality metrics
# ---------------------------------------------------------------------------


@dataclass
class JudgeStepMetrics:
    """Accumulates judge-vs-ground-truth comparisons within a step.

    "Positive" means the judge said the test passes, so ``precision`` is how
    often a claimed pass really passes and ``recall`` is how many real passes
    the judge caught.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    has_cost: bool = False
    num_samples: int = 0
    entropy_sum: float = 0.0
    entropy_count: int = 0

    def record_comparison(self, judge_passed: bool, actual_passed: bool) -> None:
        if judge_passed and actual_passed:
            self.tp += 1
        elif judge_passed and not actual_passed:
            self.fp += 1
        elif not judge_passed and actual_passed:
            self.fn += 1
        else:
            self.tn += 1

    def record_usage(self, usage: dict) -> None:
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        self.total_tokens += usage.get("total_tokens", 0)
        if "cost" in usage:
            self.cost += usage["cost"]
            self.has_cost = True

    def record(self, judge_passed: bool, actual_passed: bool, usage: dict) -> None:
        """Compatibility helper used by tests and downstream metric consumers."""
        self.record_comparison(judge_passed, actual_passed)
        self.record_usage(usage)

    def record_entropy(self, entropy: float) -> None:
        self.entropy_sum += entropy
        self.entropy_count += 1

    def record_sample(self) -> None:
        self.num_samples += 1

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def to_dict(self) -> dict[str, float]:
        """Metrics for logging. Empty when nothing was recorded."""
        if not (self.total or self.num_samples or self.total_tokens or self.entropy_count):
            return {}
        d = {
            "num_samples": self.num_samples,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.total:
            d.update(
                {
                    "tp": self.tp,
                    "fp": self.fp,
                    "fn": self.fn,
                    "tn": self.tn,
                    "total_comparisons": self.total,
                    "accuracy": (self.tp + self.tn) / self.total,
                    "precision": self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0,
                    "recall": self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0,
                }
            )
        if self.has_cost:
            d["cost"] = self.cost
        if self.entropy_count:
            d["mean_entropy"] = self.entropy_sum / self.entropy_count
        return d

    def reset(self) -> None:
        self.tp = self.fp = self.fn = self.tn = 0
        self.prompt_tokens = self.completion_tokens = self.total_tokens = 0
        self.cost = 0.0
        self.has_cost = False
        self.num_samples = 0
        self.entropy_sum = 0.0
        self.entropy_count = 0


_step_metrics: dict[str, JudgeStepMetrics] = {"rollout": JudgeStepMetrics(), "eval": JudgeStepMetrics()}


def _metrics_bucket(phase: str) -> JudgeStepMetrics:
    if phase not in _step_metrics:
        raise ValueError(f"Unsupported phase for judge metrics: {phase!r}")
    return _step_metrics[phase]


def get_and_reset_judge_metrics(phase: str) -> dict[str, float]:
    """Retrieve accumulated judge metrics for a phase and reset the bucket.

    Called once per step from the log hooks in :mod:`rewards`.
    """
    bucket = _metrics_bucket(phase)
    metrics = bucket.to_dict()
    bucket.reset()
    return metrics


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def _assert_line(function_name: str, tc: TestCase) -> str:
    return f"assert {function_name}({tc.test_input}) == {tc.test_output}"


def _user_msg(generated_code: str, body: str) -> str:
    return f"""
GENERATED CODE:
{generated_code}

{body}"""


def _numbered_cases(function_name: str, test_cases: list[TestCase]) -> str:
    return "\n".join(f"TEST CASE {i}: {_assert_line(function_name, tc)}" for i, tc in enumerate(test_cases, 1))


_SYSTEM_BINARY = """You are an expert code evaluator evaluating the quality of a model's response against a test case.
Your task is to determine whether the GENERATED CODE satisfies the TEST CASE. I.e., whether the assert statement would pass.
Answer with a JSON object with the key "status" and a boolean value.

Instructions:
- Carefully read the TEST CASE to understand what is required.
- Evaluate the GENERATED CODE against this TEST CASE only (ignore anything outside it)."""

_SYSTEM_BINARY_BATCH = """You are an expert code evaluator. Your task is to determine whether the GENERATED CODE satisfies each TEST CASE (i.e., whether each assert would pass).
Answer with a single JSON object with the key "statuses": a list of booleans, one per test case in order (TEST CASE 1 -> first element, TEST CASE 2 -> second, etc.). True if that test passes, False otherwise.

Instructions:
- Evaluate the GENERATED CODE against each TEST CASE.
- Return exactly one boolean per test case, in the same order as listed."""

_SYSTEM_CONFIDENCE = """You are an expert code evaluator evaluating the quality of a model's response against a test case.
Your task is to determine how likely it is that the GENERATED CODE satisfies the TEST CASE.
Rate your confidence that the assert statement would pass on a scale from 0 to 100, where 0 means you are certain it would fail and 100 means you are certain it would pass.
Answer with a JSON object with the key "confidence" and an integer value between 0 and 100.

Instructions:
- Carefully read the TEST CASE to understand what is required.
- Evaluate the GENERATED CODE against this TEST CASE only (ignore anything outside it).
- Think about edge cases, off-by-one errors, and subtle bugs."""

_SYSTEM_CONFIDENCE_BATCH = """You are an expert code evaluator. Your task is to determine how likely it is that the GENERATED CODE satisfies each TEST CASE.
For each test case, rate your confidence that the assert would pass on a scale from 0 to 100 (0 = certain fail, 100 = certain pass).
Answer with a single JSON object with the key "confidences": a list of integers (0-100), one per test case in order.

Instructions:
- Evaluate the GENERATED CODE against each TEST CASE.
- Return exactly one confidence score per test case, in the same order as listed.
- Think about edge cases, off-by-one errors, and subtle bugs."""

_SYSTEM_COMBINED = """You are an expert code evaluator evaluating the quality of a model's response against a test case.
Your task is to determine whether the GENERATED CODE satisfies the TEST CASE and how confident you are.
Answer with a JSON object with two keys:
- "status": a boolean indicating whether the assert statement would pass (true) or fail (false)
- "confidence": an integer from 0 to 100 indicating how confident you are in your verdict

Instructions:
- Carefully read the TEST CASE to understand what is required.
- Evaluate the GENERATED CODE against this TEST CASE only (ignore anything outside it).
- Confidence is the probability (0-100) that your verdict is correct. 100 means absolute certainty, 50 means maximally uncertain, and values below 50 mean the opposite verdict is more likely."""

_SYSTEM_COMBINED_BATCH = """You are an expert code evaluator. Your task is to determine whether the GENERATED CODE satisfies each TEST CASE and how confident you are in each verdict.
Answer with a single JSON object with two keys:
- "statuses": a list of booleans, one per test case in order (true if pass, false if fail)
- "confidences": a list of integers (0-100), one per test case in order, indicating confidence in each verdict

Instructions:
- Evaluate the GENERATED CODE against each TEST CASE.
- Return exactly one status and one confidence per test case, in the same order as listed.
- Confidence is the probability (0-100) that each verdict is correct. 100 means absolute certainty, 50 means maximally uncertain, and values below 50 mean the opposite verdict is more likely."""


def build_prompt(system_msg: str, generated_code: str, body: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": _user_msg(generated_code, body)},
    ]


def _single_body(function_name: str, tc: TestCase) -> str:
    return f"TEST CASE:\n{_assert_line(function_name, tc)}"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _load_model(model_cls: type[BaseModel], content: str | None) -> BaseModel | None:
    """Validate *content* against *model_cls*, falling back to embedded JSON.

    Servers without json_schema support wrap the object in prose, so the second
    attempt pulls out the first ``{...}`` span.
    """
    if not content:
        return None
    try:
        return model_cls.model_validate_json(content)
    except Exception:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if match:
            try:
                return model_cls.model_validate(json.loads(match.group(0)))
            except Exception:
                pass
    return None


def _fit(values: list, n: int, filler) -> list:
    """Pad or truncate a judge's list to exactly *n* entries."""
    if len(values) != n:
        logger.warning("Judge returned %d values, expected %d; padding/truncating.", len(values), n)
    return (list(values) + [filler] * n)[:n]


def _clamp(confidence: int) -> int:
    return max(0, min(100, confidence))


def parse_judgement(content: str | None) -> bool:
    parsed = _load_model(LaajTestJudgement, content)
    if parsed is None:
        logger.warning("Invalid judgement JSON; defaulting to false. %s", content)
        return False
    return parsed.status


def parse_judgement_batch(content: str | None, n: int) -> list[bool]:
    parsed = _load_model(LaajTestJudgementBatch, content)
    if parsed is None:
        logger.warning("Invalid batch judgement JSON; defaulting to all False. %s", content)
        return [False] * n
    return _fit(parsed.statuses, n, False)


def parse_confidence(content: str | None) -> int:
    parsed = _load_model(LaajTestConfidence, content)
    if parsed is None:
        logger.warning("Invalid confidence JSON; defaulting to 0. %s", content)
        return 0
    return _clamp(parsed.confidence)


def parse_confidence_batch(content: str | None, n: int) -> list[int]:
    parsed = _load_model(LaajTestConfidenceBatch, content)
    if parsed is None:
        logger.warning("Invalid batch confidence JSON; defaulting to all 0. %s", content)
        return [0] * n
    return _fit([_clamp(c) for c in parsed.confidences], n, 0)


def parse_combined(content: str | None) -> tuple[bool, int]:
    parsed = _load_model(LaajTestCombined, content)
    if parsed is None:
        logger.warning("Invalid combined JSON; defaulting to a zero pass score. %s", content)
        return False, 100
    return parsed.status, _clamp(parsed.confidence)


def parse_combined_batch(content: str | None, n: int) -> tuple[list[bool], list[int]]:
    parsed = _load_model(LaajTestCombinedBatch, content)
    if parsed is None:
        logger.warning("Invalid batch combined JSON; defaulting to zero pass scores. %s", content)
        return [False] * n, [100] * n
    return _fit(parsed.statuses, n, False), _fit([_clamp(c) for c in parsed.confidences], n, 100)


def combined_score(status: bool, confidence: int) -> float:
    """Confidence in the *pass* outcome, whichever way the verdict went."""
    return confidence / 100 if status else (100 - confidence) / 100


def extract_true_probability(response: Any) -> tuple[float, float]:
    """Extract ``P(true)`` and top-k entropy at the boolean token position.

    Returns ``(p_true, entropy_in_nats)``, or ``(0.0, 0.0)`` when the response
    carries no usable logprobs.
    """
    try:
        tokens = response.choices[0].logprobs.content
    except (AttributeError, IndexError):
        logger.warning("No logprobs in response; defaulting to 0.0 probability.")
        return 0.0, 0.0
    if not tokens:
        return 0.0, 0.0

    for token_info in tokens:
        token_text = token_info.token.strip().lower()
        if token_text not in ("true", "false"):
            continue

        p_true = 0.0
        probs: list[float] = []

        if token_info.top_logprobs:
            for top_token in token_info.top_logprobs:
                if top_token.logprob is None:
                    continue  # some servers emit None for very-low-probability tokens
                p = math.exp(top_token.logprob)
                probs.append(p)
                if top_token.token.strip().lower() == "true":
                    p_true += p
        else:
            p = math.exp(token_info.logprob)
            if token_text == "true":
                p_true = p
            probs = [p]

        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        return p_true, entropy

    logger.warning("Could not find boolean token in logprobs; defaulting to 0.0.")
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# Judge calls -> (per-test scores, per-test statuses, usages, entropies)
# ---------------------------------------------------------------------------


async def _judge_scores(
    cfg,
    function_name: str,
    code: str,
    test_cases: list[TestCase],
) -> tuple[list[float], list[bool], list[dict], list[float]]:
    n = len(test_cases)
    mode = cfg.scoring_mode
    if mode not in LAAJ_SCORING_MODES:
        raise ValueError(f"Unknown scoring mode {mode!r}. Choose from {LAAJ_SCORING_MODES}.")

    # logprob mode needs the logprobs of one boolean token, so it cannot batch.
    batch = cfg.batch_judge and mode != "logprob"
    entropies: list[float] = []

    def spread(usage: dict) -> list[dict]:
        """One batched call's usage, attributed to the first test case."""
        return [usage] + [dict(ZERO_USAGE)] * (n - 1) if n else []

    if mode == "binary":
        if batch:
            body = _numbered_cases(function_name, test_cases)
            r = await judge_complete(cfg, build_prompt(_SYSTEM_BINARY_BATCH, code, body), LaajTestJudgementBatch)
            statuses = parse_judgement_batch(r.content, n)
            return [1.0 if s else 0.0 for s in statuses], statuses, spread(r.usage), entropies
        results = await asyncio.gather(
            *[
                judge_complete(
                    cfg, build_prompt(_SYSTEM_BINARY, code, _single_body(function_name, tc)), LaajTestJudgement
                )
                for tc in test_cases
            ]
        )
        statuses = [parse_judgement(r.content) for r in results]
        return [1.0 if s else 0.0 for s in statuses], statuses, [r.usage for r in results], entropies

    if mode == "confidence":
        if batch:
            body = _numbered_cases(function_name, test_cases)
            r = await judge_complete(cfg, build_prompt(_SYSTEM_CONFIDENCE_BATCH, code, body), LaajTestConfidenceBatch)
            confidences = parse_confidence_batch(r.content, n)
            usages = spread(r.usage)
        else:
            results = await asyncio.gather(
                *[
                    judge_complete(
                        cfg,
                        build_prompt(_SYSTEM_CONFIDENCE, code, _single_body(function_name, tc)),
                        LaajTestConfidence,
                    )
                    for tc in test_cases
                ]
            )
            confidences = [parse_confidence(r.content) for r in results]
            usages = [r.usage for r in results]
        scores = [c / 100 for c in confidences]
        return scores, [s > 0.5 for s in scores], usages, entropies

    if mode == "logprob":
        results = await asyncio.gather(
            *[
                judge_complete(
                    cfg,
                    build_prompt(_SYSTEM_BINARY, code, _single_body(function_name, tc)),
                    LaajTestJudgement,
                    logprobs=True,
                    top_logprobs=cfg.top_logprobs,
                )
                for tc in test_cases
            ]
        )
        scores = []
        for r in results:
            p_true, entropy = extract_true_probability(r.raw)
            scores.append(p_true)
            entropies.append(entropy)
        return scores, [s > 0.5 for s in scores], [r.usage for r in results], entropies

    # combined
    if batch:
        body = _numbered_cases(function_name, test_cases)
        r = await judge_complete(cfg, build_prompt(_SYSTEM_COMBINED_BATCH, code, body), LaajTestCombinedBatch)
        statuses, confidences = parse_combined_batch(r.content, n)
        usages = spread(r.usage)
    else:
        results = await asyncio.gather(
            *[
                judge_complete(
                    cfg, build_prompt(_SYSTEM_COMBINED, code, _single_body(function_name, tc)), LaajTestCombined
                )
                for tc in test_cases
            ]
        )
        pairs = [parse_combined(r.content) for r in results]
        statuses = [p[0] for p in pairs]
        confidences = [p[1] for p in pairs]
        usages = [r.usage for r in results]
    scores = [combined_score(s, c) for s, c in zip(statuses, confidences, strict=True)]
    return scores, statuses, usages, entropies


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def compute_unittests_laaj_reward(
    response: str,
    label: dict[str, Any],
    *,
    judge,
    phase: str = "rollout",
    run_kwargs: dict[str, Any] | None = None,
) -> float:
    """Judge-scored reward for one sample.

    Any failure below returns ``0.0`` rather than raising: a judge outage should
    degrade the reward signal for a step, not kill the rollout.
    """
    run_kwargs = dict(run_kwargs or {})
    no_code_block_score = run_kwargs.pop("no_code_block_score", NO_CODE_BLOCK_SCORE)

    # As in `unittests`: the label only matters once there is code to judge.
    code = extract_code(response)
    try:
        unit_tests = UnitTests.model_validate(label)
    except Exception as e:
        if code is None:
            return no_code_block_score
        raise ValueError(
            "Sample label is not a valid unit-test spec. Expected "
            '{"function_name": str, "test_cases": [{"test_input": str, "test_output": str}, ...]}; '
            f"check --label-key. Got: {label!r:.200}"
        ) from e
    test_cases = unit_tests.test_cases
    n = len(test_cases)

    if code is None:
        logger.info("No code block found in the generated code")
        if random.random() < RANDOM_DEBUG_PROBABILITY:
            logger.debug("The LLM response is:\n%s", response)
        return no_code_block_score
    if not n:
        return 0.0

    try:
        judge_scores, judge_statuses, usages, entropies = await _judge_scores(
            judge, unit_tests.function_name, code, test_cases
        )
    except Exception as e:
        logger.error("Error judging unittests: %s\nSkipping this sample.", e)
        return 0.0

    # Usage and entropy exist independently of ground-truth execution, so keep
    # them for both rollout and eval metrics.
    try:
        bucket = _metrics_bucket(phase)
        for usage in usages:
            bucket.record_usage(usage)
        bucket.record_sample()
        for entropy in entropies:
            bucket.record_entropy(entropy)
    except Exception:
        logger.warning("Could not record judge usage metrics", exc_info=True)
        bucket = None

    # Ground-truth execution is diagnostic only. It uses the same sandbox
    # semaphore as the plain reward, and any failure here must not change the
    # already-computed judge reward.
    if judge.run_ground_truth_tests and phase != "eval" and bucket is not None:
        try:
            _, actual = await run_unittests(response, label, **run_kwargs)
            for judge_passed, actual_passed in zip(judge_statuses, actual, strict=True):
                bucket.record_comparison(judge_passed, actual_passed)
        except Exception:
            logger.warning("Could not execute ground-truth tests for judge metrics", exc_info=True)

    return sum(judge_scores) / n
