# SPDX-License-Identifier: Apache-2.0
"""Noisy unit-test verifier.

Wraps the clean verifier from :mod:`unittests` and injects controllable label
noise at one of four levels:

1. ``unit_test``       -- flip each element of ``pass_per_case`` independently
                          with probability *p* (per-sample).
2. ``sample_rollout``  -- with probability *p*, flip *all* elements, which is
                          equivalent to ``score = 1 - score`` (per-sample).
3. ``group_unit_test`` -- for every test-case index *i*, decide *once* whether
                          to flip (prob *p*), then apply that same decision to
                          every rollout in the group (group-level, requires
                          ``--group-rm``).
4. ``group_rollout``   -- with probability *p*, flip the scores of *all*
                          rollouts in the group (group-level, requires
                          ``--group-rm``).

The distinction matters for GRPO: group-level noise leaves the *relative*
ordering within a group partly intact, whereas per-sample noise destroys it, so
the two degrade learning very differently at the same *p*.

With ``fixed=True`` the flip mask is derived deterministically from the unit
tests, so a given prompt always gets the same noise pattern across iterations
(a fixed mislabelling rather than fresh noise every epoch).

Samples that scored below zero (the no-code-block penalty) are passed through
unflipped in every mode: that penalty is about format, not correctness, and
flipping it would reward omitting code.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any

import numpy as np

from .unittests import run_unittests

logger = logging.getLogger(__name__)

VALID_NOISE_TYPES = ("unit_test", "sample_rollout", "group_unit_test", "group_rollout")
GROUP_NOISE_TYPES = ("group_unit_test", "group_rollout")


def _seed_material(unittests: Any, fixed: bool) -> str | None:
    """Return seed material when *fixed* noise is requested, else ``None``."""
    if not fixed:
        return None
    return json.dumps(unittests, sort_keys=True)


def _make_rng(seed_material: str | None) -> np.random.Generator:
    """A numpy RNG, seeded from *seed_material* when deterministic noise is wanted."""
    if seed_material is None:
        return np.random.default_rng()
    digest = hashlib.sha256(seed_material.encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed)


def validate_noise_type(noise_type: str, *, group: bool) -> None:
    """Raise if *noise_type* is unknown or used on the wrong entry point."""
    if noise_type not in VALID_NOISE_TYPES:
        raise ValueError(f"Unknown noise type {noise_type!r}. Valid choices: {VALID_NOISE_TYPES}")
    if group and noise_type not in GROUP_NOISE_TYPES:
        raise ValueError(
            f"Noise type {noise_type!r} is per-sample but was routed to the group entry point. "
            f"Group entry point accepts only {GROUP_NOISE_TYPES}."
        )
    if not group and noise_type in GROUP_NOISE_TYPES:
        raise ValueError(
            f"Noise type {noise_type!r} operates at the group level and requires --group-rm "
            f"(point --custom-rm-path at examples.mbpp_rlvr.rewards.group_reward_func)."
        )


async def compute_noisy_unittests_reward(
    llm_response: str,
    unittests: dict[str, Any],
    *,
    noise_type: str,
    noise_p: float,
    fixed_noise: bool = False,
    **run_kwargs: Any,
) -> float:
    """Noisy unit-test reward for a single sample (per-sample noise types only)."""
    validate_noise_type(noise_type, group=False)

    score, pass_per_case = await run_unittests(llm_response, unittests, **run_kwargs)

    n = len(pass_per_case)
    if n == 0 or score < 0:
        return score

    rng = _make_rng(_seed_material(unittests, fixed_noise))

    if noise_type == "unit_test":
        flip_mask = rng.random(n) < noise_p
        pass_per_case = [(not x) if flip else x for x, flip in zip(pass_per_case, flip_mask, strict=True)]
        score = sum(pass_per_case) / n

    elif noise_type == "sample_rollout":
        if rng.random() < noise_p:
            score = 1.0 - score

    return score


async def batched_compute_noisy_unittests_reward(
    responses: list[str],
    labels: list[dict[str, Any]],
    *,
    noise_type: str,
    noise_p: float,
    fixed_noise: bool = False,
    **run_kwargs: Any,
) -> list[float]:
    """Noisy rewards for a whole group of rollouts (group noise types only).

    All rollouts in a group share one prompt, so the flip decision is drawn once
    from the group's shared label and applied across the group.
    """
    validate_noise_type(noise_type, group=True)

    tasks = [
        asyncio.create_task(run_unittests(response, label, **run_kwargs))
        for response, label in zip(responses, labels, strict=True)
    ]
    results = list(await asyncio.gather(*tasks))
    scores = np.array([score for score, _ in results], dtype=float)

    label_for_seed = labels[0] if labels else {}
    rng = _make_rng(_seed_material(label_for_seed, fixed_noise))

    if noise_type == "group_unit_test":
        outcomes = np.array([pass_per_case for _, pass_per_case in results], dtype=int)
        if outcomes.size == 0:
            return scores.tolist()
        flip_column = rng.random(outcomes.shape[1]) < noise_p
        for i in range(outcomes.shape[1]):
            if flip_column[i]:
                outcomes[:, i] = 1 - outcomes[:, i]
        scores_with_noise = outcomes.mean(axis=1)
        return np.where(scores < 0, scores, scores_with_noise).tolist()

    # group_rollout
    if rng.random() < noise_p:
        scores = np.where(scores >= 0, 1 - scores, scores)
    return scores.tolist()
