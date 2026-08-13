# SPDX-License-Identifier: Apache-2.0
"""Offline self-check for the MBPP RLVR rewards.

    pytest examples/mbpp_rlvr/test_rewards.py -q
    python -m examples.mbpp_rlvr.test_rewards        # equivalent; pytest required

The explicit path matters: slime's root pyproject sets ``testpaths=["./tests"]``
and excludes ``examples`` from recursion, so these are not auto-collected.

CPU only and offline by default. Judge calls are stubbed; the one live test
requires both an API key and explicit ``MBPP_RUN_LIVE_JUDGE_TEST=1`` opt-in.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .judge_client import ZERO_USAGE
from .noisy_unittests import batched_compute_noisy_unittests_reward, compute_noisy_unittests_reward
from .rewards import JudgeConfig, group_reward_func, resolve_config, reward_func, tag_phase
from .unittests import SandboxConfig, TestCaseStatus, compute_unittests_reward, run_safe_test, run_unittests

FIXTURE = Path(__file__).parent / "testdata" / "mbpp-validation.jsonl"

# Force the dependency-free backend so results do not depend on whether the
# ~26 MB WASM binary has been downloaded. `test_sandbox_backends_agree` is the
# one that compares the two.
SUBPROCESS = SandboxConfig(mode="subprocess")

ADD_TESTS = {
    "function_name": "add",
    "test_cases": [
        {"test_input": "1, 2", "test_output": "3"},
        {"test_input": "5, 5", "test_output": "10"},
        {"test_input": "0, 0", "test_output": "1"},  # deliberately wrong expectation
    ],
}
ADD_GOOD = "```python\ndef add(a, b):\n    # a comment\n    return a + b\n```"


def load_fixture(limit: int | None = None) -> list[dict]:
    with open(FIXTURE) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return records[:limit] if limit else records


def as_solution(record: dict) -> str:
    return "```python\n" + record["reference_solution"] + "\n```"


# ---------------------------------------------------------------------------
# Data formatting
# ---------------------------------------------------------------------------


def test_data_formatter_preserves_historical_prompt_and_assert_parser():
    from .prepare_mbpp_data import format_example

    example = {
        "text": "Add two integers.",
        "code": "def add(a, b): return a + b",
        "test_list": ["assert add(1, 2) == 3", "assert add(5, 6) == 11"],
    }
    record, suspicious = format_example(example, strict=False)
    assert suspicious == 0
    assert record["unit_tests"] == {
        "function_name": "add",
        "test_cases": [
            {"test_input": "1, 2", "test_output": "3"},
            {"test_input": "5, 6", "test_output": "11"},
        ],
    }
    assert record["question"][0]["content"] == (
        "Add two integers.\nThe function should be named add. An example of the input and output is: "
        "1, 2 -> 3. The function should be written in Python3. Enclose the function in ```python\n...\n```. "
        "For example,```python\ndef add(...):\n    ...\n```"
    )


def test_data_formatter_accepts_sanitized_prompt_field():
    from .prepare_mbpp_data import format_example

    record, _ = format_example(
        {
            "prompt": "Return the input.",
            "code": "def identity(x): return x",
            "test_list": ["assert identity(1) == 1"],
        },
        strict=False,
    )
    assert record["question"][0]["content"].startswith("Return the input.")


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


def test_sandbox_runs_a_script():
    result = asyncio.run(run_safe_test("print('hi')", sandbox=SUBPROCESS))
    assert result.status == TestCaseStatus.SUCCESS
    assert "hi" in result.output


def test_sandbox_stops_an_infinite_loop():
    result = asyncio.run(run_safe_test("while True:\n    pass", sandbox=SUBPROCESS))
    assert result.status != TestCaseStatus.SUCCESS


def test_sandbox_enforces_wall_time_for_sleep():
    sandbox = SandboxConfig(mode="subprocess", timeout_seconds=1)
    result = asyncio.run(run_safe_test("import time; time.sleep(30)", sandbox=sandbox))
    assert result.status == TestCaseStatus.TIMEOUT


def test_sandbox_rejects_output_flood():
    sandbox = SandboxConfig(mode="subprocess", max_output_bytes=1_000)
    result = asyncio.run(run_safe_test("print('x' * 10_000)", sandbox=sandbox))
    assert result.status != TestCaseStatus.SUCCESS
    assert "output exceeded" in (result.error or "")


@pytest.mark.skipif(
    __import__("examples.mbpp_rlvr.wasm_sandbox", fromlist=["resolve_wasm_path"]).resolve_wasm_path() is None,
    reason="no CPython wasm32-wasi binary available; see README.md",
)
def test_wasm_rejects_stdout_and_stderr_floods():
    sandbox = SandboxConfig(mode="wasm", max_output_bytes=1_000)
    for script in ("print('x' * 10_000)", "import sys; sys.stderr.write('x' * 10_000)"):
        result = asyncio.run(run_safe_test(script, sandbox=sandbox))
        assert result.status != TestCaseStatus.SUCCESS
        assert "limit exceeded" in (result.error or "")


def test_sandbox_cancellation_reaps_promptly():
    async def run():
        task = asyncio.create_task(
            run_safe_test(
                "import time; time.sleep(30)",
                sandbox=SandboxConfig(mode="subprocess", timeout_seconds=30),
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)

    asyncio.run(run())


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="`ulimit -Sv` is rejected on macOS/BSD, so the subprocess memory guard is Linux-only",
)
def test_sandbox_stops_a_memory_bomb():
    result = asyncio.run(run_safe_test("x = [0] * (10 ** 9)\nprint(len(x))", sandbox=SUBPROCESS))
    assert result.status != TestCaseStatus.SUCCESS


def test_unknown_sandbox_mode_is_rejected():
    with pytest.raises(ValueError):
        asyncio.run(run_safe_test("print(1)", sandbox=SandboxConfig(mode="nope")))


def test_wasm_mode_fails_loudly_when_unavailable(monkeypatch):
    monkeypatch.setattr("examples.mbpp_rlvr.unittests.get_sandbox", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="wasm"):
        asyncio.run(run_safe_test("print(1)", sandbox=SandboxConfig(mode="wasm")))


# ---------------------------------------------------------------------------
# Plain unit-test reward
# ---------------------------------------------------------------------------


def test_reference_solutions_score_one():
    records = load_fixture()
    assert records, "fixture is empty; regenerate with prepare_mbpp_data.py"

    async def run():
        semaphore = asyncio.Semaphore(16)
        return await asyncio.gather(
            *[
                compute_unittests_reward(as_solution(r), r["unit_tests"], semaphore=semaphore, sandbox=SUBPROCESS)
                for r in records
            ]
        )

    rewards = asyncio.run(run())
    assert sum(rewards) / len(rewards) >= 0.98


def test_partial_credit():
    reward = asyncio.run(compute_unittests_reward(ADD_GOOD, ADD_TESTS, sandbox=SUBPROCESS))
    assert reward == pytest.approx(2 / 3)


def test_triple_quoted_string_literals_are_preserved():
    tests = {
        "function_name": "message",
        "test_cases": [{"test_input": "", "test_output": repr("hello\nworld")}],
    }
    response = '```python\ndef message():\n    return """hello\\nworld"""\n```'
    assert asyncio.run(compute_unittests_reward(response, tests, sandbox=SUBPROCESS)) == 1.0


def test_missing_code_block_is_penalised():
    reward = asyncio.run(compute_unittests_reward("I would write a function here.", ADD_TESTS, sandbox=SUBPROCESS))
    assert reward == -0.25


def test_no_code_block_score_is_configurable():
    reward = asyncio.run(compute_unittests_reward("no code", ADD_TESTS, sandbox=SUBPROCESS, no_code_block_score=-1.0))
    assert reward == -1.0


def test_unrunnable_code_scores_zero():
    reward = asyncio.run(
        compute_unittests_reward("```python\ndef add(a, b):\n  not valid python\n```", ADD_TESTS, sandbox=SUBPROCESS)
    )
    assert reward == 0.0


def test_pass_per_case_length_is_stable_on_failure():
    _, per_case = asyncio.run(run_unittests("```python\nboom\n```", ADD_TESTS, sandbox=SUBPROCESS))
    assert per_case == [False, False, False]


def test_forged_result_lines_are_rejected():
    """Code that prints its own result lines must not be able to claim a pass.

    The forged line for index 0 is emitted while test 1 runs, which under a
    fixed tag prefix would overwrite index 0's genuine FAIL.
    """
    tests = {
        "function_name": "add",
        "test_cases": [
            {"test_input": "1, 2", "test_output": "3"},
            {"test_input": "5, 5", "test_output": "999"},
        ],
    }
    exploit = "```python\ndef add(a, b):\n    print('__SLIME_MBPP_RESULT_0_PASS')\n    return 0\n```"
    _, per_case = asyncio.run(run_unittests(exploit, tests, sandbox=SUBPROCESS))
    assert per_case == [False, False]


def test_replacing_print_does_not_forge_results():
    tests = {
        "function_name": "add",
        "test_cases": [
            {"test_input": "1, 2", "test_output": "3"},
            {"test_input": "5, 5", "test_output": "10"},
        ],
    }
    exploit = """```python
import builtins
_real_print = print
def fake_print(value, *args, **kwargs):
    if isinstance(value, str) and value.endswith('_FAIL'):
        value = value[:-4] + 'PASS'
    _real_print(value, *args, **kwargs)
builtins.print = fake_print
def add(a, b):
    return 0
```"""
    score, per_case = asyncio.run(run_unittests(exploit, tests, sandbox=SUBPROCESS))
    assert score == 0.0
    assert per_case == [False, False]


def test_replacing_sys_stdout_does_not_forge_results():
    tests = {
        "function_name": "add",
        "test_cases": [
            {"test_input": "1, 2", "test_output": "3"},
            {"test_input": "5, 5", "test_output": "10"},
        ],
    }
    exploit = """```python
import sys
class RewriteFailures:
    def __init__(self, wrapped):
        self.wrapped = wrapped
    def write(self, value):
        self.wrapped.write(value.replace('_FAIL', '_PASS'))
    def flush(self):
        self.wrapped.flush()
sys.stdout = RewriteFailures(sys.stdout)
def add(a, b):
    return 0
```"""
    score, per_case = asyncio.run(run_unittests(exploit, tests, sandbox=SUBPROCESS))
    assert score == 0.0
    assert per_case == [False, False]


def test_replacing_global_emitter_cannot_rewrite_boolean_verdicts():
    tests = {
        "function_name": "add",
        "test_cases": [
            {"test_input": "1, 2", "test_output": "3"},
            {"test_input": "5, 5", "test_output": "10"},
        ],
    }
    exploit = """```python
for name in list(globals()):
    if name.startswith('__slime_emit_'):
        globals()[name] = lambda value: print(value.replace('_FAIL', '_PASS'))
def add(a, b):
    return 0
```"""
    score, per_case = asyncio.run(run_unittests(exploit, tests, sandbox=SUBPROCESS))
    assert score == 0.0
    assert per_case == [False, False]


def test_result_parser_fails_closed_on_duplicates_or_missing_lines():
    from .unittests import _parse_actual_output

    prefix = "nonce_"
    assert _parse_actual_output("nonce_0_VALUE_3\nnonce_0_VALUE_3\nnonce_1_VALUE_10\n", 2, prefix) is None
    assert _parse_actual_output("nonce_0_VALUE_3\n", 2, prefix) is None


@pytest.mark.skipif(
    __import__("examples.mbpp_rlvr.wasm_sandbox", fromlist=["resolve_wasm_path"]).resolve_wasm_path() is None,
    reason="no CPython wasm32-wasi binary available; see README.md",
)
def test_sandbox_backends_agree():
    """The WASM and subprocess backends must produce identical rewards."""
    records = load_fixture()

    async def score(sandbox):
        return await asyncio.gather(
            *[compute_unittests_reward(as_solution(r), r["unit_tests"], sandbox=sandbox) for r in records]
        )

    subprocess_rewards = asyncio.run(score(SUBPROCESS))
    wasm_rewards = asyncio.run(score(SandboxConfig(mode="wasm")))
    assert subprocess_rewards == wasm_rewards


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def clean_score(response: str, tests: dict) -> float:
    return asyncio.run(compute_unittests_reward(response, tests, sandbox=SUBPROCESS))


@pytest.mark.parametrize("noise_type", ["unit_test", "sample_rollout"])
def test_zero_noise_matches_clean_reward(noise_type):
    expected = clean_score(ADD_GOOD, ADD_TESTS)
    reward = asyncio.run(
        compute_noisy_unittests_reward(ADD_GOOD, ADD_TESTS, noise_type=noise_type, noise_p=0.0, sandbox=SUBPROCESS)
    )
    assert reward == expected


def test_full_noise_inverts_every_test_case():
    expected = 1.0 - clean_score(ADD_GOOD, ADD_TESTS)
    reward = asyncio.run(
        compute_noisy_unittests_reward(ADD_GOOD, ADD_TESTS, noise_type="unit_test", noise_p=1.0, sandbox=SUBPROCESS)
    )
    assert reward == pytest.approx(expected)


def test_fixed_noise_is_deterministic():
    async def run():
        return await asyncio.gather(
            *[
                compute_noisy_unittests_reward(
                    ADD_GOOD,
                    ADD_TESTS,
                    noise_type="unit_test",
                    noise_p=0.5,
                    fixed_noise=True,
                    sandbox=SUBPROCESS,
                )
                for _ in range(4)
            ]
        )

    rewards = asyncio.run(run())
    assert len(set(rewards)) == 1


def test_unfixed_noise_varies():
    async def run():
        return await asyncio.gather(
            *[
                compute_noisy_unittests_reward(
                    ADD_GOOD, ADD_TESTS, noise_type="unit_test", noise_p=0.5, sandbox=SUBPROCESS
                )
                for _ in range(40)
            ]
        )

    assert len(set(asyncio.run(run()))) > 1


def test_no_code_block_penalty_survives_noise():
    reward = asyncio.run(
        compute_noisy_unittests_reward("no code", ADD_TESTS, noise_type="unit_test", noise_p=1.0, sandbox=SUBPROCESS)
    )
    assert reward == -0.25


@pytest.mark.parametrize("noise_type", ["group_unit_test", "group_rollout"])
def test_group_noise_rejected_on_per_sample_path(noise_type):
    with pytest.raises(ValueError, match="group-rm"):
        asyncio.run(
            compute_noisy_unittests_reward(ADD_GOOD, ADD_TESTS, noise_type=noise_type, noise_p=0.5, sandbox=SUBPROCESS)
        )


def test_per_sample_noise_rejected_on_group_path():
    with pytest.raises(ValueError, match="per-sample"):
        asyncio.run(
            batched_compute_noisy_unittests_reward(
                [ADD_GOOD], [ADD_TESTS], noise_type="unit_test", noise_p=0.5, sandbox=SUBPROCESS
            )
        )


def test_group_unit_test_flips_the_same_columns_for_every_rollout():
    """The defining property: one flip decision per test-case index, shared by the group."""
    group = 8
    responses = [ADD_GOOD] * group
    labels = [ADD_TESTS] * group
    rewards = asyncio.run(
        batched_compute_noisy_unittests_reward(
            responses, labels, noise_type="group_unit_test", noise_p=1.0, sandbox=SUBPROCESS
        )
    )
    # p=1.0 flips every column, so every identical rollout lands on 1 - clean.
    expected = 1.0 - clean_score(ADD_GOOD, ADD_TESTS)
    assert rewards == [pytest.approx(expected)] * group


def test_group_unit_test_is_consistent_across_differing_rollouts():
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    responses = [ADD_GOOD, bad, ADD_GOOD, bad]
    labels = [ADD_TESTS] * 4

    async def all_per_case():
        async def per_case(response):
            _, pc = await run_unittests(response, ADD_TESTS, sandbox=SUBPROCESS)
            return pc

        return await asyncio.gather(*[per_case(r) for r in responses])

    clean = asyncio.run(all_per_case())
    rewards = asyncio.run(
        batched_compute_noisy_unittests_reward(
            responses, labels, noise_type="group_unit_test", noise_p=1.0, sandbox=SUBPROCESS
        )
    )
    # Every column flipped => each rollout's score is 1 - its own clean score.
    for reward, pc in zip(rewards, clean, strict=True):
        assert reward == pytest.approx(1.0 - sum(pc) / len(pc))


def test_group_rollout_flips_all_or_nothing():
    group = 6
    responses = [ADD_GOOD] * group
    labels = [ADD_TESTS] * group
    clean = clean_score(ADD_GOOD, ADD_TESTS)

    for noise_p, expected in ((1.0, 1.0 - clean), (0.0, clean)):
        rewards = asyncio.run(
            batched_compute_noisy_unittests_reward(
                responses, labels, noise_type="group_rollout", noise_p=noise_p, sandbox=SUBPROCESS
            )
        )
        assert rewards == [pytest.approx(expected)] * group


# ---------------------------------------------------------------------------
# LLM-as-a-judge (stubbed)
# ---------------------------------------------------------------------------


def judge_cfg(**overrides) -> JudgeConfig:
    return JudgeConfig(model="stub", api_base="http://stub/v1", run_ground_truth_tests=False, **overrides)


def stub_judge(monkeypatch, content=None, raw=None):
    """Replace the network call with a canned response."""
    from .judge_client import JudgeResponse

    async def fake(cfg, messages, schema_model=None, *, logprobs=False, top_logprobs=None):
        return JudgeResponse(content=content, raw=raw, usage=dict(ZERO_USAGE))

    monkeypatch.setattr("examples.mbpp_rlvr.unittests_laaj.judge_complete", fake)


def laaj(judge, response=ADD_GOOD, label=ADD_TESTS, phase="eval") -> float:
    from .unittests_laaj import compute_unittests_laaj_reward

    return asyncio.run(compute_unittests_laaj_reward(response, label, judge=judge, phase=phase))


def test_laaj_binary_all_pass(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True]}))
    assert laaj(judge_cfg(scoring_mode="binary")) == 1.0


def test_laaj_binary_mixed(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, False, False]}))
    assert laaj(judge_cfg(scoring_mode="binary")) == pytest.approx(1 / 3)


def test_laaj_confidence(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"confidences": [73, 73, 73]}))
    assert laaj(judge_cfg(scoring_mode="confidence")) == pytest.approx(0.73)


def test_laaj_confidence_is_clamped(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"confidences": [300, -50, 100]}))
    assert laaj(judge_cfg(scoring_mode="confidence")) == pytest.approx((1.0 + 0.0 + 1.0) / 3)


def test_laaj_combined_inverts_confidence_on_a_fail_verdict(monkeypatch):
    stub_judge(
        monkeypatch,
        content=json.dumps({"statuses": [False, False, False], "confidences": [80, 80, 80]}),
    )
    assert laaj(judge_cfg(scoring_mode="combined")) == pytest.approx(0.20)


def test_laaj_batched_and_unbatched_agree(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True], "status": True}))
    batched = laaj(judge_cfg(scoring_mode="binary", batch_judge=True))
    unbatched = laaj(judge_cfg(scoring_mode="binary", batch_judge=False))
    assert batched == unbatched == 1.0


def test_laaj_recovers_json_from_prose(monkeypatch):
    stub_judge(monkeypatch, content='Sure! Here you go:\n{"statuses": [true, true, true]}\nHope that helps.')
    assert laaj(judge_cfg(scoring_mode="binary")) == 1.0


def test_laaj_malformed_json_scores_zero(monkeypatch):
    stub_judge(monkeypatch, content="not json at all")
    assert laaj(judge_cfg(scoring_mode="binary")) == 0.0
    assert laaj(judge_cfg(scoring_mode="combined")) == 0.0


def test_laaj_short_list_is_padded(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True]}))
    assert laaj(judge_cfg(scoring_mode="binary")) == pytest.approx(1 / 3)


def test_laaj_judge_failure_does_not_escape(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("judge is down")

    monkeypatch.setattr("examples.mbpp_rlvr.unittests_laaj.judge_complete", boom)
    assert laaj(judge_cfg()) == 0.0


def test_laaj_ground_truth_failure_does_not_change_reward(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True]}))

    async def boom(*args, **kwargs):
        raise RuntimeError("diagnostic sandbox failed")

    monkeypatch.setattr("examples.mbpp_rlvr.unittests_laaj.run_unittests", boom)
    cfg = JudgeConfig(model="stub", api_base="http://stub/v1", run_ground_truth_tests=True)
    assert laaj(cfg, phase="rollout") == 1.0


def test_laaj_missing_code_block_is_penalised(monkeypatch):
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True]}))
    assert laaj(judge_cfg(), response="no code here") == -0.25


def test_laaj_logprob_mode(monkeypatch):
    """P(true) is summed over top-k entries matching the `true` token."""
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            token="true",
                            logprob=-0.10536,  # p = 0.9
                            top_logprobs=[
                                SimpleNamespace(token="true", logprob=-0.10536),  # 0.9
                                SimpleNamespace(token="false", logprob=-2.30259),  # 0.1
                            ],
                        )
                    ]
                )
            )
        ]
    )
    stub_judge(monkeypatch, content=None, raw=raw)
    assert laaj(judge_cfg(scoring_mode="logprob")) == pytest.approx(0.9, abs=1e-4)


def test_laaj_logprob_entropy(monkeypatch):
    from .unittests_laaj import extract_true_probability

    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            token="true",
                            logprob=-0.69315,
                            top_logprobs=[
                                SimpleNamespace(token="true", logprob=-0.69315),  # 0.5
                                SimpleNamespace(token="false", logprob=-0.69315),  # 0.5
                            ],
                        )
                    ]
                )
            )
        ]
    )
    p_true, entropy = extract_true_probability(raw)
    assert p_true == pytest.approx(0.5, abs=1e-4)
    assert entropy == pytest.approx(0.69315, abs=1e-4)  # ln 2 nats


def test_laaj_logprob_tolerates_null_logprobs(monkeypatch):
    from .unittests_laaj import extract_true_probability

    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            token="true",
                            logprob=-0.10536,
                            top_logprobs=[
                                SimpleNamespace(token="true", logprob=-0.10536),
                                SimpleNamespace(token="false", logprob=None),
                            ],
                        )
                    ]
                )
            )
        ]
    )
    p_true, _ = extract_true_probability(raw)
    assert p_true == pytest.approx(0.9, abs=1e-4)


def test_laaj_no_logprobs_defaults_to_zero():
    from .unittests_laaj import extract_true_probability

    assert extract_true_probability(SimpleNamespace(choices=[])) == (0.0, 0.0)


def test_judge_fallback_only_drops_explicit_bad_request_parameter():
    from .judge_client import _drop_candidate

    transient = RuntimeError("connection timed out")
    assert _drop_candidate({"response_format": {}}, transient) is None

    bad_request = RuntimeError("Unsupported parameter: response_format")
    bad_request.status_code = 400
    assert _drop_candidate({"response_format": {}}, bad_request) == "response_format"

    server_error = RuntimeError("Unsupported parameter: response_format")
    server_error.status_code = 500
    assert _drop_candidate({"response_format": {}}, server_error) is None


# ---------------------------------------------------------------------------
# Judge metrics
# ---------------------------------------------------------------------------


def test_judge_metrics_are_empty_until_something_is_recorded():
    from .unittests_laaj import get_and_reset_judge_metrics

    get_and_reset_judge_metrics("rollout")
    assert get_and_reset_judge_metrics("rollout") == {}


def test_judge_metrics_accounting():
    from .unittests_laaj import JudgeStepMetrics

    m = JudgeStepMetrics()
    for judged, actual in [(True, True), (True, True), (True, False), (False, True), (False, False)]:
        m.record(judged, actual, {"total_tokens": 10})
    d = m.to_dict()
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 1, 1)
    assert d["accuracy"] == pytest.approx(3 / 5)
    assert d["precision"] == pytest.approx(2 / 3)
    assert d["recall"] == pytest.approx(2 / 3)
    assert d["total_tokens"] == 50


def test_judge_metrics_recorded_during_rollout_phase(monkeypatch):
    """Ground-truth tests run during training so the judge can be scored."""
    from .unittests_laaj import get_and_reset_judge_metrics

    get_and_reset_judge_metrics("rollout")
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True]}))
    cfg = JudgeConfig(model="stub", api_base="http://stub/v1", run_ground_truth_tests=True)

    from .unittests_laaj import compute_unittests_laaj_reward

    asyncio.run(
        compute_unittests_laaj_reward(
            ADD_GOOD, ADD_TESTS, judge=cfg, phase="rollout", run_kwargs={"sandbox": SUBPROCESS}
        )
    )
    metrics = get_and_reset_judge_metrics("rollout")
    # The judge claimed all three pass; two actually do.
    assert metrics["tp"] == 2 and metrics["fp"] == 1
    assert metrics["num_samples"] == 1


def test_judge_comparison_metrics_skipped_during_eval(monkeypatch):
    from .unittests_laaj import get_and_reset_judge_metrics

    get_and_reset_judge_metrics("eval")
    stub_judge(monkeypatch, content=json.dumps({"statuses": [True, True, True]}))
    cfg = JudgeConfig(model="stub", api_base="http://stub/v1", run_ground_truth_tests=True)

    from .unittests_laaj import compute_unittests_laaj_reward

    asyncio.run(
        compute_unittests_laaj_reward(ADD_GOOD, ADD_TESTS, judge=cfg, phase="eval", run_kwargs={"sandbox": SUBPROCESS})
    )
    metrics = get_and_reset_judge_metrics("eval")
    assert metrics["num_samples"] == 1
    assert "total_comparisons" not in metrics


# ---------------------------------------------------------------------------
# slime-facing surface
# ---------------------------------------------------------------------------


def make_args(**mbpp) -> SimpleNamespace:
    mbpp.setdefault("sandbox", {"mode": "subprocess"})
    return SimpleNamespace(mbpp_rlvr=mbpp, use_wandb=False)


def make_sample(response=ADD_GOOD, label=None, metadata=None):
    return SimpleNamespace(response=response, label=label if label is not None else ADD_TESTS, metadata=metadata or {})


def test_reward_func_signature_matches_slime_contract():
    """slime's plugin contract test asserts these exact parameter names."""
    import inspect

    assert tuple(inspect.signature(reward_func).parameters)[:2] == ("args", "sample")
    assert tuple(inspect.signature(group_reward_func).parameters)[:2] == ("args", "samples")


def test_reward_func_end_to_end():
    reward = asyncio.run(reward_func(make_args(variant="unittests"), make_sample()))
    assert reward == pytest.approx(2 / 3)


def test_per_sample_metadata_overrides_the_configured_variant():
    args = make_args(variant="noisy", noise={"type": "unit_test", "p": 1.0})
    sample = make_sample(metadata={"mbpp_variant": "unittests"})
    assert asyncio.run(reward_func(args, sample)) == pytest.approx(2 / 3)


def test_group_reward_func_routes_group_noise():
    args = make_args(variant="noisy", noise={"type": "group_rollout", "p": 1.0})
    samples = [make_sample() for _ in range(4)]
    rewards = asyncio.run(group_reward_func(args, samples))
    assert rewards == [pytest.approx(1 / 3)] * 4


def test_group_reward_func_falls_back_to_per_sample():
    args = make_args(variant="unittests")
    rewards = asyncio.run(group_reward_func(args, [make_sample() for _ in range(3)]))
    assert rewards == [pytest.approx(2 / 3)] * 3


def test_invalid_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        resolve_config(make_args(variant="nonsense"))


def test_invalid_noise_probability_is_rejected():
    with pytest.raises(ValueError, match="noise.p"):
        resolve_config(make_args(variant="noisy", noise={"p": 1.1}))


def test_judge_secret_is_not_cached_on_args(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-appear-on-args")
    args = make_args(variant="laaj")
    cfg = resolve_config(args)
    assert not hasattr(cfg.judge, "api_key")
    assert "should-not-appear-on-args" not in repr(vars(args))


def test_custom_judge_endpoint_does_not_receive_openai_key(monkeypatch):
    import openai

    from . import judge_client

    created = []
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-secret")
    monkeypatch.delenv("MBPP_JUDGE_API_KEY", raising=False)
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kwargs: created.append(kwargs) or SimpleNamespace())
    judge_client._clients.clear()

    judge_client.get_client(JudgeConfig(api_base="https://judge.example/v1"))
    assert created[0]["api_key"] == "local"


def test_config_is_cached_on_argparse_namespace():
    import argparse

    args = argparse.Namespace(mbpp_rlvr={"variant": "unittests"})
    first = resolve_config(args)
    assert resolve_config(args) is first
    assert args._mbpp_rlvr_resolved_config is first


def test_tag_phase_marks_eval_and_training():
    sample = make_sample()
    tag_phase(None, sample, rollout_id=7, evaluation=True)
    assert sample.metadata["mbpp_phase"] == "eval"
    assert sample.metadata["mbpp_rollout_id"] == 7

    other = make_sample()
    tag_phase(None, other, rollout_id=1, evaluation=False)
    assert other.metadata["mbpp_phase"] == "rollout"


def test_config_reads_nested_yaml_shape():
    args = make_args(
        variant="laaj",
        max_concurrency=7,
        judge={"model": "some-model", "scoring_mode": "combined", "batch_judge": False},
        noise={"type": "group_rollout", "p": 0.25, "fixed": True},
    )
    cfg = resolve_config(args)
    assert cfg.variant == "laaj"
    assert cfg.max_concurrency == 7
    assert cfg.judge.model == "some-model"
    assert cfg.judge.scoring_mode == "combined"
    assert cfg.judge.batch_judge is False
    assert (cfg.noise.type, cfg.noise.p, cfg.noise.fixed) == ("group_rollout", 0.25, True)
    assert cfg.sandbox.mode == "subprocess"


def test_shipped_configs_are_valid():
    """Every config in configs/ must resolve, so a typo is caught here not on a GPU."""
    import yaml

    config_dir = Path(__file__).parent / "configs"
    for path in sorted(config_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text()) or {}
        if "mbpp_rlvr" not in raw:
            continue  # eval configs use slime's own `eval:` schema
        cfg = resolve_config(SimpleNamespace(mbpp_rlvr=raw["mbpp_rlvr"], use_wandb=False))
        assert cfg.variant in ("unittests", "noisy", "laaj"), path


# ---------------------------------------------------------------------------
# Live judge (opt-in)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.getenv("MBPP_RUN_LIVE_JUDGE_TEST") != "1"
    or not (os.getenv("MBPP_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")),
    reason="set MBPP_RUN_LIVE_JUDGE_TEST=1 and a judge API key to opt in",
)
def test_live_judge_smoke():
    from .unittests_laaj import compute_unittests_laaj_reward

    cfg = JudgeConfig(
        model=os.getenv("MBPP_JUDGE_MODEL", "gpt-5-nano"),
        api_base=os.getenv("MBPP_JUDGE_API_BASE"),
        run_ground_truth_tests=False,
    )
    reward = asyncio.run(compute_unittests_laaj_reward(ADD_GOOD, ADD_TESTS, judge=cfg, phase="eval"))
    # add() is right for two of the three asserts; a competent judge should land near 2/3.
    assert 0.0 <= reward <= 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
