# SPDX-License-Identifier: Apache-2.0
"""Sandboxed unit-test verifier for MBPP-style RLVR.

The reward for a response is the fraction of unit tests its extracted code
passes:

* No ```` ```python ```` block in the response -> ``no_code_block_score``
  (``-0.25`` by default: a small penalty, distinct from "wrote code that fails").
* The generated script fails to run at all (syntax error, timeout, OOM) -> ``0.0``.
* Otherwise -> ``passed / total``.

All test cases for one sample run in a *single* script that returns one tagged
actual value per case, so a sample costs one sandbox invocation regardless of
how many tests it has. Expected values are deliberately omitted from that
script and compared in the trusted parent after safe literal parsing. A
per-script nonce prevents accidental output collisions. The protocol hardens
reward integrity; WASM sandboxing separately protects the host.
"""

from __future__ import annotations

import ast
import asyncio
import enum
import logging
import os
import random
import re
import secrets
import shutil
import signal
import tempfile
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .wasm_sandbox import SandboxOutcome, get_sandbox, resolve_wasm_path

logger = logging.getLogger(__name__)

# Probability of dumping a full response to the debug log, to keep training logs
# usable while still giving occasional visibility into what the model emits.
RANDOM_DEBUG_PROBABILITY = 0.01
RANDOM_DEBUG_PROBABILITY_NO_CODE_BLOCK = 0.01

NO_CODE_BLOCK_SCORE = -0.25

_CODE_BLOCK_RE = re.compile(r"```python(.*?)```", re.DOTALL)


def _make_result_prefix() -> str:
    """A fresh, unguessable tag prefix for one script's result lines.

    A fixed prefix is forgeable: the model's own ``print()`` runs *before* the
    harness line for the test case it is executing, so code that prints
    ``<prefix>0_PASS`` on every call can overwrite the genuine verdict for
    test 0 while test 2 is running. Because the nonce is drawn per script and
    never appears in the prompt, the model cannot construct a matching line.
    """
    return f"__SLIME_MBPP_{secrets.token_hex(8)}_"


class TestCaseStatus(enum.Enum):
    __test__ = False

    SUCCESS = "success"
    KILLED = "killed"
    TIMEOUT = "timeout"
    FAILURE = "failure"
    ERROR = "error"


class TestResult(BaseModel):
    status: TestCaseStatus
    output: str | None = None
    error: str | None = None


class TestCase(BaseModel):
    test_input: str
    test_output: str


class UnitTests(BaseModel):
    function_name: str
    test_cases: list[TestCase]


@dataclass(frozen=True)
class SandboxConfig:
    """How to execute model-generated code.

    ``mode="auto"`` prefers WASM and silently falls back to a subprocess;
    ``mode="wasm"`` fails loudly instead, so benchmark numbers stay comparable.
    """

    mode: str = "wasm"  # wasm (safe default) | auto | subprocess (unsafe)
    wasm_python_path: str | None = None
    timeout_seconds: int = 3
    memory_kb: int = 100_000
    max_output_bytes: int = 1_000_000


SANDBOX_MODES = ("auto", "wasm", "subprocess")


def _clean_code(code: str) -> str:
    """Preserve generated Python exactly, apart from fence-adjacent whitespace.

    Earlier experiment code removed comments and triple-quoted strings with
    regular expressions. That also corrupted valid string literals (for
    example ``return \"\"\"hello\"\"\"``), so the shareable version deliberately
    avoids source rewriting.
    """
    return code.strip()


def _build_single_script(code: str, function_name: str, test_cases: list[TestCase], prefix: str) -> str:
    """Build one script that emits actual values without embedding expectations.

    Expected outputs remain in the trusted parent process. Generated code can
    tamper with its own output, but it cannot discover hidden expected values
    by inspecting the verifier script or rewrite a boolean verdict.
    """
    sys_name = f"__slime_sys_{secrets.token_hex(8)}"
    emit_name = f"__slime_emit_{secrets.token_hex(8)}"
    repr_name = f"__slime_repr_{secrets.token_hex(8)}"
    lines = [
        f"import sys as {sys_name}",
        f"{emit_name} = {sys_name}.stdout.write",
        f"{repr_name} = repr",
        code.strip(),
        "",
    ]
    for i, tc in enumerate(test_cases):
        lines.append(
            f"try:\n"
            f"    __r = {function_name}({tc.test_input})\n"
            f'    {emit_name}("{prefix}{i}_VALUE_" + {repr_name}(__r) + "\\n")\n'
            f"except Exception:\n"
            f'    {emit_name}("{prefix}{i}_ERROR\\n")'
        )
    return "\n".join(lines)


def _build_expected_script(test_cases: list[TestCase], prefix: str) -> str:
    """Build a clean sandbox script for non-literal trusted expectations."""
    lines = ["import sys", "__emit = sys.stdout.write", "__safe_repr = repr", ""]
    for i, test_case in enumerate(test_cases):
        lines.append(
            f"try:\n"
            f"    __expected = ({test_case.test_output})\n"
            f'    __emit("{prefix}{i}_VALUE_" + __safe_repr(__expected) + "\\n")\n'
            f"except Exception:\n"
            f'    __emit("{prefix}{i}_ERROR\\n")'
        )
    return "\n".join(lines)


def _outcome_to_result(outcome: SandboxOutcome) -> TestResult:
    if outcome.ok:
        return TestResult(status=TestCaseStatus.SUCCESS, output=outcome.stdout)
    if outcome.timed_out:
        return TestResult(status=TestCaseStatus.TIMEOUT, error=outcome.stderr)
    return TestResult(status=TestCaseStatus.FAILURE, error=outcome.stderr)


async def run_safe_test(
    script: str,
    run_cwd: str | None = None,
    sandbox: SandboxConfig | None = None,
) -> TestResult:
    """Execute *script* in a sandbox and return the result.

    Uses the WASM sandbox when available (no fork/exec per script), otherwise a
    subprocess with ulimit guards.
    """
    sandbox = sandbox or SandboxConfig()
    if sandbox.mode not in SANDBOX_MODES:
        raise ValueError(f"Unknown sandbox mode {sandbox.mode!r}; expected one of {SANDBOX_MODES}.")

    if sandbox.mode != "subprocess":
        wasm = get_sandbox(
            sandbox.wasm_python_path,
            timeout_seconds=sandbox.timeout_seconds,
            memory_kb=sandbox.memory_kb,
            max_output_bytes=sandbox.max_output_bytes,
        )
        if wasm is not None:
            return _outcome_to_result(await asyncio.to_thread(wasm.run, script))
        if sandbox.mode == "wasm":
            raise RuntimeError(
                "sandbox.mode is 'wasm' but the WASM runtime is unavailable. Install `wasmtime` and "
                f"point sandbox.wasm_python_path (or $MBPP_WASM_PYTHON_PATH) at a CPython wasm32-wasi "
                f"binary; see README.md. Resolved path: {resolve_wasm_path(sandbox.wasm_python_path)}"
            )

    return await _run_safe_test_subprocess(script, run_cwd, sandbox)


class _OutputLimitExceeded(Exception):
    pass


async def _read_limited(stream: asyncio.StreamReader, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await stream.read(min(65_536, limit + 1))
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > limit:
            raise _OutputLimitExceeded(f"subprocess output exceeded {limit} bytes")
        chunks.append(chunk)


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=0.5)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()


async def _run_safe_test_subprocess(
    script: str,
    run_cwd: str | None,
    sandbox: SandboxConfig,
) -> TestResult:
    """Unsafe fallback with resource guards; not an isolation boundary.

    Generated code can still access the host filesystem and network. The
    process is nevertheless bounded by CPU time, a wall deadline, virtual
    memory where the platform supports ``ulimit -v``, and captured-output size.
    The whole process group is reaped on timeout, cancellation, or output flood.
    """
    if sandbox.timeout_seconds <= 0 or sandbox.memory_kb <= 0 or sandbox.max_output_bytes <= 0:
        raise ValueError("sandbox limits must all be positive")

    cwd = run_cwd if run_cwd is not None else tempfile.mkdtemp()
    we_created_cwd = run_cwd is None
    proc: asyncio.subprocess.Process | None = None

    try:
        cmd = (
            f"ulimit -Sv {sandbox.memory_kb} 2>/dev/null || true; "
            f"ulimit -St {sandbox.timeout_seconds}; "
            "exec python3 -c 'import sys; exec(sys.stdin.read())'"
        )
        # Do not copy API keys or other parent-process secrets into the explicit
        # unsafe backend. This does not make same-user host execution secure.
        child_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONHASHSEED": "0",
        }
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=child_env,
            start_new_session=True,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        async def feed_stdin() -> None:
            proc.stdin.write(script.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            await proc.stdin.wait_closed()

        _, stdout, stderr, _ = await asyncio.wait_for(
            asyncio.gather(
                feed_stdin(),
                _read_limited(proc.stdout, sandbox.max_output_bytes),
                _read_limited(proc.stderr, sandbox.max_output_bytes),
                proc.wait(),
            ),
            timeout=sandbox.timeout_seconds,
        )

        if proc.returncode == 0:
            return TestResult(status=TestCaseStatus.SUCCESS, output=stdout.decode(errors="replace"))
        if proc.returncode == -signal.SIGKILL:
            return TestResult(status=TestCaseStatus.KILLED, error="Process killed (OOM?)")
        if proc.returncode == -signal.SIGXCPU:
            return TestResult(status=TestCaseStatus.TIMEOUT, error="CPU limit exceeded")
        return TestResult(status=TestCaseStatus.FAILURE, error=stderr.decode(errors="replace"))

    except TimeoutError:
        if proc is not None:
            await _terminate_process_group(proc)
        return TestResult(status=TestCaseStatus.TIMEOUT, error="Wall-clock limit exceeded")
    except _OutputLimitExceeded as e:
        if proc is not None:
            await _terminate_process_group(proc)
        return TestResult(status=TestCaseStatus.FAILURE, error=str(e))
    except asyncio.CancelledError:
        if proc is not None:
            await _terminate_process_group(proc)
        raise
    except Exception as e:
        if proc is not None:
            await _terminate_process_group(proc)
        return TestResult(status=TestCaseStatus.ERROR, error=str(e))
    finally:
        if we_created_cwd:
            shutil.rmtree(cwd, ignore_errors=True)


_INVALID_VALUE = object()


def _parse_repr_value(value_repr: str) -> Any:
    """Safely parse common literal-like reprs returned by MBPP solutions."""
    try:
        return ast.literal_eval(value_repr)
    except (SyntaxError, ValueError):
        # Counter compares equal to a dict, and defaultdict(list) is used by
        # one pinned reference solution. Unwrap only these strict repr shapes;
        # never eval model-controlled output.
        counter = re.fullmatch(r"Counter\((.*)\)", value_repr)
        if counter:
            return ast.literal_eval(counter.group(1))
        default_dict = re.fullmatch(r"defaultdict\(<class 'list'>, (.*)\)", value_repr)
        if default_dict:
            return ast.literal_eval(default_dict.group(1))
        raise


def _parse_actual_output(output: str | None, num_tests: int, prefix: str) -> list[Any] | None:
    """Parse exactly one ordered actual-value record per case, or fail closed."""
    if not output:
        return None
    values: list[Any] = []
    line_re = re.compile(rf"^{re.escape(prefix)}(\d+)_(VALUE_(.*)|ERROR)\s*$")
    for line in output.splitlines():
        match = line_re.match(line.strip())
        if not match:
            continue
        idx = int(match.group(1))
        if idx != len(values) or idx >= num_tests:
            return None
        if match.group(2) == "ERROR":
            values.append(_INVALID_VALUE)
            continue
        try:
            values.append(_parse_repr_value(match.group(3)))
        except (SyntaxError, ValueError):
            values.append(_INVALID_VALUE)
    return values if len(values) == num_tests else None


def _parse_expected_literals(test_cases: list[TestCase]) -> list[Any] | None:
    """Parse expectations in the trusted parent when every value is literal."""
    try:
        return [ast.literal_eval(test_case.test_output) for test_case in test_cases]
    except (SyntaxError, ValueError):
        return None


def _historical_compare(actual: Any, expected: Any, expression: str) -> bool:
    """Preserve the original naive parser's Python-expression semantics.

    An unparenthesized comma on the right side made the historical harness
    evaluate a non-empty tuple such as ``(actual == -1, -6)``, which is always
    truthy. Keeping that quirk is necessary for reported MBPP preprocessing
    fidelity; ``prepare_mbpp_data --strict`` drops these suspicious asserts.
    """
    try:
        combined = ast.parse(f"__actual == {expression}", mode="eval").body
    except SyntaxError:
        return False
    if isinstance(combined, ast.Tuple):
        return bool(combined.elts)
    return actual == expected


def extract_code(llm_response: str) -> str | None:
    """Return the cleaned contents of the first ```python block, or None."""
    code_block = _CODE_BLOCK_RE.search(llm_response)
    if not code_block:
        return None
    return _clean_code(code_block.group(1))


async def run_unittests(
    llm_response: str,
    unittests: dict[str, Any],
    *,
    semaphore: asyncio.Semaphore | None = None,
    run_cwd: str | None = None,
    sandbox: SandboxConfig | None = None,
    no_code_block_score: float = NO_CODE_BLOCK_SCORE,
) -> tuple[float, list[bool]]:
    """Run unit tests and return ``(reward, pass_per_case)``."""
    # The label is only needed if there is code to run against it, so validate
    # it lazily. A response with no code block is scored on format alone.
    code_block = extract_code(llm_response)
    try:
        unit_tests = UnitTests.model_validate(unittests)
    except Exception as e:
        if code_block is None:
            return (no_code_block_score, [])
        raise ValueError(
            "Sample label is not a valid unit-test spec. Expected "
            '{"function_name": str, "test_cases": [{"test_input": str, "test_output": str}, ...]}; '
            f"check --label-key. Got: {unittests!r:.200}"
        ) from e
    n = len(unit_tests.test_cases)

    if code_block is None:
        logger.info("No code block found in the generated code")
        if random.random() < RANDOM_DEBUG_PROBABILITY_NO_CODE_BLOCK:
            logger.debug("The LLM response is:\n%s", llm_response)
        return (no_code_block_score, [False] * n)
    if random.random() < RANDOM_DEBUG_PROBABILITY:
        logger.debug("Code block found in the LLM response. The LLM response is:\n%s", llm_response)

    async def execute(script: str) -> TestResult:
        if semaphore is not None:
            async with semaphore:
                return await run_safe_test(script, run_cwd=run_cwd, sandbox=sandbox)
        return await run_safe_test(script, run_cwd=run_cwd, sandbox=sandbox)

    prefix = _make_result_prefix()
    script = _build_single_script(code_block, unit_tests.function_name, unit_tests.test_cases, prefix)
    run_result = await execute(script)
    if run_result.status != TestCaseStatus.SUCCESS:
        return (0.0, [False] * n)

    actual_values = _parse_actual_output(run_result.output, n, prefix)
    if actual_values is None:
        return (0.0, [False] * n)

    expected_values = _parse_expected_literals(unit_tests.test_cases)
    if expected_values is None:
        # A few historical MBPP labels contain a non-literal expression such
        # as sys.getsizeof(...). Evaluate labels in a separate clean sandbox,
        # never in the script containing generated code, so expectations remain
        # hidden from that code and use the same Python runtime semantics.
        expected_prefix = _make_result_prefix()
        expected_result = await execute(_build_expected_script(unit_tests.test_cases, expected_prefix))
        if expected_result.status != TestCaseStatus.SUCCESS:
            return (0.0, [False] * n)
        expected_values = _parse_actual_output(expected_result.output, n, expected_prefix)
        if expected_values is None:
            return (0.0, [False] * n)

    pass_per_case = [
        actual is not _INVALID_VALUE
        and expected is not _INVALID_VALUE
        and _historical_compare(actual, expected, test_case.test_output)
        for actual, expected, test_case in zip(actual_values, expected_values, unit_tests.test_cases, strict=True)
    ]
    score = sum(pass_per_case) / n if n else 0.0
    return (score, pass_per_case)


async def get_unittests_pass_per_case(
    llm_response: str,
    unittests: dict[str, Any],
    **kwargs: Any,
) -> list[bool]:
    """Pass/fail per test case. Always ``len(unittests["test_cases"])`` entries."""
    _, pass_per_case = await run_unittests(llm_response, unittests, **kwargs)
    return pass_per_case


async def compute_unittests_reward(
    llm_response: str,
    unittests: dict[str, Any],
    **kwargs: Any,
) -> float:
    """Reward (float) from unit test results."""
    score, _ = await run_unittests(llm_response, unittests, **kwargs)
    return score
