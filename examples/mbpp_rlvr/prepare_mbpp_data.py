# SPDX-License-Identifier: Apache-2.0
"""Download MBPP and format it for slime.

    python -m examples.mbpp_rlvr.prepare_mbpp_data --output-dir /root/mbpp --verify

Each output line is::

    {"reference_solution": "def f(...): ...",
     "question": [{"content": "<prompt>", "role": "user"}],
     "unit_tests": {"function_name": "f",
                    "test_cases": [{"test_input": "1, 2", "test_output": "3"}]}}

which slime reads with ``--input-key question --label-key unit_tests
--apply-chat-template``.

The prompt template and the assert parsing below are kept **byte-identical to
the runs this example reproduces**. Do not "improve" them without re-running the
baselines: both the prompt and the extracted expectations feed straight into the
reward, so any change moves the numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .unittests import TestCase, UnitTests

HF_DATASET_ID = "google-research-datasets/mbpp"
HF_DATASET_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
DEFAULT_SPLITS = ("train", "validation", "test")


def parse_assert(test: str, function_name: str) -> tuple[str, str]:
    """Split ``assert f(<args>) == <expected>`` into ``(args, expected)``.

    Deliberately naive, matching the original data prep: split on the *first*
    ``==`` and strip *one* trailing ``)``. See :func:`looks_unparseable`.
    """
    test_input = test.replace(f"assert {function_name}(", "").split("==")[0].strip()[:-1]
    test_output = test.split("==")[1].strip()
    return test_input, test_output


def looks_unparseable(test: str, function_name: str) -> bool:
    """True when :func:`parse_assert` probably mangles *test*.

    Known failure shapes: more than one ``==`` (a comparison inside the
    arguments), asserts wrapped in a call such as ``math.isclose(f(x), y)``, and
    asserts that do not compare at all (``assert f(x)``). These exist in MBPP and
    were present in the original runs, so they are reported rather than silently
    dropped unless ``--strict`` is passed.
    """
    if not test.strip().startswith(f"assert {function_name}("):
        return True
    if test.count("==") != 1:
        return True
    return False


def build_question(text: str, function_name: str, first_input: str, first_output: str) -> str:
    """The exact prompt template used by the original runs."""
    return (
        text
        + "\n"
        + f"The function should be named {function_name}."
        + " An example of the input and output is: "
        + f"{first_input} -> {first_output}."
        + " The function should be written in Python3. Enclose the function in ```python\n...\n```. For example,"
        + f"```python\ndef {function_name}(...):\n    ...\n```"
    )


def format_example(example: dict[str, Any], *, strict: bool) -> tuple[dict[str, Any] | None, int]:
    """Format one raw MBPP record. Returns ``(record_or_None, n_suspicious)``."""
    test_list = example["test_list"]
    if not test_list:
        return None, 0

    function_name = test_list[0].split("(")[0].replace("assert ", "")

    suspicious = sum(looks_unparseable(t, function_name) for t in test_list)
    kept = [t for t in test_list if not looks_unparseable(t, function_name)] if strict else list(test_list)
    if not kept:
        return None, suspicious

    parsed = [parse_assert(t, function_name) for t in kept]
    test_inputs = [p[0] for p in parsed]
    test_outputs = [p[1] for p in parsed]

    unit_tests = UnitTests(
        function_name=function_name,
        test_cases=[TestCase(test_input=i, test_output=o) for i, o in zip(test_inputs, test_outputs, strict=True)],
    )
    record = {
        "reference_solution": example["code"],
        "question": [
            {
                "content": build_question(
                    example.get("text") or example["prompt"], function_name, test_inputs[0], test_outputs[0]
                ),
                "role": "user",
            }
        ],
        "unit_tests": unit_tests.model_dump(),
    }
    return record, suspicious


async def verify(records: list[dict[str, Any]], sandbox_mode: str) -> float:
    """Score each reference solution with the reward. Should come out near 1.0."""
    from .unittests import SandboxConfig, compute_unittests_reward

    sandbox = SandboxConfig(mode=sandbox_mode)
    semaphore = asyncio.Semaphore(32)
    tasks = [
        compute_unittests_reward(
            "```python\n" + r["reference_solution"] + "\n```",
            r["unit_tests"],
            semaphore=semaphore,
            sandbox=sandbox,
        )
        for r in records
    ]
    rewards = await asyncio.gather(*tasks)
    return sum(rewards) / len(rewards) if rewards else 0.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--output-dir", default="./mbpp_data", help="Where to write mbpp-<split>.jsonl (default: %(default)s)"
    )
    p.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), help="Splits to export (default: %(default)s)")
    p.add_argument("--hf-dataset-id", default=HF_DATASET_ID)
    p.add_argument("--revision", default=HF_DATASET_REVISION, help="Hugging Face dataset revision")
    p.add_argument(
        "--hf-config", default="full", choices=["full", "sanitized"], help="MBPP subset (default: %(default)s)"
    )
    p.add_argument("--limit", type=int, default=None, help="Keep only the first N records per split")
    p.add_argument("--strict", action="store_true", help="Drop asserts the naive parser cannot handle")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    p.add_argument("--verify", action="store_true", help="Score reference solutions with the reward after writing")
    p.add_argument("--sandbox-mode", default="wasm", choices=["wasm", "auto", "subprocess"])
    args = p.parse_args(argv)

    import datasets

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        out_path = out_dir / f"mbpp-{split}.jsonl"
        if out_path.exists() and not args.overwrite:
            print(f"{out_path} exists; pass --overwrite to replace it.", file=sys.stderr)
            return 1

        ds = datasets.load_dataset(args.hf_dataset_id, args.hf_config, split=split, revision=args.revision)

        records: list[dict[str, Any]] = []
        total_suspicious = 0
        skipped = 0
        for example in ds:
            record, suspicious = format_example(example, strict=args.strict)
            total_suspicious += suspicious
            if record is None:
                skipped += 1
                continue
            records.append(record)
            if args.limit is not None and len(records) >= args.limit:
                break

        with open(out_path, "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        print(f"Saved {len(records)} examples to {out_path}")
        if total_suspicious:
            verb = "dropped" if args.strict else "kept anyway (rerun with --strict to drop)"
            print(f"  {total_suspicious} assert(s) the naive parser may mangle: {verb}")
        if skipped:
            print(f"  {skipped} example(s) skipped entirely (no usable asserts)")

        if args.verify:
            mean = asyncio.run(verify(records, args.sandbox_mode))
            print(f"  reference-solution mean reward: {mean:.4f} (expect close to 1.0)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
