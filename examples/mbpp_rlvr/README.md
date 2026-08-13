# MBPP RLVR with slime

A self-contained example of reinforcement learning with verifiable rewards
(RLVR) on [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp).
It provides:

- an executed unit-test reward with partial credit;
- four controlled label-noise variants;
- an LLM-as-a-judge (LAAJ) reward with binary, confidence, log-probability, and
  combined scoring;
- data preparation, offline tests, evaluation configs, and Qwen3 launchers for
  stock [slime](https://github.com/THUDM/slime).

The only slime-facing module is `rewards.py`. The integration uses public slime
hooks (`--custom-rm-path`, `--custom-config-path`, sample hooks, and logging
hooks) and does not require a slime patch.

> [!WARNING]
> This reward executes model-generated Python. The shipped configs fail closed
> on a WebAssembly sandbox. Do not switch to `auto` or `subprocess` on a host
> containing credentials, private data, or network access. The subprocess
> backend has resource guards but **is not an isolation boundary**.

## Layout

| Path | Purpose |
| --- | --- |
| `unittests.py` | Code extraction, test harness, subprocess backend, and clean reward |
| `wasm_sandbox.py` | Persistent Wasmtime/CPython-WASI sandbox |
| `noisy_unittests.py` | Per-test, per-rollout, and group-level label noise |
| `unittests_laaj.py` / `judge_client.py` | Judge prompts, scoring, API client, and metrics |
| `rewards.py` | slime entry points, configuration, lifecycle, and logging hooks |
| `prepare_mbpp_data.py` | Hugging Face MBPP to slime JSONL |
| `configs/` | Reward and evaluation configuration |
| `test_rewards.py` | Offline reward tests |
| `run_qwen3_1.7B_smoke.sh` | Small wiring check |
| `run_qwen3_8B.sh` | Full 8-GPU slime adaptation |

## 1. Environment

Start from a current slime checkout and its normal training image:

```bash
cd /root/slime
pip install -e . --no-deps
pip install -r examples/mbpp_rlvr/requirements.txt
```

`pytest` is needed only for the self-test. `datasets`, `numpy`, `openai`,
`pydantic`, and PyYAML are already slime dependencies.

### Download the CPython WASI runtime

The 26 MB binary is intentionally not committed because slime rejects files
larger than 1 MB. Download the pinned public release and verify it:

```bash
cd /root/slime
mkdir -p examples/mbpp_rlvr/assets
curl -fL \
  'https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python%2F3.12.0%2B20231211-040d5a6/python-3.12.0.wasm' \
  -o examples/mbpp_rlvr/assets/python-3.12.0.wasm
printf '%s  %s\n' \
  e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763 \
  examples/mbpp_rlvr/assets/python-3.12.0.wasm | sha256sum -c -
```

Expected size: 26,267,204 bytes. Alternatively set
`MBPP_WASM_PYTHON_PATH=/absolute/path/python.wasm`. `mode: wasm` raises rather
than degrading if Wasmtime or the binary is unavailable, which keeps benchmark
runs comparable and safe by default.

The WASI instance receives no preopened directories, sockets, or environment
variables. The config also bounds linear memory and wall time. Stdout and
stderr use bounded in-memory Wasmtime callbacks: bytes beyond the configured
limit are discarded and the run fails, rather than filling temporary storage.
Run the complete training stack in a disposable container or VM as an
additional boundary.

### Unsafe subprocess mode

`mode: subprocess` is useful for local debugging and the offline tests. It has
CPU, wall-time, memory (Linux), and output limits and receives a minimal
environment. It still runs as the Ray worker's Unix user and can access that
user's filesystem, `/proc`, and network. `mode: auto` prefers WASM but fails
open to this backend. Neither mode is appropriate for untrusted code on a
credentialed host; all shipped training configs use `mode: wasm`.

The nonce-based output protocol prevents accidental/static result-line
collisions. Generated code receives test inputs but not expected outputs; it
emits actual values, which the trusted parent safely parses and compares with
the hidden expectations. This blocks generated code from rewriting an
in-process pass/fail verdict, although memorizing a public benchmark remains a
standard benchmark-contamination risk.

## 2. Prepare MBPP

```bash
python -m examples.mbpp_rlvr.prepare_mbpp_data \
  --output-dir /root/mbpp \
  --verify
```

This writes `mbpp-{train,validation,test}.jsonl` with:

```json
{
  "reference_solution": "def f(...): ...",
  "question": [{"role": "user", "content": "..."}],
  "unit_tests": {
    "function_name": "f",
    "test_cases": [{"test_input": "1, 2", "test_output": "3"}]
  }
}
```

The formatter pins Hugging Face revision
`4bb6404fdc6cacfda99d4ac4205087b89d32030c` and deliberately preserves the
prompt and naïve assert parser used by the original experiments. It reports
suspicious asserts; `--strict` drops them
but does **not** reproduce the original dataset. With the non-strict full split,
the reference-solution means measured by this example are:

| Split | Records | Mean reward |
| --- | ---: | ---: |
| train | 374 | 0.9920 |
| validation | 90 | 1.0000 |
| test | 500 | 0.9900 |

These are the pinned CPython 3.12 WASI results after preserving valid
triple-quoted strings. The lower train/test values reflect parser/test-data edge
cases and one reference solution that exceeds the three-second WASM deadline.
The subprocess backend uses the host's Python version and is not numerically
identical on every floating-point equality test (three of 500 test records
differed under Python 3.14). Use `--sandbox-mode subprocess` only for an
explicit unsafe local comparison, not to reproduce the published numbers.

## 3. Verify the reward offline

Normal tests are offline even when an API key exists:

```bash
pip install pytest
pytest examples/mbpp_rlvr/test_rewards.py -q
# Equivalent (still requires pytest):
python -m examples.mbpp_rlvr.test_rewards
```

To opt into the one live judge smoke test:

```bash
MBPP_RUN_LIVE_JUDGE_TEST=1 \
MBPP_JUDGE_API_KEY=... \
pytest examples/mbpp_rlvr/test_rewards.py -q -k live_judge
```

Current slime's plugin contracts can also validate both call shapes:

```bash
SLIME_CONTRACT_CUSTOM_RM_PATH=examples.mbpp_rlvr.rewards.reward_func \
  pytest tests/plugin_contracts/test_plugin_path_loading_contracts.py -q

SLIME_CONTRACT_CUSTOM_RM_PATH=examples.mbpp_rlvr.rewards.group_reward_func \
SLIME_CONTRACT_GROUP_RM=1 \
  pytest tests/plugin_contracts/test_plugin_path_loading_contracts.py -q
```

## 4. Model setup and smoke test

```bash
hf download Qwen/Qwen3-1.7B --local-dir /root/Qwen3-1.7B
source scripts/models/qwen3-1.7B.sh
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
  ${MODEL_ARGS[@]} \
  --hf-checkpoint /root/Qwen3-1.7B \
  --save /root/Qwen3-1.7B_torch_dist

bash examples/mbpp_rlvr/run_qwen3_1.7B_smoke.sh
```

The smoke launcher uses two GPUs, eight rollout steps, no eval, and no W&B. To
inspect generation/reward wiring without trainer updates:

```bash
bash examples/mbpp_rlvr/run_qwen3_1.7B_smoke.sh --debug-rollout-only
```

Launchers run `ray stop --force` by default but never issue host-wide `pkill`.
Set `RESET_RAY=0` to use an existing Ray cluster.

## 5. Full reward variants

Prepare and convert Qwen3-8B as shown in the launcher header, then select one
configuration:

```bash
# Executed tests
bash examples/mbpp_rlvr/run_qwen3_8B.sh configs/unittests.yaml

# Controlled label noise (edit noise.type / p / fixed first)
bash examples/mbpp_rlvr/run_qwen3_8B.sh configs/noisy_unittests.yaml

# LLM-as-a-judge
bash examples/mbpp_rlvr/run_qwen3_8B.sh configs/unittests_laaj.yaml
```

Pass additional slime arguments after the config, for example
`--debug-rollout-only`. Checkpoints default to `/root/mbpp_rlvr_qwen3_8B` and
can be redirected with `OUTPUT_DIR=/path`.

### Noise modes

| `noise.type` | Draw | slime mode |
| --- | --- | --- |
| `unit_test` | Independently flip each test outcome | per sample |
| `sample_rollout` | Flip all outcomes for one response | per sample |
| `group_unit_test` | Share one per-test flip mask across a GRPO group | `--group-rm` |
| `group_rollout` | Flip every response in a group together | `--group-rm` |

`fixed: true` hashes the unit-test label into a deterministic mask, so a prompt
is mislabeled the same way every epoch. Negative no-code-block rewards are never
flipped.

Current upstream slime rejects `--group-rm` in its eval path. The launcher
detects `group_*`, selects `group_reward_func`, and disables in-run evaluation
with a warning. Run a separate clean evaluation from checkpoints if those
curves are required. This differs from the original fork, which could retain
eval during group-noise training.

### LLM-as-a-judge

The key comes only from the process environment and is never cached on slime's
serializable args object. For OpenAI's default endpoint, set
`OPENAI_API_KEY` (or the explicit override `MBPP_JUDGE_API_KEY`). A custom
`judge.api_base` receives only `MBPP_JUDGE_API_KEY`; otherwise the client sends
the dummy token `local`, so an OpenAI credential is never forwarded to an
arbitrary endpoint. Never place a key in YAML because slime copies args into
experiment metadata. Export the key **before** this launcher starts Ray so Ray
processes inherit it. Keys are not interpolated into `ray job submit` argv or
xtrace output.

For an OpenAI-compatible self-hosted judge, set `judge.api_base` and `model` in
`configs/unittests_laaj.yaml`. Serve it on a separate host or reserve dedicated
GPUs: the 8-GPU launcher allocates its node to actor/rollout work and does not
start or reserve resources for a judge server.

Scoring modes:

- `binary`: pass/fail;
- `confidence`: probability of pass from 0 to 100;
- `logprob`: `P(true)` from token log probabilities (per-test calls only; the
  endpoint must support logprobs);
- `combined`: verdict plus confidence that the verdict is correct, converted to
  probability of pass.

Training can execute ground-truth tests solely to report judge accuracy,
precision, recall, usage, cost (when prices are configured), and entropy. A
metrics-side sandbox failure never changes the judge reward. LAAJ runs
automatically select `eval_mbpp_laaj.yaml`, which reports executed-test and
judge eval side by side.

## Configuration and slime entry points

`--custom-config-path` loads the namespaced `mbpp_rlvr:` YAML onto slime's args.
Do not add secrets there. The launcher wires:

```text
examples.mbpp_rlvr.rewards.reward_func
examples.mbpp_rlvr.rewards.group_reward_func
examples.mbpp_rlvr.rewards.tag_phase
examples.mbpp_rlvr.rewards.log_rollout_data
examples.mbpp_rlvr.rewards.log_eval_rollout_data
```

Per-sample metadata may set `mbpp_variant` to `unittests`, `noisy`, or `laaj`.
The phase hook sets `mbpp_phase` because upstream slime passes the eval flag to
sample hooks but not reward functions.

## Reproduction fidelity

The data prompt/parser, reward definitions, noise semantics, GRPO/task
hyperparameters, and optimizer scalar values come from the experiment code.
This directory is a clean stock-slime adaptation, not a bitwise reproduction of
that training stack:

- current slime replaces a historical slime fork;
- the full launcher uses a portable colocated 8-GPU topology rather than the
  historical model-parallel topology and internal optimizer/offload settings;
- upstream slime cannot run group RM and eval together;
- the judge client uses `openai.AsyncOpenAI` rather than the historical client;
- the shared verifier preserves valid triple-quoted Python strings instead of
  applying the historical regex source cleaner;
- the subprocess backend gained wall/output cleanup, and safe configs now fail
  closed on WASM.

These changes are intentional for portability and safety. Treat newly produced
training curves as an implementation-faithful rerun, not an exact systems-level
reproduction. Record the slime/model/dataset revisions, config, seed, and output
checkpoint path for every run.

## Data and code licensing

MBPP is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 20-record test
fixture is derived from its validation split; see `testdata/LICENSE-MBPP.md`.
Cite Austin et al., *Program Synthesis with Large Language Models* (2021).

The example code is provided under slime's Apache-2.0 license. It was adapted
from reward code used for the referenced experiments in a training stack based
on public slime commit `a1ee76cfe1c0fbb4511d5bc2d2fc28622728121c`; the stock
slime integration, safety hardening, OpenAI client, and documentation were
prepared for this standalone example. The linked CPython WASI binary is not
redistributed and remains under its upstream licenses.
