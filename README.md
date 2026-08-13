# RLVR with noisy rewards

This is a small research artifact from experiments on **reinforcement learning
with verifiable rewards (RLVR)** for MBPP. The experiments compared executed
unit-test rewards with controlled label noise and LLM-as-a-judge rewards. The
code was later extracted from a larger experimental codebase and adapted into
a self-contained example for [slime](https://github.com/THUDM/slime).

## Please read this first

The useful part of this repository is primarily the **reward implementation**
and the record of how the experiment was constructed. Do not rely heavily on
the launch scripts, infrastructure settings, or reported reproduction details:
they are lightly tested examples, not a maintained training stack or a bitwise
archive of the original environment. Review the code and security notes before
running model-generated Python.

The implementation, detailed setup instructions, limitations, and tests are in
[`examples/mbpp_rlvr`](examples/mbpp_rlvr/README.md). It is intended to be
copied into a slime checkout at that same path before running the slime launch
scripts.

Source code is provided under Apache-2.0. The included MBPP fixture is derived
from the CC BY 4.0 MBPP dataset; see
[`LICENSE-MBPP.md`](examples/mbpp_rlvr/testdata/LICENSE-MBPP.md).
