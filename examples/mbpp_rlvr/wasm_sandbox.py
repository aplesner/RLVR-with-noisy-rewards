# SPDX-License-Identifier: Apache-2.0
"""WebAssembly sandbox for running Python scripts via wasmtime.

Provides a persistent :class:`WasmSandbox` that compiles the CPython WASM binary
once and reuses the ``Engine``/``Module``/``Linker`` across invocations. Each
call to :meth:`WasmSandbox.run` creates a fresh ``Store`` with an epoch-based
deadline for wall-clock timeout enforcement.

Use :func:`get_sandbox` to obtain the module-level singleton (lazy-initialized).
It returns ``None`` when the ``wasmtime`` package or the WASM binary is
unavailable, so callers can fall back to subprocess execution transparently.

The WASM binary is not vendored (~26 MB). See README.md for the download
command and checksum.

This module deliberately knows nothing about rewards: :meth:`WasmSandbox.run`
returns a plain :class:`SandboxOutcome` and the caller maps it onto whatever
result type it uses. That keeps the dependency one-way.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: Looked up when the config does not pin ``sandbox.wasm_python_path``.
WASM_PATH_ENV_VAR = "MBPP_WASM_PYTHON_PATH"

_DEFAULT_WASM_PATH = os.path.join(os.path.dirname(__file__), "assets", "python-3.12.0.wasm")


@dataclass
class SandboxOutcome:
    """Result of executing one script in the sandbox."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class _BoundedOutput:
    """In-memory WASI output sink that never retains more than its limit."""

    def __init__(self, limit: int):
        self._limit = limit
        self._data = bytearray()
        self.exceeded = False

    def __call__(self, chunk: bytes) -> int:
        remaining = self._limit - len(self._data)
        if remaining > 0:
            self._data.extend(chunk[:remaining])
        if len(chunk) > remaining:
            self.exceeded = True
        # Report the whole write as consumed. Extra bytes are discarded, so a
        # printing loop cannot consume unbounded host memory or temporary disk.
        return len(chunk)

    def text(self) -> str:
        return self._data.decode(errors="replace")


class WasmSandbox:
    """Persistent WASM sandbox for CPython script execution.

    Heavy objects (Engine, Module, Linker) are created once in ``__init__`` and
    shared across all :meth:`run` calls. A single daemon thread increments the
    engine epoch every second, so per-Store deadlines map directly to wall-clock
    seconds.
    """

    def __init__(
        self,
        wasm_binary_path: str,
        timeout_seconds: int = 3,
        memory_kb: int = 100_000,
        max_output_bytes: int = 1_000_000,
    ):
        from wasmtime import Config, Engine, Linker, Module

        cfg = Config()
        cfg.epoch_interruption = True
        cfg.cache = True
        self._engine = Engine(cfg)
        self._module = Module.from_file(self._engine, wasm_binary_path)
        self._linker = Linker(self._engine)
        self._linker.define_wasi()
        self._timeout_seconds = timeout_seconds
        self._memory_bytes = memory_kb * 1024
        self._max_output_bytes = max_output_bytes

        self._ticker = threading.Thread(target=self._tick_loop, daemon=True)
        self._ticker.start()

    def _tick_loop(self) -> None:
        while True:
            time.sleep(1)
            self._engine.increment_epoch()

    def run(self, script: str) -> SandboxOutcome:
        """Execute *script* inside the WASM sandbox."""
        from wasmtime import Store, WasiConfig

        store = Store(self._engine)
        store.set_limits(memory_size=self._memory_bytes)
        store.set_epoch_deadline(self._timeout_seconds)

        wasi_cfg = WasiConfig()
        wasi_cfg.argv = ("python", "-c", script)
        stdout = _BoundedOutput(self._max_output_bytes)
        stderr = _BoundedOutput(self._max_output_bytes)
        wasi_cfg.stdout_custom = stdout
        wasi_cfg.stderr_custom = stderr
        store.set_wasi(wasi_cfg)

        instance = self._linker.instantiate(store, self._module)
        start_fn = instance.exports(store)["_start"]
        try:
            start_fn(store)
            if stdout.exceeded:
                return SandboxOutcome(ok=False, stderr="WASM stdout limit exceeded")
            if stderr.exceeded:
                return SandboxOutcome(ok=False, stderr="WASM stderr limit exceeded")
            return SandboxOutcome(ok=True, stdout=stdout.text())
        except Exception as e:
            if stdout.exceeded:
                return SandboxOutcome(ok=False, stderr="WASM stdout limit exceeded")
            if stderr.exceeded:
                return SandboxOutcome(ok=False, stderr="WASM stderr limit exceeded")
            error = str(e)
            if "epoch" in error.lower() or "wasm trap: interrupt" in error.lower():
                logger.warning("WASM epoch deadline exceeded (script_bytes=%d).", len(script.encode()))
                return SandboxOutcome(ok=False, timed_out=True, stderr="Epoch deadline exceeded")
            return SandboxOutcome(ok=False, stderr=stderr.text() or error)


# ---------------------------------------------------------------------------
# Module-level singleton, keyed on (path, timeout)
# ---------------------------------------------------------------------------

_sandboxes: dict[tuple[str, int, int, int], WasmSandbox | None] = {}
_sandbox_lock = threading.Lock()


def resolve_wasm_path(configured_path: str | None = None) -> str | None:
    """Resolve the WASM binary path, or ``None`` if no candidate exists.

    Order: the configured path, then ``$MBPP_WASM_PYTHON_PATH``, then
    ``assets/python-3.12.0.wasm`` next to this file.
    """
    for candidate in (configured_path, os.environ.get(WASM_PATH_ENV_VAR), _DEFAULT_WASM_PATH):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def get_sandbox(
    configured_path: str | None = None,
    timeout_seconds: int = 3,
    memory_kb: int = 100_000,
    max_output_bytes: int = 1_000_000,
) -> WasmSandbox | None:
    """Return a shared :class:`WasmSandbox`, or ``None`` if unavailable.

    Initialization is attempted once per limit tuple; failures are cached as
    ``None`` so we do not retry a broken runtime on every sample.
    """
    if timeout_seconds <= 0 or memory_kb <= 0 or max_output_bytes <= 0:
        raise ValueError("sandbox limits must all be positive")

    wasm_path = resolve_wasm_path(configured_path)
    if wasm_path is None:
        key = ("", timeout_seconds, memory_kb, max_output_bytes)
        with _sandbox_lock:
            if key not in _sandboxes:
                logger.info(
                    "No WASM binary found (config=%s, $%s, %s); using subprocess execution.",
                    configured_path,
                    WASM_PATH_ENV_VAR,
                    _DEFAULT_WASM_PATH,
                )
                _sandboxes[key] = None
        return None

    key = (wasm_path, timeout_seconds, memory_kb, max_output_bytes)
    if key in _sandboxes:
        return _sandboxes[key]

    with _sandbox_lock:
        if key in _sandboxes:
            return _sandboxes[key]
        try:
            _sandboxes[key] = WasmSandbox(
                wasm_path,
                timeout_seconds=timeout_seconds,
                memory_kb=memory_kb,
                max_output_bytes=max_output_bytes,
            )
            logger.info("WasmSandbox initialized with %s", wasm_path)
        except Exception:
            logger.warning("Failed to initialize WasmSandbox; falling back to subprocess.", exc_info=True)
            _sandboxes[key] = None
    return _sandboxes[key]
