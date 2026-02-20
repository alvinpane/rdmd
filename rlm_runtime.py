"""
RDMD REPL Runtime — sandboxed Python execution with persistent symbols.

The codegen model emits Python code blocks that execute here.
Persistent state (entity_map, searched_sessions, etc.) survives across turns
via the shared namespace. Only whitelisted names are accessible.
"""

from __future__ import annotations

import io
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from trace_schema import repl_exec_start, repl_exec_end
from life_credits import LifeCreditsExhausted

if TYPE_CHECKING:
    from rlm_tools_bridge import ToolsBridge
    from state_model import RunState
    from trace_recorder import TraceRecorder


# Imports that generated code is NOT allowed to use
BLOCKED_MODULES = {
    "os", "subprocess", "shutil", "pathlib", "socket", "http",
    "urllib", "requests", "ftplib", "smtplib", "ctypes",
    "importlib", "pickle", "shelve", "sqlite3", "sys",
}

BLOCKED_BUILTINS = {
    "exec", "eval", "compile", "__import__", "open",
    "breakpoint", "exit", "quit",
}


def _make_safe_builtins() -> Dict[str, Any]:
    """Build a restricted __builtins__ dict."""
    import builtins
    safe = {}
    for name in dir(builtins):
        if name.startswith("_"):
            continue
        if name in BLOCKED_BUILTINS:
            continue
        safe[name] = getattr(builtins, name)
    # Keep dunder essentials
    safe["__name__"] = "__repl__"
    safe["__build_class__"] = builtins.__build_class__
    safe["None"] = None
    safe["True"] = True
    safe["False"] = False
    return safe


def _check_code_safety(code: str) -> Optional[str]:
    """
    Static safety check on generated code.

    Returns rejection reason string, or None if safe.
    """
    # Reject all import statements. The REPL namespace pre-injects safe stdlib
    # symbols (re/json/math/collections). Allowing `import` is both unnecessary
    # and brittle because __import__ is blocked.
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("import ") or s.startswith("from "):
            return "Import statements are not allowed; use pre-injected modules (re/json/math/collections)"

    for mod in BLOCKED_MODULES:
        # Check for import statements
        if f"import {mod}" in code or f"from {mod}" in code:
            return f"Blocked import: {mod}"

    for builtin in BLOCKED_BUILTINS:
        # Check for direct calls to blocked builtins
        if f"{builtin}(" in code:
            return f"Blocked builtin call: {builtin}"

    # Contract guardrails: prevent writes to read-only state properties.
    # coverage is computed from searched_sessions / total_sessions.
    if "state.coverage" in code:
        # Reject any assignment attempts (common codegen mistake).
        if "state.coverage" in code and "=" in code:
            # Narrow: only block if it's actually an assignment.
            # This is intentionally simple; false positives are acceptable for safety.
            if "state.coverage =" in code or "setattr(state, \"coverage\"" in code or "setattr(state,'coverage'" in code:
                return "Illegal assignment to read-only state.coverage; compute coverage locally instead"

    # Check for file system access patterns
    if "open(" in code and "bridge." not in code:
        return "Direct open() call not allowed; use bridge helpers"

    return None


class REPLRuntime:
    """
    Persistent sandboxed Python REPL for RDMD code execution.

    The namespace persists across exec() calls within a run.
    Bridge functions, state objects, and safe stdlib are pre-injected.
    """

    def __init__(
        self,
        bridge: "ToolsBridge",
        state: "RunState",
        recorder: "TraceRecorder",
    ):
        self.bridge = bridge
        self.state = state
        self.recorder = recorder
        self._namespace: Dict[str, Any] = {}
        self._exec_count = 0
        self._setup_namespace()

    def _setup_namespace(self):
        """Initialize the REPL namespace with safe builtins and bridge."""
        self._namespace = {
            "__builtins__": _make_safe_builtins(),
            # Bridge functions — the approved API
            "bridge": self.bridge,
            "search": self.bridge.search,
            "read": self.bridge.read,
            "find": self.bridge.find,
            "list_sessions": self.bridge.list_sessions,
            "llm_query": self.bridge.llm_query,
            "llm_batch": self.bridge.llm_batch,
            "llm_query_json": self.bridge.llm_query_json,
            "llm_batch_json": self.bridge.llm_batch_json,
            "update_entities": self.bridge.update_entities,
            # State objects — persistent across turns
            "state": self.state,
            "entity_map": self.state.entity_map,
            "searched_sessions": self.state.searched_sessions,
            "search_terms_used": self.state.search_terms_used,
            # Safe stdlib
            "re": __import__("re"),
            "json": __import__("json"),
            "math": __import__("math"),
            "collections": __import__("collections"),
            # Convenience
            "print": print,
        }

    def execute(self, code: str) -> "ExecResult":
        """
        Execute a code block in the persistent namespace.

        Returns ExecResult with stdout, stderr, exception info, and timing.
        """
        self._exec_count += 1
        step = self.recorder.current_step

        # Safety check
        rejection = _check_code_safety(code)
        if rejection:
            return ExecResult(
                stdout="",
                stderr=f"SAFETY REJECTION: {rejection}",
                exception=rejection,
                runtime_ms=0,
                success=False,
            )

        # Trace start
        self.recorder.record(repl_exec_start(
            self.state.run_id, step, self.state.current_phase, code,
        ))

        # Capture stdout/stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        captured_out = io.StringIO()
        captured_err = io.StringIO()
        sys.stdout = captured_out
        sys.stderr = captured_err

        exception_str = None
        hard_stop_exc: Optional[LifeCreditsExhausted] = None
        t0 = time.time()

        try:
            exec(code, self._namespace)
        except LifeCreditsExhausted as e:
            # Treat as a hard stop: record the REPL event, then re-raise so the
            # outer loop can terminate the run immediately.
            exception_str = f"{type(e).__name__}: {e}"
            hard_stop_exc = e
            captured_err.write(exception_str)
        except Exception as e:
            exception_str = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            captured_err.write(exception_str)
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        elapsed = int((time.time() - t0) * 1000)
        stdout = captured_out.getvalue()
        stderr = captured_err.getvalue()

        # Trace end + code artifact (even for hard-stop)
        self.recorder.record(
            repl_exec_end(
                self.state.run_id,
                step,
                self.state.current_phase,
                stdout[:5000],
                stderr[:5000],
                exception_str,
                elapsed,
            )
        )
        self.recorder.save_code(step, code)

        # Re-raise hard-stop after tracing.
        if hard_stop_exc is not None:
            raise hard_stop_exc

        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exception=exception_str,
            runtime_ms=elapsed,
            success=exception_str is None,
        )

    @property
    def exec_count(self) -> int:
        return self._exec_count

    def get_var(self, name: str) -> Any:
        """Read a variable from the namespace."""
        return self._namespace.get(name)

    def set_var(self, name: str, value: Any) -> None:
        """Inject a variable into the namespace."""
        self._namespace[name] = value


class ExecResult:
    """Result of a REPL code execution."""

    def __init__(self, stdout: str, stderr: str, exception: Optional[str],
                 runtime_ms: int, success: bool):
        self.stdout = stdout
        self.stderr = stderr
        self.exception = exception
        self.runtime_ms = runtime_ms
        self.success = success

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stdout": self.stdout[:2000],
            "stderr": self.stderr[:2000],
            "exception": self.exception,
            "runtime_ms": self.runtime_ms,
            "success": self.success,
        }
