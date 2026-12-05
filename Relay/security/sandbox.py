"""Command execution sandbox and background process manager (Section 8.5, 9.3 & Harness Phase 8)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from Relay.utils.logging import redact_secrets
from Relay.utils.platform import is_windows, terminate_process_tree

_QUOTED_DRIVE_PATH_RE = re.compile(r'"([A-Za-z]):\\([^"]+)"')
_DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_\\])([A-Za-z]):\\([^\s\"'`|&;<>()]+)")
_REL_DOT_VENV_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s\"'=;|&(]))(\.\.?|\.venv|venv)\\([^\s\"'`|&;<>()]+)"
)
_MULTI_SEG_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s\"'=;|&(]))([A-Za-z0-9_.\-]+(?:\\[A-Za-z0-9_.\-]+){2,})(?=$|[\s\"'|&;<>()])"
)
_EXT_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s\"'=;|&(]))([A-Za-z0-9_.\-]+\\[A-Za-z0-9_.\-]+\.(?:py|exe|csv|json|txt|md|toml|yaml|yml|bat|cmd|ps1|sh))(?=$|[\s\"'|&;<>()])",
    re.IGNORECASE,
)

NON_INTERACTIVE_ENV: Dict[str, str] = {
    "CI": "1",
    "GIT_TERMINAL_PROMPT": "0",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "PIP_NO_INPUT": "1",
    "DEBIAN_FRONTEND": "noninteractive",
}


def get_sandbox_status(sandbox_mode: str = "restricted") -> Dict[str, Any]:
    """Report actual host sandbox isolation capability without implying inactive isolation."""
    plat = sys.platform
    if sandbox_mode == "none":
        return {
            "sandboxed": False,
            "mechanism": "disabled (sandbox=none)",
            "summary": "Unsandboxed (terminal.sandbox=none; permission prompts enforce gates)",
        }
    if plat.startswith("linux"):
        bwrap = shutil.which("bwrap")
        if bwrap:
            return {
                "sandboxed": True,
                "mechanism": f"bubblewrap ({bwrap})",
                "summary": f"Bubblewrap available ({bwrap}); commands isolated per process group",
            }
        return {
            "sandboxed": False,
            "mechanism": "unsandboxed host subprocesses (bwrap not found)",
            "summary": "Unsandboxed host subprocesses (bwrap unavailable; permission prompts enforce gates)",
        }
    if plat == "darwin":
        seatbelt = shutil.which("sandbox-exec")
        if seatbelt:
            return {
                "sandboxed": True,
                "mechanism": f"sandbox-exec ({seatbelt})",
                "summary": f"macOS sandbox-exec available ({seatbelt})",
            }
        return {
            "sandboxed": False,
            "mechanism": "unsandboxed host subprocesses (sandbox-exec not found)",
            "summary": "Unsandboxed host subprocesses (sandbox-exec unavailable; permission prompts enforce gates)",
        }
    return {
        "sandboxed": False,
        "mechanism": "unsandboxed host subprocesses (Win32 process-tree + env controls)",
        "summary": "Unsandboxed host subprocesses (Win32; no OS container/bwrap, permission prompts enforce gates)",
    }


def normalize_windows_paths_for_bash(command: str) -> str:
    """Convert unquoted/double-quoted Windows backslash paths to forward slashes for Git Bash."""
    if "\\" not in command:
        return command

    # Split by single-quoted segments so literal '...' strings in bash stay untouched
    parts = re.split(r"('[^']*')", command)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        seg = _QUOTED_DRIVE_PATH_RE.sub(lambda m: f'"{m.group(1)}:/' + m.group(2).replace("\\", "/") + '"', seg)
        seg = _DRIVE_PATH_RE.sub(lambda m: f"{m.group(1)}:/" + m.group(2).replace("\\", "/"), seg)
        seg = _REL_DOT_VENV_PATH_RE.sub(lambda m: f"{m.group(1)}/" + m.group(2).replace("\\", "/"), seg)
        seg = _MULTI_SEG_PATH_RE.sub(lambda m: m.group(1).replace("\\", "/"), seg)
        seg = _EXT_PATH_RE.sub(lambda m: m.group(1).replace("\\", "/"), seg)
        parts[idx] = seg
    return "".join(parts)


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int
    timed_out: bool = False
    timeout_seconds: Optional[int] = None

    @property
    def output(self) -> str:
        combined = (self.stdout + ("\n" + self.stderr if self.stderr else "")).strip()
        return redact_secrets(combined or "(no output)")


class SandboxRunner:
    """Executes commands with process tree isolation, timeouts, non-interactive stdin/env, and output limits."""

    def __init__(
        self,
        workspace_root: Path,
        timeout_seconds: int = 120,
        max_timeout_seconds: int = 600,
        max_output_bytes: int = 200_000,
    ):
        self.workspace_root = workspace_root.resolve()
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.max_timeout_seconds = max(self.timeout_seconds, int(max_timeout_seconds))
        self.max_output_bytes = max_output_bytes

    def _resolve_shell(self) -> Tuple[list[str], bool]:
        if is_windows():
            candidates = [
                Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe",
                Path(os.environ.get("LocalAppData", "")) / "Programs" / "Git" / "bin" / "bash.exe",
            ]
            for c in candidates:
                if c.is_file():
                    return [str(c), "-c"], False
            powershell = shutil.which("powershell.exe") or shutil.which("powershell")
            if powershell:
                return [powershell, "-NoProfile", "-Command"], False
            return [], True
        return ["/bin/sh", "-c"], False

    def resolve_workspace_venv(self) -> Optional[Path]:
        """Return workspace .venv/venv root if present."""
        scripts_dir = "Scripts" if is_windows() else "bin"
        for venv_name in (".venv", "venv"):
            venv_root = self.workspace_root / venv_name
            if (venv_root / scripts_dir).is_dir():
                return venv_root
        return None

    def _build_env(self) -> Dict[str, str]:
        """Assemble execution environment with workspace venv priority and non-interactive defaults."""
        env = dict(os.environ)
        for k, v in NON_INTERACTIVE_ENV.items():
            env[k] = v

        current_path = env.get("PATH", "")
        scripts_dir = "Scripts" if is_windows() else "bin"
        ws_venv = self.resolve_workspace_venv()

        prepend_dirs: List[str] = []
        if ws_venv is not None:
            env["VIRTUAL_ENV"] = str(ws_venv)
            prepend_dirs.append(str(ws_venv / scripts_dir))
        else:
            relay_bin = str(Path(sys.executable).parent)
            if relay_bin not in current_path:
                prepend_dirs.append(relay_bin)

        if prepend_dirs:
            env["PATH"] = f"{os.pathsep.join(prepend_dirs)}{os.pathsep}{current_path}"
        return env

    def _prepare_popen_args(self, command: str) -> Tuple[Any, bool, Dict[str, Any]]:
        """Build shell command, use_shell flag, and platform-safe Popen kwargs."""
        shell_prefix, use_shell = self._resolve_shell()
        effective_cmd = command
        if is_windows() and shell_prefix and Path(shell_prefix[0]).name.lower() == "bash.exe":
            effective_cmd = normalize_windows_paths_for_bash(command)
        cmd: Any = shell_prefix + [effective_cmd] if shell_prefix else effective_cmd
        kwargs: Dict[str, Any] = {
            "cwd": self.workspace_root,
            "env": self._build_env(),
            "shell": use_shell,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if not is_windows():
            # New session puts spawned shells & child processes in their own process group for clean killpg cleanup.
            kwargs["start_new_session"] = True
        return cmd, use_shell, kwargs

    def _clamp_timeout(self, requested: Optional[int]) -> int:
        if requested is None:
            return self.timeout_seconds
        return min(self.max_timeout_seconds, max(1, int(requested)))

    def _cap_text(self, text: str) -> str:
        if len(text) > self.max_output_bytes:
            return text[: self.max_output_bytes] + f"\n\n[Output truncated: exceeded {self.max_output_bytes} bytes]"
        return text

    def run(self, command: str, timeout: Optional[int] = None) -> ExecutionResult:
        """Run a command inside the workspace directory with closed stdin and tree timeout cleanup."""
        effective_timeout = self._clamp_timeout(timeout)
        cmd, _, popen_kwargs = self._prepare_popen_args(command)
        start_time = time.time()
        proc: Optional[subprocess.Popen[str]] = None

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kwargs,
            )
            stdout, stderr = proc.communicate(timeout=effective_timeout)
            duration_ms = int((time.time() - start_time) * 1000)

            return ExecutionResult(
                stdout=self._cap_text(stdout or ""),
                stderr=self._cap_text(stderr or ""),
                exit_code=int(proc.returncode or 0),
                duration_ms=duration_ms,
                timed_out=False,
                timeout_seconds=effective_timeout,
            )
        except subprocess.TimeoutExpired:
            partial_out = ""
            partial_err = ""
            if proc is not None:
                terminate_process_tree(proc.pid)
                try:
                    rem_out, rem_err = proc.communicate(timeout=2)
                    partial_out = rem_out or ""
                    partial_err = rem_err or ""
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            duration_ms = int((time.time() - start_time) * 1000)
            timeout_note = f"Command timed out after {effective_timeout}s and was killed."
            combined_err = f"{partial_err}\n{timeout_note}".strip() if partial_err else timeout_note
            return ExecutionResult(
                stdout=self._cap_text(partial_out),
                stderr=self._cap_text(combined_err),
                exit_code=124,
                duration_ms=duration_ms,
                timed_out=True,
                timeout_seconds=effective_timeout,
            )
        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            return ExecutionResult(
                stdout="",
                stderr=f"Failed to execute command: {e}",
                exit_code=1,
                duration_ms=duration_ms,
                timed_out=False,
                timeout_seconds=effective_timeout,
            )


@dataclass
class _ManagedProcess:
    proc_id: str
    command: str
    process: subprocess.Popen[str]
    max_buffer_bytes: int = 200_000
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _buffer: str = ""
    _base_offset: int = 0
    _total_chars: int = 0
    started_at: float = field(default_factory=time.time)

    def append_output(self, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            self._buffer += chunk
            self._total_chars += len(chunk)
            if len(self._buffer) > self.max_buffer_bytes:
                drop = len(self._buffer) - self.max_buffer_bytes
                self._buffer = self._buffer[drop:]
                self._base_offset += drop

    def read_since(self, since_offset: int = 0) -> Tuple[str, int, bool, Optional[int]]:
        rc = self.process.poll()
        running = rc is None
        with self._lock:
            req = max(0, int(since_offset))
            prefix = ""
            if req < self._base_offset:
                evicted = self._base_offset - req
                prefix = f"... [{evicted:,} earlier chars evicted from ring buffer] ...\n"
                rel = 0
            else:
                rel = min(len(self._buffer), req - self._base_offset)
            text = prefix + self._buffer[rel:]
            next_off = self._total_chars
        return redact_secrets(text), next_off, running, rc


class BackgroundProcessManager:
    """Manages session-scoped background processes with capped ring-buffered output."""

    def __init__(self, workspace_root: Path, max_buffer_bytes: int = 200_000):
        self.runner = SandboxRunner(workspace_root=workspace_root, max_output_bytes=max_buffer_bytes)
        self.max_buffer_bytes = max(4096, int(max_buffer_bytes))
        self._lock = threading.Lock()
        self._seq = 0
        self._procs: Dict[str, _ManagedProcess] = {}

    def start(self, command: str) -> Dict[str, Any]:
        """Launch a background command and start streaming stdout+stderr into a ring buffer."""
        cmd, _, popen_kwargs = self.runner._prepare_popen_args(command)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
        with self._lock:
            self._seq += 1
            proc_id = f"proc_{self._seq}"
            managed = _ManagedProcess(
                proc_id=proc_id,
                command=command,
                process=proc,
                max_buffer_bytes=self.max_buffer_bytes,
            )
            self._procs[proc_id] = managed

        def _reader() -> None:
            stream = proc.stdout
            if stream is None:
                return
            try:
                while True:
                    chunk = stream.read(1024)
                    if not chunk:
                        break
                    managed.append_output(chunk)
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t = threading.Thread(target=_reader, name=f"relay-bg-{proc_id}", daemon=True)
        t.start()
        return {"id": proc_id, "pid": proc.pid, "command": command}

    def read_output(self, proc_id: str, since_offset: int = 0) -> Optional[Tuple[str, int, bool, Optional[int]]]:
        with self._lock:
            managed = self._procs.get(proc_id)
        if managed is None:
            return None
        return managed.read_since(since_offset)

    def stop(self, proc_id: str) -> Optional[Tuple[int, str]]:
        with self._lock:
            managed = self._procs.get(proc_id)
        if managed is None:
            return None
        if managed.process.poll() is None:
            terminate_process_tree(managed.process.pid)
            try:
                managed.process.wait(timeout=3)
            except Exception:
                pass
        rc = managed.process.returncode
        exit_code = int(rc) if rc is not None else -1
        tail, _, _, _ = managed.read_since(max(0, managed._total_chars - 2000))
        return exit_code, tail

    def list_processes(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._procs.values())
        rows: List[Dict[str, Any]] = []
        for m in items:
            rc = m.process.poll()
            rows.append(
                {
                    "id": m.proc_id,
                    "pid": m.process.pid,
                    "command": m.command,
                    "running": rc is None,
                    "exit_code": rc,
                    "output_chars": m._total_chars,
                }
            )
        return rows

    def stop_all(self) -> int:
        """Terminate all still-running background processes in this session."""
        with self._lock:
            items = list(self._procs.values())
        stopped = 0
        for m in items:
            if m.process.poll() is None:
                terminate_process_tree(m.process.pid)
                try:
                    m.process.wait(timeout=2)
                except Exception:
                    pass
                stopped += 1
        return stopped
