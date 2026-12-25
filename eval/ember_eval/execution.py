"""Run model-generated programs against the problems' tests.

WARNING: this executes untrusted, model-written code. Run it only inside a disposable sandbox
(a Kaggle session or a throwaway container), never on a personal machine. The limits below
reduce accidents (runaway loops, memory blow-ups, huge files); they are not a security boundary.

Each sample becomes one program, `test_prefix + prompt + completion + test_suffix`, written to a
fresh temporary directory and run as `python -I -B prog.py` in its own process group with:
  * a wall-clock timeout (the whole process group is SIGKILLed when it expires);
  * on Linux, resource.setrlimit: address space, CPU seconds, file size, no core dumps;
  * on Linux, no network if `unshare -rn` works in this environment (detected and recorded);
  * a minimal environment (no inherited secrets such as tokens) and HOME/TMPDIR in the temp dir.

Status per sample: passed (exit 0), failed (AssertionError), error (any other non-zero exit,
e.g. SyntaxError/NameError), timeout.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

IS_LINUX = sys.platform.startswith("linux")
SANDBOX_ENV = "EMBER_EVAL_SANDBOX"


def require_sandbox() -> None:
    if os.environ.get(SANDBOX_ENV) != "1":
        raise SystemExit(
            f"refusing to execute model-generated code: set {SANDBOX_ENV}=1, and only inside a "
            "disposable sandbox (Kaggle session / container), never on a personal machine")


def program(problem: dict, completion: str) -> str:
    return problem["test_prefix"] + problem["prompt"] + completion + problem["test_suffix"]


def _limits(memory_mb: int, cpu_s: int):
    def apply():
        import resource
        mem = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_DATA, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def detect_network_isolation() -> list[str]:
    """The command prefix that removes network access, or [] if none works here."""
    if not IS_LINUX or shutil.which("unshare") is None:
        return []
    probe = ("import socket\ns=socket.socket()\ns.settimeout(3)\n"
             "try:\n s.connect(('1.1.1.1',80)); print('net')\nexcept OSError: print('nonet')\n")
    for prefix in (["unshare", "-rn"], ["unshare", "-n"]):
        try:
            p = subprocess.run(prefix + [sys.executable, "-I", "-c", probe], capture_output=True,
                               text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if p.returncode == 0 and p.stdout.strip() == "nonet":
            return prefix
    return []


class Executor:
    def __init__(self, timeout_s: float = 20.0, memory_mb: int = 4096, workers: int | None = None):
        require_sandbox()
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.workers = workers or os.cpu_count() or 1
        self.net_prefix = detect_network_isolation()

    def describe(self) -> dict:
        return {
            "timeout_s": self.timeout_s,
            "memory_limit_mb": self.memory_mb if IS_LINUX else None,
            "cpu_limit_s": int(self.timeout_s) + 1 if IS_LINUX else None,
            "rlimits": IS_LINUX,
            "network_isolation": " ".join(self.net_prefix) if self.net_prefix else "none",
            "workers": self.workers,
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
        }

    def run_one(self, code: str) -> dict:
        d = tempfile.mkdtemp(prefix="ember-exec-")
        try:
            path = os.path.join(d, "prog.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": d, "TMPDIR": d,
                   "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
                   "OMP_NUM_THREADS": "1", "LANG": "C.UTF-8"}
            cmd = self.net_prefix + [sys.executable, "-I", "-B", path]
            kw = {}
            if IS_LINUX:
                kw["preexec_fn"] = _limits(self.memory_mb, int(self.timeout_s) + 1)
            p = subprocess.Popen(cmd, cwd=d, env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 start_new_session=True, **kw)
            try:
                _, err = p.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, AttributeError):
                    p.kill()
                p.communicate()
                return {"status": "timeout", "detail": f"> {self.timeout_s}s"}
            err = err.decode("utf-8", "replace")
            if p.returncode == 0:
                return {"status": "passed"}
            last = [l for l in err.strip().splitlines() if l.strip()]
            detail = last[-1][:300] if last else f"exit {p.returncode}"
            if p.returncode < 0:
                detail = f"signal {-p.returncode}: {detail}"
            status = "failed" if "AssertionError" in detail else "error"
            return {"status": status, "detail": detail}
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def run_many(self, codes: list[str]) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self.run_one, codes))
