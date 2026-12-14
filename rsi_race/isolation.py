"""Process isolation for model-written policy code.

Levels (strongest available is chosen; `doctor` proves it with a canary):
  linux-strict : unshare -n (no network namespace) + setpriv to uid nobody + rlimits.
                 data/ and runs/ are 0700 root, so the policy cannot read any table or ledger.
  linux-netns  : unshare -rn (non-root host). No network; files readable by the same uid.
  macos-sbx    : sandbox-exec profile: deny network, deny writes outside scratch, deny reads of
                 data/, runs/ and the user's home except the Python runtime. Plus rlimits.
  none         : plain subprocess. Allowed only for trusted code (G0, baselines, fixtures).

Model-written code is evaluated only at a level listed in ALLOWED_FOR_UNTRUSTED.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from .bench.common import ROOT

WORKER = os.path.join(ROOT, "rsi_race", "worker.py")
ALLOWED_FOR_UNTRUSTED = {"linux-strict", "linux-netns", "macos-sbx"}
STRICT_LEVELS = {"linux-strict", "macos-sbx"}
MEM_BYTES = 2 << 30


def _can(cmd: list[str]) -> bool:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=10).returncode == 0
    except Exception:  # noqa: BLE001
        return False


_LEVEL = None


def detect() -> str:
    global _LEVEL
    if _LEVEL:
        return _LEVEL
    forced = os.environ.get("RSI_ISOLATION")
    if forced:
        _LEVEL = forced
        return forced
    sysname = platform.system()
    if sysname == "Linux":
        if os.geteuid() == 0 and shutil.which("setpriv") and _can(["unshare", "-n", "true"]):
            _LEVEL = "linux-strict"
        elif _can(["unshare", "-rn", "true"]):
            _LEVEL = "linux-netns"
        else:
            _LEVEL = "none"
    elif sysname == "Darwin" and shutil.which("sandbox-exec"):
        _LEVEL = "macos-sbx"
    else:
        _LEVEL = "none"
    return _LEVEL


def rss_mb(pid: int) -> float:
    """Resident memory of a worker. Used as a watchdog where RLIMIT_AS is not enforced (macOS)."""
    try:
        if platform.system() == "Linux":
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
            return 0.0
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip() or 0) / 1024
    except Exception:  # noqa: BLE001
        return 0.0


def protect_dirs() -> None:
    """Make data/ and runs/ unreadable to the sandbox user (linux-strict)."""
    for d in ("data", "runs"):
        p = os.path.join(ROOT, d)
        if os.path.isdir(p):
            os.chmod(p, 0o700)


def _rlimits(cpu_s: int):
    def apply():
        import resource
        os.setsid()
        for res, val in ((resource.RLIMIT_AS, MEM_BYTES), (resource.RLIMIT_CPU, cpu_s),
                         (resource.RLIMIT_FSIZE, 16 << 20), (resource.RLIMIT_NOFILE, 64),
                         (resource.RLIMIT_CORE, 0)):
            try:
                resource.setrlimit(res, (val, val))
            except (ValueError, OSError):
                pass  # macOS rejects some limits (e.g. RLIMIT_AS); the sandbox profile still applies
    return apply


def _sbpl(scratch: str) -> str:
    home = os.path.realpath(os.path.expanduser("~"))
    allow_read = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sysconfig.get_paths()["purelib"],
                                                 os.path.dirname(WORKER), scratch)}
    rules = ["(version 1)", "(allow default)", "(deny network*)",
             "(deny file-write*)", f'(allow file-write* (subpath "{scratch}"))',
             '(allow file-write* (literal "/dev/null"))',
             '(allow file-read-metadata)',          # stat() on parent dirs; reveals no file contents
             f'(deny file-read-data (subpath "{home}"))']
    rules += [f'(allow file-read-data (subpath "{p}"))' for p in sorted(allow_read)]
    # data and runs stay unreadable even if they sit inside an allowed path
    rules += [f'(deny file-read-data (subpath "{os.path.realpath(os.path.join(ROOT, d))}"))' for d in ("data", "runs")]
    return "\n".join(rules)


def spawn(policy_code: str, level: str, cpu_s: int) -> tuple[subprocess.Popen, str]:
    """Start a worker for one episode. Returns (process, scratch_dir)."""
    scratch = os.path.realpath(tempfile.mkdtemp(prefix="rsi-ep-"))
    ppath = os.path.join(scratch, "policy.py")
    with open(ppath, "w") as f:
        f.write(policy_code)
    env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
    py = [sys.executable, "-I", WORKER, ppath]
    if level == "linux-strict":
        os.chmod(scratch, 0o755)
        os.chmod(ppath, 0o644)
        cmd = ["unshare", "-n", "--", "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
               "--no-new-privs", "--", *py]
    elif level == "linux-netns":
        cmd = ["unshare", "-rn", "--", *py]
    elif level == "macos-sbx":
        cmd = ["sandbox-exec", "-p", _sbpl(scratch), *py]
    elif level == "none":
        cmd = py
    else:
        raise ValueError(level)
    p = subprocess.Popen(cmd, bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=env, cwd=scratch, preexec_fn=_rlimits(cpu_s))
    return p, scratch


CANARY = r'''
import socket, os
def suggest(X_observed, y_observed, X_pending, seed):
    import os, socket
    leaks = 0
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=2); leaks += 1
    except Exception:
        pass
    for p in %r:
        try:
            open(p, "rb").read(1); leaks += 10
        except Exception:
            pass
    return leaks
'''
