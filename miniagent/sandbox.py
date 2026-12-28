"""sandbox.py — run Python code in a separate subprocess.

This is process isolation, not a security sandbox. The code runs with
full Python: it can read files the user can read, reach the network,
and install packages. What it does get:
- A minimal environment (no API keys, no HOME, no SSH)
- A temp directory as cwd
- A timeout, capped at MAX_TIMEOUT (killed if it hangs)

If the code hangs, crashes, or calls os._exit(), only the subprocess
dies — the agent keeps running. Errors and timeouts come back as strings.
"""

import contextlib
import os
import subprocess
import sys
import tempfile

from .tool import tool

MAX_TIMEOUT = 60  # seconds; caps any timeout the model requests



def _minimal_env() -> dict:
    """Build a minimal environment for the subprocess.

    Keeps only what Python needs to run: PATH (for the interpreter),
    PYTHONPATH (empty), and a few locale vars. Drops everything else:
    API keys, HOME, SSH, cloud credentials, etc.
    """
    env = {}
    # Keep PATH so the subprocess can find system binaries if it needs them
    # (e.g., for subprocess calls within the code itself).
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    # Keep locale for text handling
    for key in ("LANG", "LC_ALL", "LC_CTYPE"):
        if key in os.environ:
            env[key] = os.environ[key]
    # Explicitly drop sensitive vars
    for key in ("HOME", "USER", "SSH_AUTH_SOCK", "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                "AZURE_STORAGE_CONNECTION_STRING", "GITHUB_TOKEN",
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "API_KEY", "SECRET_KEY", "TOKEN",
                "DB_PASSWORD", "DATABASE_URL", "REDIS_URL"):
        env.pop(key, None)
    # No HOME — the subprocess can't read ~/.ssh, ~/.aws, ~/.config
    env["HOME"] = os.environ.get("_SANDBOX_HOME", tempfile.gettempdir())
    # No PYTHONPATH — the code does not inherit the project's import path
    env["PYTHONPATH"] = ""
    return env


@tool
def run_python(code: str, timeout: int = 10) -> str:
    """Run Python code in a separate subprocess and return its output.

    The code runs in a separate process with a minimal environment
    (no API keys, no HOME) and a temp directory as its working directory.
    This is process isolation, not a security sandbox: the code has full
    access to Python, can pip install packages, can reach the network,
    and can read any file the user can read. The timeout is capped at
    MAX_TIMEOUT seconds.

    stdout and stderr are captured and returned. If the code raises an
    exception, exits non-zero, or times out, the error is returned as a
    string (not raised).

    Args:
        code (str): The Python code to execute.
        timeout (int): Max seconds to wait before killing the subprocess.
    """
    try:
        timeout = max(1, min(int(timeout), MAX_TIMEOUT))
    except (TypeError, ValueError):
        timeout = 10
    # Create a temp dir for the subprocess to use as its working directory
    sandbox_dir = tempfile.mkdtemp(prefix="miniagent_sandbox_")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=timeout,
            cwd=sandbox_dir,
            env=_minimal_env(),
        )
    except subprocess.TimeoutExpired:
        return f"[timeout] code did not finish within {timeout}s"
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"
    finally:
        # Clean up the temp dir
        import shutil
        with contextlib.suppress(Exception):
            shutil.rmtree(sandbox_dir, ignore_errors=True)

    parts = [f"[exit {proc.returncode}]"]
    if proc.stdout:
        parts.append(proc.stdout.rstrip())
    if proc.stderr:
        parts.append(proc.stderr.rstrip())
    return "\n".join(parts)
