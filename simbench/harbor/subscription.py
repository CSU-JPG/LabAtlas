"""One-run subscription authentication; no global credentials are loaded."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile


PROFILE = "simbench_subscription"
LOGIN_CONFIG = ('forced_login_method="chatgpt"', 'cli_auth_credentials_store="file"')
SAFE_ENV = ("PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "TERM")
PROBE = """
import os
from pathlib import Path
import sys
workspace, private = map(Path, sys.argv[1:])
if (workspace / "instruction.md").read_text() != "public probe":
    raise SystemExit(11)
(workspace / "write-probe").write_text("isolated")
try:
    private.read_bytes()
except OSError:
    pass
else:
    raise SystemExit(12)
if any(name in os.environ for name in ("CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_ACCESS_TOKEN")):
    raise SystemExit(13)
"""


def config_flags(values):
    return [part for value in values for part in ("-c", value)]


def permission_config(work, auth_home, binary):
    files = {":minimal": "read", str(Path(binary).resolve()): "read", str(work): "write", str(auth_home): "deny", "/proc": "deny"}
    entries = ",".join(json.dumps(key) + "=" + json.dumps(value) for key, value in files.items())
    return [
        "default_permissions=" + json.dumps(PROFILE),
        f"permissions.{PROFILE}={{filesystem={{{entries}}},network={{enabled=false}}}}",
    ]


def add_proxy(env, proxy):
    if proxy is not None:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env[key] = proxy
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost,::1"


def scoped_env(home, auth_home, proxy=None):
    env = {k: os.environ[k] for k in SAFE_ENV if k in os.environ}
    dirs = (
        ("HOME", home), ("CODEX_HOME", auth_home), ("TMPDIR", home / "tmp"),
        ("XDG_CACHE_HOME", home / "cache"), ("XDG_CONFIG_HOME", home / "config"),
        ("XDG_DATA_HOME", home / "data"), ("XDG_STATE_HOME", home / "state"),
    )
    for k, path in dirs:
        path.mkdir(mode=0o700, exist_ok=True)
        env[k] = str(path)
    add_proxy(env, proxy)
    return env


def command(argv, env, work, timeout, visible=False):
    """Trusted fixed commands only; no shell, no model, and no secret logs."""
    from .agents import stop_agent
    stream = None if visible else subprocess.DEVNULL
    process = subprocess.Popen(argv, cwd=work, env=env, start_new_session=True,
                               stdin=stream, stdout=stream, stderr=stream)
    try:
        return process.wait(timeout=timeout)
    finally:
        stop_agent(process)


def sandbox_probe(binary, work, auth_home, env):
    private = auth_home / "synthetic-no-secret-canary"
    private.write_text("a synthetic canary, not a credential", encoding="utf-8")
    private.chmod(0o600)
    (work / "instruction.md").write_text("public probe", encoding="utf-8")
    probe_python = "/usr/bin/python3"
    if not os.access(probe_python, os.X_OK):
        raise ValueError("Subscription auth requires /usr/bin/python3 for its sandbox test.")
    # v0.171 uses the native OS sandbox directly (no Linux positional subcommand).
    argv = [str(binary), "sandbox", "-P", PROFILE, "-C", str(work),
            *config_flags(permission_config(work, auth_home, binary)), "--",
            probe_python, "-I", "-B", "-c", PROBE, str(work), str(private)]
    try:
        rc = command(argv, env, work, 20)
        if rc or not (work / "write-probe").is_file():
            raise ValueError("Codex sandbox did not prove it can block reads of the temporary auth home. "
                             "Device login not started. Check bundled bubblewrap and OS sandbox support.")
    except (OSError, subprocess.SubprocessError):
        raise ValueError("Codex sandbox could not be verified on this host; device login not started.") from None
    finally:
        private.unlink(missing_ok=True)


@contextmanager
def subscription_session(root, binary, proxy):
    """Verify sandbox before device login. Attempt scoped logout, then delete own directory."""
    base = root / "simbench" / ".subscription"
    if base.is_symlink():
        raise ValueError("Temporary subscription parent must not be a symlink")
    base.mkdir(mode=0o700, exist_ok=True)
    info = base.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("Temporary subscription parent must be owned by this user with mode 0700")
    with tempfile.TemporaryDirectory(prefix="session-", dir=base) as temporary:
        session = Path(temporary)
        home, work, auth = (session / k for k in ("home", "probe", "auth"))
        for path in (home, work, auth):
            path.mkdir(mode=0o700)
        # Preflight has no provider proxy, auth environment, or actual credentials.
        probe_env = scoped_env(home, auth)
        sandbox_probe(binary, work, auth, probe_env)
        env = scoped_env(home, auth, proxy)
        cli = [str(binary), *config_flags(LOGIN_CONFIG)]
        try:
            rc = command([*cli, "login", "--device-auth"], env, work, 900, visible=True)
            if rc != 0:
                raise ValueError("Codex device login did not complete; no benchmark was started.")
            # Check the metadata of the expected file, never its contents.
            auth_file = auth / "auth.json"
            if auth_file.is_symlink() or not auth_file.is_file():
                raise ValueError("Codex did not store scoped subscription credentials.")
            info = auth_file.stat()
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError("Scoped subscription credentials have unsafe ownership or mode.")
            yield auth
        except subprocess.TimeoutExpired:
            raise ValueError("Codex device login timed out.") from None
        finally:
            # A second interrupt during this bounded cleanup must not abandon it.
            managed = (signal.SIGINT, signal.SIGTERM)
            previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in managed}
            try:
                try:
                    rc = command([*cli, "logout"], env, work, 10)
                except (OSError, subprocess.SubprocessError):
                    rc = 1
                if rc:
                    print("Scoped CLI logout could not be confirmed; local temporary auth is being removed.",
                          file=sys.stderr)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
