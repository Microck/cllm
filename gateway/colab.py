"""Colab runtime provider: one named Colab session (one L4) per launch, driven through the `colab` CLI.

Kaggle runs a pushed kernel on its own; Colab has no push. A Colab runtime lives only while a client holds it, so
each launch starts a small detached runner (`python -m gateway.colab`) that:
  1. allocates the session (`colab new -s NAME --gpu L4`), retrying only while the L4 pool is full,
  2. opens one SSH connection through `colab ssh --proxy-mode --rm`, copies the SAME rendered kernel kllm pushes to
     Kaggle into /content/kllm and runs it; from then on the kernel announces itself over rendezvous and opens its
     tunnel exactly like on Kaggle, so the relay, supervisor, rotation and idle stop need no Colab-specific code,
  3. always stops its own session when the kernel exits, the connection drops, or it is told to stop.
Capacity policy stays in the scheduler: a runner waiting for an L4 shows as QUEUED, and the planner cancels or keeps
it like a queued Kaggle kernel.

Account entry: `{name: colab, provider: colab}`; optional `auth: adc|oauth2` (the colab CLI's own sign-in) and
`gpu: L4`. POSIX only: the runner needs OpenSSH and signals.
"""
import argparse, dataclasses, os, pathlib, re, secrets, shlex, shutil, signal, subprocess, sys, tempfile, time

ALLOCATE_TIMEOUT = 360        # one `colab new` attempt; a full pool can hold the request this long
RETRY_SECONDS = 30            # between allocation attempts while the pool is full
# Only these mean "no L4 free right now" (HTTP 502/503/504 while allocating, an explicit refusal, a timeout).
# Anything else (sign-in, entitlement) fails at once: retrying cannot fix it.
CAPACITY_ERROR = re.compile(r"while allocating|Allocation refused|timed out", re.I)
WORKDIR = "/content/kllm"     # what the kernel uses instead of /kaggle/working

_children = {}                # pid -> Popen for runners this process started (reaped by status())


@dataclasses.dataclass
class Session:
    name: str
    auth: str = "oauth2"
    gpu: str = "L4"
    colab_bin: str = "colab"

    def cli(self, *args):
        return [self.colab_bin, "--auth", self.auth, *args]


def session_for(acct, name):
    return Session(name, auth=acct.get("auth") or "oauth2", gpu=acct.get("gpu") or "L4",
                   colab_bin=acct.get("colab_bin") or shutil.which("colab") or "colab")


# ---- the runner (its own process) ----------------------------------------------------------
class _Stop(Exception):
    pass


def _raise_stop(signum, frame):
    raise _Stop()


def _allocate(session):
    """0 when the session holds a GPU, 1 on a non-capacity failure. Retries a full pool forever (see module doc)."""
    attempt = 0
    while True:
        attempt += 1
        print(f"allocating a Colab {session.gpu} for {session.name} (attempt {attempt})", flush=True)
        try:
            r = subprocess.run(session.cli("new", "-s", session.name, "--gpu", session.gpu),
                               capture_output=True, text=True, timeout=ALLOCATE_TIMEOUT)
            out, rc = (r.stdout or "") + (r.stderr or ""), r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "allocation timed out", 124
        print(out.strip(), flush=True)
        if rc == 0:
            return 0
        if rc != 124 and not CAPACITY_ERROR.search(out):
            return 1
        time.sleep(RETRY_SECONDS)


def _ssh_argv(session, keydir):
    key = str(keydir / "key")
    proxy = shlex.join(session.cli("ssh", "--proxy-mode", "--gpu", session.gpu, "--rm", "-s", session.name, "-i", key))
    # The kernel arrives on stdin: one connection both delivers it and keeps the runtime alive (Colab releases a
    # --rm session when this connection ends, so nothing outlives kllm by accident).
    remote = f"mkdir -p {WORKDIR} && cat > {WORKDIR}/server_kernel.py && exec python3 -u {WORKDIR}/server_kernel.py"
    return ["ssh", "-T", "-F", "/dev/null", "-i", key, "-o", "IdentitiesOnly=yes",
            "-o", f"ProxyCommand={proxy}",
            "-o", f"UserKnownHostsFile={keydir / 'known_hosts'}", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=600", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            f"root@{session.name}", remote]


def run_session(session, kernel_source):
    """Allocate, run the kernel over SSH until it exits, and release the session in every case. Returns the exit code."""
    keydir = pathlib.Path(tempfile.mkdtemp(prefix="kllm-colab-"))
    ssh = None
    old = {s: signal.signal(s, _raise_stop) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(keydir / "key")], check=True)
        if _allocate(session):
            return 1
        ssh = subprocess.Popen(_ssh_argv(session, keydir), stdin=subprocess.PIPE)
        ssh.stdin.write(kernel_source)
        ssh.stdin.close()
        return ssh.wait()
    except _Stop:
        return 143
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        if ssh is not None and ssh.poll() is None:
            ssh.terminate()
            try:
                ssh.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ssh.kill()
        _stop_session(session)
        shutil.rmtree(keydir, ignore_errors=True)


def _stop_session(session):
    try:
        subprocess.run(session.cli("stop", "-s", session.name), capture_output=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired):
        pass


# ---- provider interface (called by the orchestrator / supervisor) --------------------------
def start(acct, kernel_path, log_path):
    """Start a detached runner for one launch. Returns (ok, message, fields for the launch record)."""
    session = session_for(acct, f"kllm-{acct['name']}-{secrets.token_hex(4)}")
    if not shutil.which(session.colab_bin):
        return False, "colab CLI not found: install google-colab-cli and sign in (`colab new` once)", {}
    pathlib.Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        p = subprocess.Popen([sys.executable, "-m", "gateway.colab", "--session", session.name,
                              "--auth", session.auth, "--gpu", session.gpu, "--colab-bin", session.colab_bin,
                              str(kernel_path)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             cwd=str(pathlib.Path(__file__).resolve().parent.parent), start_new_session=True)
    _children[p.pid] = p
    return True, f"Colab runner {p.pid} started for session {session.name}", \
        {"kernel_ref": session.name, "colab_pid": p.pid}


def _runner_alive(record):
    pid = record.get("colab_pid")
    if not pid:
        return False
    if pid in _children:
        return _children[pid].poll() is None
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # after a restart the pid may belong to something else: only trust it if it is our runner
    cmdline = pathlib.Path(f"/proc/{pid}/cmdline")
    return not cmdline.exists() or record.get("kernel_ref", "").encode() in cmdline.read_bytes()


def _sessions(session):
    """Names of this account's live Colab sessions, None when the CLI could not answer."""
    try:
        r = subprocess.run(session.cli("sessions"), capture_output=True, text=True, timeout=40)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return set(re.findall(r"^\[([^\]]+)\]", r.stdout, re.M))


def status(acct, record):
    """Kaggle-compatible status: RUNNING (session up) | QUEUED (runner still waiting for an L4) | COMPLETE | UNKNOWN."""
    if not record.get("kernel_ref"):
        return "COMPLETE"                     # the launch failed before it named a session
    session = session_for(acct, record["kernel_ref"])
    live = _sessions(session)
    if live is None:
        return "UNKNOWN"
    if session.name in live:
        return "RUNNING"
    return "QUEUED" if _runner_alive(record) else "COMPLETE"


def stop(acct, record):
    """Stop the runner (which releases its session) and the session itself, in case the runner is already gone.
    Only this launch's named session is touched: other Colab sessions on the account keep running."""
    if not record.get("kernel_ref"):
        # never `colab stop -s ""`: the CLI may resolve an empty name to whatever session is live
        return "no Colab session to stop"
    if _runner_alive(record):
        try:
            os.kill(record["colab_pid"], signal.SIGTERM)
        except OSError:
            pass
    _stop_session(session_for(acct, record["kernel_ref"]))
    return f"stopped Colab session {record.get('kernel_ref')}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m gateway.colab", description="kllm Colab session runner")
    ap.add_argument("--session", required=True)
    ap.add_argument("--auth", default="oauth2")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--colab-bin", default="colab")
    ap.add_argument("kernel")
    a = ap.parse_args(argv)
    # read now: the build dir can be re-rendered while this runner still waits for an L4
    source = pathlib.Path(a.kernel).read_bytes()
    return run_session(Session(a.session, a.auth, a.gpu, a.colab_bin), source)


if __name__ == "__main__":
    sys.exit(main())
