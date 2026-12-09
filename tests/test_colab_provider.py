"""Colab runtime provider: session lifecycle against a fake `colab` CLI and a fake `ssh` (no network, no Google).

The fakes are real executables on PATH: `colab` keeps its sessions in a file, `ssh` runs the remote command locally
with the kernel fed on stdin, the same way OpenSSH hands it to the Colab VM."""
import os, pathlib, stat, sys, time

import pytest

from gateway import colab

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the Colab provider drives OpenSSH; POSIX only")

FAKE_COLAB = r"""#!/usr/bin/env python3
import os, pathlib, sys, time
state = pathlib.Path(os.environ["FAKE_COLAB_DIR"])
sessions = state / "sessions"
sessions.touch()
args = [a for a in sys.argv[1:] if a not in ("--auth", "adc", "oauth2")]
with open(state / "calls", "a") as f:
    f.write(" ".join(args) + "\n")
names = [l for l in sessions.read_text().splitlines() if l]
cmd = args[0]
if cmd == "new":
    while (state / "hold").exists():      # a pool that holds the request open, like a slow allocation
        time.sleep(0.05)
    if (state / "service_unavailable").exists():
        (state / "service_unavailable").unlink()
        print("Service Unavailable", file=sys.stderr); sys.exit(1)
    full = state / "full"
    if full.exists() and int(full.read_text() or 0) > 0:
        full.write_text(str(int(full.read_text()) - 1))
        print("HTTP 503 while allocating", file=sys.stderr); sys.exit(1)
    if (state / "denied").exists():
        print("not entitled to L4", file=sys.stderr); sys.exit(1)
    sessions.write_text("\n".join(names + [args[args.index("-s") + 1]]) + "\n")
elif cmd == "sessions":
    for n in names:
        print(f"[{n}] gpu-l4-s-x | Hardware: L4 | Shape: Standard | Variant: GPU")
elif cmd == "stop":
    gone = args[args.index("-s") + 1]
    sessions.write_text("".join(n + "\n" for n in names if n != gone))
"""

# Runs the remote command in a local sandbox dir instead of a Colab VM: /content maps to $FAKE_COLAB_DIR/vm.
FAKE_SSH = r"""#!/usr/bin/env bash
vm="$FAKE_COLAB_DIR/vm"
mkdir -p "$vm"
cmd="${@: -1}"
cmd="${cmd//\/content/$vm}"
# FAKE_SSH_COPY_ONLY: deliver the kernel but do not run it (a real kernel would reach the network)
[[ -n ${FAKE_SSH_COPY_ONLY:-} ]] && cmd="${cmd%% && exec*} && sleep 60"
exec bash -c "$cmd"
"""


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("colab", FAKE_COLAB), ("ssh", FAKE_SSH)):
        p = bindir / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "colab"
    state.mkdir()
    monkeypatch.setenv("FAKE_COLAB_DIR", str(state))
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(colab, "RETRY_SECONDS", 0.1)
    return state


def kernel(tmp_path, body):
    p = tmp_path / "server_kernel.py"
    p.write_text(body)
    return p


def wait_for(pred, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return False


def sessions(state):
    return [l for l in (state / "sessions").read_text().splitlines() if l] if (state / "sessions").exists() else []


def test_kernel_runs_on_the_session_and_the_session_is_released_when_it_exits(fakes, tmp_path):
    k = kernel(tmp_path, "import os, sys\nprint('cwd', os.getcwd())\nopen(sys.argv[0] + '.ran', 'w').write('ok')\n")
    rc = colab.run_session(colab.Session("cllm-colab-1", auth="adc", gpu="L4"), k.read_bytes())
    assert rc == 0
    # the rendered kernel was copied to the VM and executed there
    assert (fakes / "vm" / "cllm" / "server_kernel.py.ran").read_text() == "ok"
    calls = (fakes / "calls").read_text().splitlines()
    assert calls[0] == "new -s cllm-colab-1 --gpu L4"
    assert calls[-1] == "stop -s cllm-colab-1"
    assert sessions(fakes) == []


def test_full_l4_pool_is_retried_until_capacity_frees(fakes, tmp_path):
    (fakes / "full").write_text("2")
    rc = colab.run_session(colab.Session("cllm-colab-2"), kernel(tmp_path, "pass\n").read_bytes())
    assert rc == 0
    news = [c for c in (fakes / "calls").read_text().splitlines() if c.startswith("new")]
    assert len(news) == 3


def test_service_unavailable_is_retried(fakes, tmp_path):
    (fakes / "service_unavailable").touch()
    rc = colab.run_session(colab.Session("cllm-colab-service-unavailable"),
                           kernel(tmp_path, "pass\n").read_bytes())
    assert rc == 0
    news = [c for c in (fakes / "calls").read_text().splitlines() if c.startswith("new")]
    assert len(news) == 2


def test_a_refused_entitlement_fails_at_once(fakes, tmp_path):
    (fakes / "denied").touch()
    rc = colab.run_session(colab.Session("cllm-colab-3"), kernel(tmp_path, "pass\n").read_bytes())
    assert rc == 1
    news = [c for c in (fakes / "calls").read_text().splitlines() if c.startswith("new")]
    assert len(news) == 1


def test_detached_start_status_and_stop(fakes, tmp_path):
    k = kernel(tmp_path, "import time\ntime.sleep(60)\n")
    ok, msg, record = colab.start({"name": "colab", "provider": "colab"}, k, tmp_path / "runner.log")
    assert ok, msg
    assert record["kernel_ref"].startswith("cllm-colab-")
    assert wait_for(lambda: colab.status({"name": "colab"}, record) == "RUNNING")
    colab.stop({"name": "colab"}, record)
    assert wait_for(lambda: colab.status({"name": "colab"}, record) == "COMPLETE")
    assert sessions(fakes) == []


def test_a_runner_that_never_got_an_l4_is_queued_then_complete(fakes, tmp_path):
    (fakes / "full").write_text("1000")
    ok, _, record = colab.start({"name": "colab"}, kernel(tmp_path, "pass\n"), tmp_path / "runner.log")
    assert ok
    assert colab.status({"name": "colab"}, record) == "QUEUED"
    colab.stop({"name": "colab"}, record)
    assert wait_for(lambda: colab.status({"name": "colab"}, record) == "COMPLETE")
    assert wait_for(lambda: record["colab_pid"] not in colab._children)


def test_session_listing_is_shared_across_status_checks(fakes):
    (fakes / "sessions").write_text("cllm-colab-one\n")
    colab._session_cache.clear()
    assert colab.status({"name": "colab"}, {"kernel_ref": "cllm-colab-one", "colab_pid": 999999}) == "RUNNING"
    assert colab.status({"name": "colab"}, {"kernel_ref": "cllm-colab-two", "colab_pid": 999998}) == "COMPLETE"
    calls = (fakes / "calls").read_text().splitlines()
    assert sum(call == "sessions" for call in calls) == 1


def test_runner_uses_the_source_snapshot_taken_before_capacity_wait(fakes, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_COPY_ONLY", "1")
    (fakes / "hold").touch()
    source = kernel(tmp_path, "ORIGINAL = True\n")
    ok, _, record = colab.start({"name": "colab"}, source, tmp_path / "runner.log")
    assert ok
    assert wait_for(lambda: (fakes / "calls").exists() and "new " in (fakes / "calls").read_text())
    source.write_text("REPLACED = True\n")
    (fakes / "hold").unlink()
    delivered = fakes / "vm" / "cllm" / "server_kernel.py"
    assert wait_for(delivered.exists)
    assert delivered.read_text() == "ORIGINAL = True\n"
    colab.stop({"name": "colab"}, record)


def test_stop_only_touches_its_own_session(fakes, tmp_path):
    (fakes / "sessions").write_text("opencode-qwen-0ef5b29e328e\n")
    k = kernel(tmp_path, "import time\ntime.sleep(60)\n")
    ok, _, record = colab.start({"name": "colab"}, k, tmp_path / "runner.log")
    assert wait_for(lambda: colab.status({"name": "colab"}, record) == "RUNNING")
    colab.stop({"name": "colab"}, record)
    assert wait_for(lambda: sessions(fakes) == ["opencode-qwen-0ef5b29e328e"])
    assert "--all" not in (fakes / "calls").read_text()


def test_stopping_a_launch_that_never_got_a_session_names_no_session(fakes):
    """A failed launch has no session name; `colab stop -s ""` could resolve to whatever session is live."""
    (fakes / "sessions").write_text("opencode-qwen-0ef5b29e328e\n")
    colab.stop({"name": "colab"}, {"account": "colab", "failed": True})
    assert colab.status({"name": "colab"}, {"account": "colab"}) == "COMPLETE"
    assert sessions(fakes) == ["opencode-qwen-0ef5b29e328e"]
    assert not (fakes / "calls").exists() or "stop" not in (fakes / "calls").read_text()


def test_orchestrator_launches_and_stops_a_colab_account(fakes, tmp_path, monkeypatch):
    """The provider boundary end to end: a `provider: colab` account gets the shared kernel rendered for /content,
    its launch record names the Colab session, and `cllm down` releases exactly that session."""
    from gateway import common, orchestrator as orch
    monkeypatch.setenv("FAKE_SSH_COPY_ONLY", "1")
    common.CONFIG_FILE.write_text(
        "accounts:\n  - {name: colab, provider: colab, auth: adc}\n"
        "default_model: qwen4-35b-a3b-cyber\nsession_seconds: 3600\n"
        "ntfy_server: http://127.0.0.1:9\n", encoding="utf-8")       # closed port: rendezvous fails fast, offline
    common.write_state({"backends": [], "pending": {}})
    pending = orch.launch(account="colab", wait=False, log=lambda *a: None)
    assert pending["kernel_ref"].startswith("cllm-colab-") and pending["colab_pid"]
    delivered = fakes / "vm" / "cllm" / "server_kernel.py"
    assert wait_for(delivered.exists)
    assert wait_for(lambda: sessions(fakes) == [pending["kernel_ref"]])
    src = delivered.read_text()
    assert '"workdir": "/content/cllm"' in src and "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF" in src
    assert orch.kernel_status(common.load_config(), pending) == "RUNNING"
    orch.stop("colab", log=lambda *a: None)
    assert wait_for(lambda: sessions(fakes) == [])
    assert common.read_state()["pending"] == {}
