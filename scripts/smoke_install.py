"""Clean-room smoke test of a built cllm package, the way a user gets it.

    python scripts/smoke_install.py dist/cllm_gateway-X.Y.Z-py3-none-any.whl

Creates a fresh virtual environment with no access to globally installed packages, installs the wheel into it, and
then runs what a user runs: imports every module (catches undeclared dependencies), starts `cllm serve`, checks the
relay's first-request behaviour, and exercises connect, update, stop and uninstall --dry-run. Exits non-zero on the
first failure. Used by CI on Linux, macOS and Windows before every release.
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, time, urllib.error, urllib.request

PORT = 18765
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def main(wheel):
    real_token = os.environ.get("CLLM_SMOKE_KAGGLE_TOKEN", "").strip()
    base = pathlib.Path(tempfile.mkdtemp(prefix="cllm-smoke-"))
    venv, home, root = base / "venv", base / "home", base / "cllm"
    home.mkdir()
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    bindir = venv / ("Scripts" if os.name == "nt" else "bin")
    py = bindir / ("python.exe" if os.name == "nt" else "python")
    cllm = bindir / ("cllm.exe" if os.name == "nt" else "cllm")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KAGGLE_", "CLLM_", "PYTHON"))}
    env.update(HOME=str(home), USERPROFILE=str(home), CLLM_ROOT=str(root), CLLM_NO_UPDATE_CHECK="1",
               PYTHONIOENCODING="utf-8", PATH=str(bindir) + os.pathsep + env.get("PATH", ""))

    def run_cmd(cmd, **kw):
        kw.setdefault("env", env)
        kw.setdefault("capture_output", True)
        kw.setdefault("text", True)
        kw.setdefault("encoding", "utf-8")
        kw.setdefault("errors", "replace")
        return subprocess.run(cmd, **kw)

    print("install:", flush=True)
    r = run_cmd([str(py), "-m", "pip", "install", "-q", str(wheel)])
    check("pip install the wheel", r.returncode == 0, r.stderr[-500:])
    if r.returncode:
        return finish(base)
    dists = run_cmd([str(py), "-m", "pip", "list", "--format=json"]).stdout
    names = {d["name"].lower() for d in json.loads(dists or "[]")}
    check("no obsolete 'typing' backport pulled in", "typing" not in names)

    print("imports:", flush=True)
    code = ("import importlib, pkgutil, gateway, sys\n"
            "bad = []\n"
            "for m in pkgutil.walk_packages(gateway.__path__, 'gateway.'):\n"
            "    try: importlib.import_module(m.name)\n"
            "    except Exception as e: bad.append(f'{m.name}: {type(e).__name__}: {e}')\n"
            "print('\\n'.join(bad)); sys.exit(1 if bad else 0)\n")
    r = run_cmd([str(py), "-c", code], cwd=str(base))
    check("every gateway module imports in a clean environment", r.returncode == 0, (r.stdout + r.stderr)[-800:])

    print("kaggle:", flush=True)
    IMPORT_ERR = ("ModuleNotFoundError", "ImportError", "SyntaxError")
    fake = "KGAT_" + "0" * 32
    kenv = {**env, "KAGGLE_API_TOKEN": fake, "KAGGLE_USERNAME": "smoke", "KAGGLE_KEY": "0" * 32}
    r = run_cmd([str(py), "-c", "from kaggle.api.kaggle_api_extended import KaggleApi"], env=kenv, cwd=str(base), timeout=120)
    check("the kaggle library imports (all its dependencies are installed)",
          r.returncode == 0 and not any(e in r.stderr for e in IMPORT_ERR), r.stderr[-500:])
    kcli = bindir / ("kaggle.exe" if os.name == "nt" else "kaggle")
    r = run_cmd([str(kcli), "--version"], env=kenv, cwd=str(base), timeout=120)
    check("the kaggle command runs", not any(e in (r.stdout + r.stderr) for e in IMPORT_ERR), (r.stdout + r.stderr)[-500:])
    # cllm's own credential check, with tokens Kaggle will reject: it must say "rejected/did not accept", never crash
    probe_root = base / "probe-root"
    for label, cred in (
        ("KGAT token", fake),
        ("kaggle.json", json.dumps({"username": "nobody_fake_xyz_999", "key": "0" * 32})),
    ):
        code = ("import os, pathlib, sys\n"
                "root = pathlib.Path(os.environ['CLLM_ROOT']); root.mkdir(parents=True, exist_ok=True)\n"
                "(root / 'config.yaml').write_text('accounts: []\\n', encoding='utf-8')\n"
                "from gateway import accounts\n"
                "try:\n"
                "    accounts.add_account(os.environ['PROBE_CRED'], name='kgsmoke')\n"
                "    print('ACCEPTED')\n"
                "except accounts.AccountError as e:\n"
                "    print('MSG:', e)\n")
        r = run_cmd([str(py), "-c", code], env={**env, "CLLM_ROOT": str(probe_root), "PROBE_CRED": cred},
                    cwd=str(base), timeout=180)
        msg = r.stdout.strip()
        check(f"credential check runs and rejects a fake {label} cleanly",
              msg.startswith("MSG:") and "could not run its Kaggle check" not in msg and "Traceback" not in msg
              and r.returncode == 0, (msg + r.stderr)[-500:])

    print("first run:", flush=True)
    r = run_cmd([str(cllm), "account", "list"], cwd=str(base), timeout=120)
    cfg = root / "config.yaml"
    check("first command writes a starter config without credentials", r.returncode == 0 and cfg.exists(), r.stderr[-400:])
    if not cfg.exists():
        return finish(base)
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("relay_port: 8080", f"relay_port: {PORT}"), encoding="utf-8")
    # what `cllm account add` does after Kaggle accepts a token: append the first account to this exact starter config
    code = ("import os, pathlib, yaml\nfrom gateway import yamledit\n"
            "p = pathlib.Path(os.environ['CLLM_ROOT']) / 'config.yaml'\n"
            "t = yamledit.append_account(p.read_text(encoding='utf-8'), {'name': 'kg1', 'user': 'smoke'})\n"
            "assert [a['name'] for a in yaml.safe_load(t)['accounts']] == ['kg1']\nprint('OK')\n")
    r = run_cmd([str(py), "-c", code], cwd=str(base), timeout=60)
    check("the first account can be added to the starter config", r.stdout.strip() == "OK", r.stderr[-500:])

    print("serve:", flush=True)
    log = open(base / "serve.log", "wb")
    proc = subprocess.Popen([str(cllm), "serve"], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(base),
                            stdin=subprocess.DEVNULL)
    up = False
    for _ in range(90):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/__relay/health", timeout=2).read(); up = True; break
        except Exception:
            time.sleep(1)
    log.flush()
    check("cllm serve starts and answers", up, (base / "serve.log").read_text(encoding="utf-8", errors="replace")[-1500:])
    if up:
        try:
            root_doc = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=5).read())
            check("/ answers with a JSON pointer to the APIs", root_doc.get("openai_api") == "/v1", str(root_doc))
        except Exception as e:
            check("/ answers with a JSON pointer to the APIs", False, str(e))
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "cllm", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            urllib.request.urlopen(req, timeout=30); body, status = "", 200
        except urllib.error.HTTPError as e:
            body, status = e.read().decode("utf-8", errors="replace"), e.code
        except Exception as e:
            body, status = str(e), 0
        check("chat with no account fails fast with a pointer to `cllm init`",
              status == 503 and "no_account" in body and time.time() - t0 < 15, f"{status} {body[:200]}")
        try:
            st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/admin/api/state", timeout=10).read())
            check("state endpoint answers (claude-cllm reads it)", "pool" in st and "models" in st)
        except Exception as e:
            check("state endpoint answers (claude-cllm reads it)", False, str(e))
        if real_token:
            r = run_cmd([str(cllm), "account", "add", real_token], cwd=str(base), timeout=180)
            check("real token adds the first account with `cllm account add`", r.returncode == 0 and "added kg1" in r.stdout,
                  (r.stdout + r.stderr)[-500:])
            r = run_cmd([str(cllm), "account", "list"], cwd=str(base), timeout=60)
            check("real account appears in `cllm account list`", r.returncode == 0 and "kg1" in r.stdout,
                  (r.stdout + r.stderr)[-500:])

    print("commands:", flush=True)
    r = run_cmd([str(cllm), "update", "--check"], env={**env, "CLLM_NO_UPDATE_CHECK": "0"}, cwd=str(base), timeout=60)
    check("cllm update --check runs", r.returncode in (0, 1) and "Traceback" not in r.stderr, r.stderr[-400:])
    r = run_cmd([str(cllm), "uninstall", "--dry-run"], cwd=str(base), timeout=60)
    check("cllm uninstall --dry-run lists the plan", r.returncode == 0 and "Uninstall the cllm-gateway package" in r.stdout,
          (r.stdout + r.stderr)[-400:])
    r = run_cmd([str(cllm), "connect"], cwd=str(base), timeout=120)
    check("cllm connect lists the tools", r.returncode == 0 and "claude-code" in r.stdout, (r.stdout + r.stderr)[-400:])
    if up:
        r = run_cmd([str(cllm), "stop"], cwd=str(base), timeout=60)
        gone = proc.wait(timeout=30) is not None if r.returncode == 0 else False
        check("cllm stop ends the relay", gone, r.stdout + r.stderr)
    if proc.poll() is None:
        proc.kill()
    log.close()
    return finish(base)


def finish(base):
    shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'SMOKE PASSED' if not FAILS else 'SMOKE FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1]).resolve()))
