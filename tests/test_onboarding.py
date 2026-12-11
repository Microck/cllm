"""First run without any GPU account never dead-ends: cllm writes a starter config, `cllm up` and the relay point at
`cllm init` / `cllm account add` instead of failing with a traceback or waiting, and a fresh config has the local
fallback off."""
import pathlib, sys

import pytest
import yaml
from fastapi.testclient import TestClient

from gateway import cli, common, relay, rendezvous, setup

LOCAL = ("127.0.0.1", 50000)
ROOT = pathlib.Path(__file__).resolve().parent.parent


def _no_creds(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    for v in ("KAGGLE_CONFIG_DIR", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(v, raising=False)


def test_starter_config_without_credentials(tmp_path, monkeypatch):
    _no_creds(monkeypatch, tmp_path)
    root = tmp_path / "root"
    out = []
    assert setup.ensure_config(root, log=out.append, allow_empty=True) is True
    c = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    assert c["accounts"] == [] and rendezvous._real(c["rendezvous_secret"]) and c["gateway_api_key"].startswith("sk-cllm-")
    assert "cllm init" in out[0]
    assert (root / "models.yaml").exists()


def test_bare_cllm_prints_help(capsys):
    cli.main([])
    out = capsys.readouterr().out
    assert "usage: cllm" in out and "connect" in out


def test_up_without_accounts_points_at_init_not_a_traceback(tmp_path, monkeypatch, capsys):
    _no_creds(monkeypatch, tmp_path)
    root = tmp_path / "root"; root.mkdir()
    monkeypatch.setattr(common, "ROOT", root)
    monkeypatch.setattr(common, "CONFIG_FILE", root / "config.yaml")
    from gateway import orchestrator
    monkeypatch.setattr(orchestrator, "launch", lambda **kw: (_ for _ in ()).throw(AssertionError("launched")))
    monkeypatch.setattr(sys, "argv", ["cllm", "up"])
    with pytest.raises(SystemExit) as e:
        cli.main(["up"])
    assert e.value.code == 1 and "cllm init" in capsys.readouterr().out


def test_detect_account_reads_utf16_access_token(tmp_path, monkeypatch):
    import subprocess, types
    _no_creds(monkeypatch, tmp_path)
    home = tmp_path / "empty-home"
    tok_file = home / ".kaggle" / "access_token"
    tok_file.parent.mkdir(parents=True)
    tok_file.write_text("KGAT_" + "ab12" * 8 + "\n", encoding="utf-16")
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **kw: types.SimpleNamespace(stdout="CLLM_USER=alice\n", stderr="", returncode=0))
    got = setup.detect_account(tmp_path / "root")
    assert got == {"name": "kg1", "user": "alice", "access_token": str(tok_file)}


def test_local_fallback_is_off_in_a_fresh_config():
    cfg = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    assert cfg["local_fallback"]["enabled"] is False


def test_old_template_config_gets_local_fallback_turned_off(tmp_path):
    old = ("default_model: x\n"
           "# Last-resort fallback: your existing local llama-server (abliterated models/serve.sh).\n"
           "# If every Kaggle backend is down, the relay falls back here so you are never fully offline.\n"
           "local_fallback:\n  enabled: true\n  url: http://127.0.0.1:8081\n  api_key: sk-local\n")
    p = tmp_path / "config.yaml"
    p.write_text(old, encoding="utf-8")
    assert setup.migrate_local_fallback(p) is True
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert cfg["local_fallback"] == {"enabled": False, "url": "http://127.0.0.1:8081", "api_key": "sk-local"}
    assert setup.migrate_local_fallback(p) is False                    # once only


def test_a_deliberately_enabled_fallback_is_left_alone(tmp_path):
    mine = "local_fallback:\n  enabled: true   # my own llama-server\n  url: http://127.0.0.1:8081\n"
    p = tmp_path / "config.yaml"
    p.write_text(mine, encoding="utf-8")
    assert setup.migrate_local_fallback(p) is False and p.read_text(encoding="utf-8") == mine


def test_no_account_fails_fast_instead_of_waiting(monkeypatch):
    monkeypatch.setattr(relay, "cfg", lambda: {"accounts": [], "local_fallback": {"enabled": False}, "relay_port": 8080,
                                                "autoscale": {"enabled": True}})
    monkeypatch.setattr(relay, "_admit", lambda *a, **k: ([], None))
    import time
    t0 = time.time()
    r = TestClient(relay.app, client=LOCAL).post("/v1/chat/completions", json={"model": "cllm", "messages": [{"role": "user", "content": "hi"}]})
    assert time.time() - t0 < 10
    assert r.status_code == 503 and r.json()["error"]["type"] == "no_account" and "cllm init" in r.json()["error"]["message"]
