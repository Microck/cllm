"""`cllm connect` setup and undo write configs safely: comments kept, other entries kept, undo restores the exact file."""
import json, os

import pytest

from gateway import connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name in ("opencode", "agy", "gemini", "codex") else None)
    monkeypatch.setattr(connect, "_mcp_stdio", lambda: {"command": "/py", "args": ["-m", "gateway.mcp_server"], "cwd": "/cllm", "env": {}})
    return tmp_path


def test_opencode_provider_and_mcp_keep_comments_and_undo(home):
    cfg = home / ".config" / "opencode" / "opencode.jsonc"
    cfg.parent.mkdir(parents=True)
    original = '{\n  // my theme\n  "theme": "dark",\n  "provider": {\n    "other": {"name": "x"}\n  }\n}\n'
    cfg.write_text(original, encoding="utf-8")
    connect.setup("opencode", "models", "http://127.0.0.1:8080")
    connect.setup("opencode", "mcp", "http://127.0.0.1:8080")
    text = cfg.read_text(encoding="utf-8")
    data = json.loads(connect._strip_jsonc(text))
    assert "// my theme" in text and data["theme"] == "dark"
    assert set(data["provider"]) == {"other", "cllm"} and data["provider"]["cllm"]["options"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert data["mcp"]["cllm"]["url"] == "http://127.0.0.1:8080/mcp"
    rows = {r["id"]: r for r in connect.detect()}
    assert [o["state"] for o in rows["opencode"]["options"]] == ["on", "on"]
    connect.undo("opencode", "mcp")
    connect.undo("opencode", "models")
    assert cfg.read_text(encoding="utf-8") == original


def test_opencode_limit_follows_the_default_models_context(home, monkeypatch):
    """OpenCode compacts against the provider's context limit: with Colab's 96K default model, a hard-coded 256K
    limit would let a transcript outgrow the server window instead of compacting."""
    monkeypatch.setattr(connect, "_default_ctx", lambda: 98304)
    connect.setup("opencode", "models", "http://127.0.0.1:8080")
    cfg = home / ".config" / "opencode" / "opencode.jsonc"
    data = json.loads(connect._strip_jsonc(cfg.read_text(encoding="utf-8")))
    assert data["provider"]["cllm"]["models"]["cllm"]["limit"]["context"] == 98304


def test_antigravity_mcp_merges_and_undo_restores(home):
    p = home / ".gemini" / "antigravity-cli" / "mcp.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")
    before = p.read_text(encoding="utf-8")
    connect.setup("agy", "mcp")
    servers = json.loads(p.read_text(encoding="utf-8"))["mcpServers"]
    assert set(servers) == {"other", "cllm"} and servers["cllm"]["command"] == "/py"
    with pytest.raises(connect.SetupError):
        connect.setup("agy", "models")
    connect.undo("agy", "mcp")
    assert p.read_text(encoding="utf-8") == before


def test_gemini_settings_created_then_removed_on_undo(home):
    p = home / ".gemini" / "settings.json"
    connect.setup("gemini", "mcp", "http://127.0.0.1:9090")
    assert json.loads(p.read_text(encoding="utf-8"))["mcpServers"]["cllm"] == {"httpUrl": "http://127.0.0.1:9090/mcp"}
    connect.undo("gemini", "mcp")
    assert not p.exists()


def test_codex_appends_provider_profile_and_mcp(home):
    p = home / ".codex" / "config.toml"
    p.parent.mkdir(parents=True)
    p.write_text('model = "o4-mini"\n', encoding="utf-8")
    connect.setup("codex", "models", "http://127.0.0.1:8080")
    connect.setup("codex", "mcp")
    t = p.read_text(encoding="utf-8")
    assert t.startswith('model = "o4-mini"') and "[model_providers.cllm]" in t and "[profiles.cllm]" in t and "[mcp_servers.cllm]" in t
    assert 'base_url = "http://127.0.0.1:8080/v1"' in t
    connect.undo("codex", "mcp"); connect.undo("codex", "models")
    assert p.read_text(encoding="utf-8") == 'model = "o4-mini"\n'


def test_broken_json_is_refused_not_overwritten(home):
    p = home / ".gemini" / "settings.json"
    p.parent.mkdir(parents=True)
    p.write_text("{ not json", encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.setup("gemini", "mcp")
    assert p.read_text(encoding="utf-8") == "{ not json"


def test_claude_launcher_undo_leaves_a_foreign_launcher_alone(home):
    b = home / ".local" / "bin"
    b.mkdir(parents=True)
    dst = connect._launcher(b)
    if os.name == "nt":
        dst.write_text("@echo off\r\nsomething-else.exe %*\r\n", encoding="utf-8")   # a launcher someone else wrote
    else:
        other = home / "my-launcher"
        other.write_text("#!/bin/sh\n", encoding="utf-8")
        os.symlink(other, dst)
    assert connect._ours(dst) is False
    before = dst.read_text(encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.undo("claude-code", "models")
    assert dst.exists() and dst.read_text(encoding="utf-8") == before


def test_setup_twice_changes_nothing_the_second_time(home):
    cfg = home / ".config" / "opencode" / "opencode.jsonc"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('{\n  "provider": {}\n}\n', encoding="utf-8")
    connect.setup("opencode", "models"); connect.setup("opencode", "mcp")
    once = cfg.read_text(encoding="utf-8")
    assert "already" in connect.setup("opencode", "models") and "already" in connect.setup("opencode", "mcp")
    assert cfg.read_text(encoding="utf-8") == once
    for tool in ("agy", "gemini"):
        connect.setup(tool, "mcp")
        assert "already" in connect.setup(tool, "mcp")
    p = home / ".codex" / "config.toml"
    connect.setup("codex", "models"); connect.setup("codex", "mcp")
    t = p.read_text(encoding="utf-8")
    assert "already" in connect.setup("codex", "models") and "already" in connect.setup("codex", "mcp") and p.read_text(encoding="utf-8") == t


def test_two_changes_in_one_millisecond_undo_back_to_the_original(home, monkeypatch):
    p = home / ".codex" / "config.toml"
    p.parent.mkdir(parents=True)
    p.write_text('model = "o4-mini"\n', encoding="utf-8")
    monkeypatch.setattr(connect.time, "time", lambda: 1_700_000_000.0)
    connect.setup("codex", "models", "http://127.0.0.1:8080")
    connect.setup("codex", "mcp")
    connect.undo("codex", "mcp"); connect.undo("codex", "models")
    assert p.read_text(encoding="utf-8") == 'model = "o4-mini"\n'


def test_qwen_code_provider_selected_and_undo_restores_both_files(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name == "qwen" else None)
    monkeypatch.setattr(connect, "_default_ctx", lambda: 262144)
    s = home / ".qwen" / "settings.json"
    env = home / ".qwen" / ".env"
    s.parent.mkdir(parents=True)
    original = json.dumps({"theme": "dark", "modelProviders": {"openai": [{"id": "mine", "baseUrl": "https://x/v1"}]},
                           "security": {"auth": {"selectedType": "qwen-oauth"}}})
    s.write_text(original, encoding="utf-8")
    env.write_text("OTHER=1\n", encoding="utf-8")
    msg = connect.setup("qwen-code", "models", "http://127.0.0.1:8080")
    assert "selected" in msg
    data = json.loads(s.read_text(encoding="utf-8"))
    ids = [e["id"] for e in data["modelProviders"]["openai"]]
    assert ids == ["mine", "cllm"] and data["theme"] == "dark"
    cllm = data["modelProviders"]["openai"][1]
    assert cllm["baseUrl"] == "http://127.0.0.1:8080/v1" and cllm["envKey"] == "CLLM_API_KEY"
    assert cllm["generationConfig"]["contextWindowSize"] == 262144
    assert data["security"]["auth"]["selectedType"] == "openai" and data["model"]["name"] == "cllm"
    assert "CLLM_API_KEY=" in env.read_text(encoding="utf-8") and "OTHER=1" in env.read_text(encoding="utf-8")
    rows = {r["id"]: r for r in connect.detect()}
    assert rows["qwen-code"]["options"][0]["state"] == "on"
    assert "already" in connect.setup("qwen-code", "models")
    connect.undo("qwen-code", "models")
    assert s.read_text(encoding="utf-8") == original and env.read_text(encoding="utf-8") == "OTHER=1\n"


def test_qwen_code_not_installed_is_refused(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: None)
    with pytest.raises(connect.SetupError):
        connect.setup("qwen-code", "models")


def test_aider_config_written_and_undo_restores_original(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name == "aider" else None)
    cfg = home / ".aider.conf.yml"
    original = "# keep my comment\ndark-mode: true\nmodel: gpt-4o\n"
    cfg.write_text(original, encoding="utf-8")
    msg = connect.setup("aider", "models", "http://127.0.0.1:8080")
    assert "Configured" in msg
    text = cfg.read_text(encoding="utf-8")
    assert "# keep my comment" in text and "dark-mode: true" in text
    assert 'openai-api-base: "http://127.0.0.1:8080/v1"' in text
    assert 'openai-api-key: "sk-cllm-local"' in text
    assert 'model: "openai/cllm"' in text
    rows = {r["id"]: r for r in connect.detect()}
    assert rows["aider"]["options"][0]["state"] == "on"
    assert "already" in connect.setup("aider", "models")
    connect.undo("aider", "models")
    assert cfg.read_text(encoding="utf-8") == original


def test_aider_not_installed_is_refused(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: None)
    with pytest.raises(connect.SetupError):
        connect.setup("aider", "models")


def test_detect_then_setup_claude_launcher_and_opencode(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(connect, "_version", lambda b: "1.0")
    which = {"claude": "/x/claude", "opencode": "/x/opencode"}
    monkeypatch.setattr(connect.common, "which", lambda b: which.get(b))
    rows = {r["id"]: {o["what"]: o for o in r["options"]} for r in connect.detect()}
    assert rows["claude-code"]["models"]["can_setup"] and rows["claude-code"]["models"]["state"] == "off"
    assert rows["opencode"]["models"]["can_setup"] and rows["codex"]["models"]["state"] == "missing"
    msg = connect.setup("claude-code")
    assert connect._ours(connect._launcher(tmp_path / ".local" / "bin")) and "Installed" in msg
    connect.setup("opencode")
    cfg = tmp_path / ".config" / "opencode" / "opencode.jsonc"
    assert cfg.exists() and '"cllm"' in cfg.read_text(encoding="utf-8")
    assert "already" in connect.setup("opencode")
    cfg.write_text('{"provider": {"other": {}', encoding="utf-8")                         # a file it cannot parse
    with pytest.raises(connect.SetupError, match="not valid JSON"):
        connect.setup("opencode")
    assert cfg.read_text(encoding="utf-8") == '{"provider": {"other": {}'              # never rewrites a user's file
    with pytest.raises(connect.SetupError, match="--mcp"):
        connect.setup("cursor")


def test_cli_connect_lists_sets_up_and_undoes(home, capsys):
    from gateway import cli
    cli.main(["connect"])
    out = capsys.readouterr().out
    assert "opencode" in out and "claude-code" in out and "not installed" in out
    cli.main(["connect", "gemini", "--mcp"])
    assert "Added cllm to" in capsys.readouterr().out and (home / ".gemini" / "settings.json").exists()
    cli.main(["connect", "gemini", "--mcp", "--undo"])
    capsys.readouterr()
    assert not (home / ".gemini" / "settings.json").exists()
    with pytest.raises(SystemExit) as e:
        cli.main(["connect", "gemini"])                                                  # models: MCP-only tool
    assert e.value.code == 1 and "--mcp" in capsys.readouterr().out
