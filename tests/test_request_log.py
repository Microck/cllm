"""logs/requests.jsonl: which tool sent a request (from headers only), and size-based rotation."""
from starlette.requests import Request

from gateway import relay


def req_with(headers):
    return Request({"type": "http", "method": "POST", "path": "/v1/chat/completions",
                    "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})


def test_client_kind_from_user_agent():
    assert relay._client_kind(req_with({"user-agent": "claude-cli/2.1.322 (external, cli)"})) == "Claude Code"
    assert relay._client_kind(req_with({"user-agent": "opencode/2.2.0"})) == "opencode"
    assert relay._client_kind(req_with({"user-agent": "antigravity/1.5.4"})) == "Antigravity"
    assert relay._client_kind(req_with({"user-agent": "gemini-cli/0.12.0"})) == "Gemini CLI"
    assert relay._client_kind(req_with({"user-agent": "codex/0.48.0"})) == "Codex"
    assert relay._client_kind(req_with({"user-agent": "python-requests/2.32.3"})) == "API"
    assert relay._client_kind(None) is None


def test_rotation_keeps_three_old_logs(tmp_path, monkeypatch):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setattr(relay, "REQ_LOG", log)
    assert relay._rotate_req_log(max_bytes=10) is False                     # no log yet
    for i in range(5):
        log.write_text(f"{i}" * 20, encoding="utf-8")
        assert relay._rotate_req_log(max_bytes=10, keep=3) is True
    assert not log.exists()
    assert [(tmp_path / f"requests.jsonl.{i}").read_text(encoding="utf-8")[0] for i in (1, 2, 3)] == ["4", "3", "2"]
    assert not (tmp_path / "requests.jsonl.4").exists()
    log.write_text("small", encoding="utf-8")
    assert relay._rotate_req_log(max_bytes=10) is False and log.exists()
