"""The relay's local control surface: /admin, /mcp and /__bridge refuse cross-site browsers and foreign Host headers,
unknown control paths never reach a backend, and / answers API clients with a JSON pointer."""
import json

import pytest
from fastapi.testclient import TestClient

from gateway import auth, common, relay

LOCAL = ("127.0.0.1", 5)


@pytest.fixture
def cfgfile():
    common.CONFIG_FILE.write_text("relay_host: 127.0.0.1\nrelay_port: 18199\ndefault_model: x\naccounts:\n"
                                  "  - {name: kg1, user: u1}\n", encoding="utf-8")
    relay._cfg["mtime"] = 0
    yield
    common.CONFIG_FILE.unlink(missing_ok=True)
    relay._cfg["mtime"] = 0


def H(**kw):
    return [(k.replace("_", "-").encode(), v.encode()) for k, v in kw.items()]


def test_guard_rules():
    g = auth.guard_local
    assert g("POST", "/v1/chat/completions", H(host="evil.com")) is None             # model API is not guarded here
    assert g("GET", "/admin/api/state", H(host="127.0.0.1:8080")) is None
    assert g("GET", "/admin/api/state", H(host="evil.com"))[0] == 403                 # DNS rebinding
    assert g("POST", "/mcp", H(host="127.0.0.1:8080", content_type="text/plain", content_length="10"))[0] == 403
    assert g("POST", "/mcp", H(host="127.0.0.1:8080", content_type="application/json", content_length="10")) is None
    assert g("POST", "/mcp", H(host="localhost", origin="https://evil.com", content_type="application/json",
                               content_length="2"))[0] == 403                          # cross-site browser
    assert g("POST", "/mcp", H(host="localhost", origin="null", content_type="application/json"))[0] == 403
    assert g("POST", "/admin/api/x", H(host="localhost:8080", x_cllm_panel="1", content_length="5"))[0] == 403
    assert g("POST", "/admin/api/subagents/x/cancel", H(host="127.0.0.1")) is None     # bodyless, no Origin
    assert g("GET", "/admin/api/state", H(host="cllm.lan"), ["cllm.lan"]) is None


def test_cross_site_post_to_mcp_is_refused(cfgfile):
    c = TestClient(relay.app, client=LOCAL)
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    r = c.post("/mcp", content=body, headers={"Content-Type": "text/plain"})
    assert r.status_code == 403
    r = c.post("/mcp", content=body, headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
    assert r.status_code == 403
    r = c.post("/mcp", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 200 and r.json()["result"]["tools"]


def test_unknown_control_paths_never_reach_a_backend(cfgfile):
    c = TestClient(relay.app, client=LOCAL)
    for p in ("/admin", "/admin/ui/index.html", "/admin/api/backends/launch", "/admin/api/connect",
              "/admin/api/agents/sessions", "/admin/api/nope"):
        r = c.get(p)
        assert r.status_code == 404 and "no such endpoint" in r.text, p


def test_root_is_a_json_pointer_for_api_clients():
    r = TestClient(relay.app, client=LOCAL).get("/", headers={"accept": "text/html"}, follow_redirects=False)
    assert r.status_code == 200 and r.json()["openai_api"] == "/v1" and r.json()["anthropic_api"] == "/v1/messages"


def test_state_has_what_claude_cllm_reads(cfgfile):
    common.write_state({"backends": [{"account": "kg1", "model_key": "x", "ctx": 65536, "started": 0,
                                      "session_seconds": 0, "url": "http://k"}], "pending": {}})
    try:
        st = TestClient(relay.app, client=LOCAL).get("/admin/api/state").json()
        assert st["default_model"] == "x" and st["pool"][0]["model_key"] == "x" and st["pool"][0]["ctx"] == 65536
        assert any(m["key"] and "ctx" in m for m in st["models"])
    finally:
        common.write_state({"backends": [], "pending": {}})
