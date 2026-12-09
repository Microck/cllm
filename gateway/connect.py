"""Connect page: point every harness and app at cllm, from the control panel.

Each tool has up to two options:
  models  the tool's model provider points at the relay, so it runs on the Kaggle pool
  mcp     the tool gets cllm's MCP server, so it can start and steer cllm agents (spawn_harness_subagent and friends)

GET  /admin/api/connect                      -> {"tools": [...]} (detected, cached for 30 s)
POST /admin/api/connect/{tool}/setup {what}  -> writes the config (a timestamped backup first)
POST /admin/api/connect/{tool}/undo  {what}  -> restores the backup, or removes what setup added

Setup never loses what the user already has: JSON files are merged key by key, JSONC and TOML get a block inserted
next to their own content, and every write keeps `<file>.cllm-bak-<time>` so Undo puts the file back exactly.
"""
import json, os, pathlib, re, shutil, subprocess, time, sys
import yaml
from . import common, yamledit

_CACHE = {"at": 0, "rows": None}
BAK = ".cllm-bak-"


def _home():
    return pathlib.Path.home()


def _version(binary):
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=8)
        line = (out.stdout or out.stderr).strip().splitlines()
        return line[0][:80] if line else None
    except Exception:
        return None


class SetupError(Exception):
    pass


# ---- backups -----------------------------------------------------------------------------------------------------
def _backup(p):
    """Copy p aside before a write. A file that did not exist gets a '.new' marker, so Undo deletes it."""
    p = pathlib.Path(p)
    ms = int(time.time() * 1000)
    taken = {x.name for x in p.parent.glob(p.name + BAK + "*")} if p.parent.exists() else set()
    while p.name + f"{BAK}{ms}" in taken or p.name + f"{BAK}{ms}.new" in taken:
        ms += 1                                  # two writes in one millisecond must not share a backup
    stamp = f"{BAK}{ms}"
    if p.exists():
        shutil.copy2(p, p.with_name(p.name + stamp))
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_name(p.name + stamp + ".new").write_text("", encoding="utf-8")


def _undo_file(p):
    p = pathlib.Path(p)
    baks = sorted(p.parent.glob(p.name + BAK + "*"))
    if not baks:
        raise SetupError(f"No cllm backup of {p} to restore.")
    last = baks[-1]
    if last.name.endswith(".new"):
        if p.exists():
            p.unlink()
        last.unlink()
        return f"Removed {p}, which cllm had created."
    shutil.copy2(last, p)
    last.unlink()
    return f"Restored {p} from before cllm changed it."


def _has_backup(p):
    p = pathlib.Path(p)
    return p.parent.exists() and any(p.parent.glob(p.name + BAK + "*"))


# ---- formats -------------------------------------------------------------------------------------------------------
def _strip_jsonc(text):
    """JSONC -> JSON: drop // and /* */ comments outside strings, then trailing commas."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1]); i += 2; continue
            if c == '"':
                in_str = False
            i += 1; continue
        if c == '"':
            in_str = True; out.append(c); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i); i = n if j < 0 else j; continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2); i = n if j < 0 else j + 2; continue
        out.append(c); i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _load_json(p, jsonc=False):
    p = pathlib.Path(p)
    if not p.exists():
        return {}
    raw = p.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return {}
    try:
        return json.loads(_strip_jsonc(raw) if jsonc else raw)
    except ValueError as e:
        raise SetupError(f"{p} is not valid JSON ({e}). Fix it, or add the block by hand.")


def _write_json(p, data):
    p = pathlib.Path(p)
    _backup(p)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _insert_jsonc(p, key, value):
    """Add "key": value at the top level of a JSONC file, or inside an existing object of that name, keeping every
    comment. Validated after the write; a bad result is rolled back."""
    p = pathlib.Path(p)
    text = p.read_text(encoding="utf-8", errors="replace")
    _backup(p)
    m = re.search(r'"' + re.escape(key[0]) + r'"\s*:\s*\{', text)
    if len(key) == 2 and m:                          # merge inside the existing object
        body = json.dumps(value, indent=2).replace("\n", "\n    ")
        new = text[:m.end()] + f'\n    "{key[1]}": {body},' + text[m.end():]
    else:
        obj = {key[1]: value} if len(key) == 2 else value
        body = json.dumps(obj, indent=2).replace("\n", "\n  ")
        first = text.find("{")
        if first < 0:
            raise SetupError(f"{p} has no top-level object.")
        new = text[:first + 1] + f'\n  "{key[0]}": {body},' + text[first + 1:]
    try:
        json.loads(_strip_jsonc(new))
    except ValueError as e:
        _undo_file(p)
        raise SetupError(f"Could not merge into {p} safely ({e}). Add the block by hand.")
    p.write_text(new, encoding="utf-8")


def _append_text(p, block):
    p = pathlib.Path(p)
    _backup(p)
    cur = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    p.write_text(cur.rstrip("\n") + ("\n\n" if cur.strip() else "") + block.strip("\n") + "\n", encoding="utf-8")


def _toml_str(s):
    return json.dumps(str(s))                        # a TOML basic string accepts JSON string escapes


# ---- what cllm writes ----------------------------------------------------------------------------------------------
def _mcp_stdio():
    """cllm's MCP server as a stdio command (works with no relay key, same entry the IDE snippet uses)."""
    from .mcp_server import get_mcp_config_snippet
    return get_mcp_config_snippet()["mcpServers"]["cllm-spawner"]


def _opencode_provider(relay):
    # One provider whatever the runtime (Colab or Kaggle) and however opencode itself is launched: the relay hides
    # where the GPU is. The limit is the default model's window so opencode compacts before the server overflows.
    return {"npm": "@ai-sdk/openai-compatible", "name": "cllm (cloud GPU)",
            "options": {"baseURL": f"{relay}/v1", "apiKey": "sk-cllm-local", "timeout": 1800000},
            "models": {"cllm": {"name": "cllm (whatever the pool serves)", "tool_call": True, "reasoning": True,
                                "limit": {"context": _default_ctx(), "output": 32768}}}}


QWEN_KEY_ENV = "CLLM_API_KEY"       # Qwen Code reads a provider's key from this variable (set in ~/.qwen/.env)


def _default_ctx():
    """Context window of the default model, for clients that need one up front (falls back to 128K)."""
    try:
        key = common.load_config().get("default_model")
        m = common.resolve_model(key) if key else {}
        return int(m.get("ctx") or 131072)
    except Exception:
        return 131072


def _qwen_provider(relay):
    return {"id": "cllm", "name": "cllm (Kaggle GPU)", "description": "whatever cllm's pool serves; starts a GPU on demand",
            "envKey": QWEN_KEY_ENV, "baseUrl": f"{relay}/v1",
            # cold starts take 8 to 10 min and the relay holds the request meanwhile: wait for it
            "generationConfig": {"timeout": 1800000, "streamIdleTimeoutMs": 1800000, "maxRetries": 1,
                                 "contextWindowSize": _default_ctx()}}


def _qwen_has_cllm(settings):
    return any(isinstance(e, dict) and e.get("id") == "cllm"
               for e in ((settings.get("modelProviders") or {}).get("openai") or []))


def _aider_has_cllm(cfg):
    return (isinstance(cfg, dict)
            and cfg.get("model") == "openai/cllm"
            and str(cfg.get("openai-api-base") or "").rstrip("/").endswith("/v1"))


def _load_yaml_map(p):
    p = pathlib.Path(p)
    if not p.exists():
        return {}
    raw = p.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return {}
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise SetupError(f"{p} is not valid YAML ({e}). Fix it, or add the settings by hand.")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SetupError(f"{p} must contain a YAML mapping at the top level.")
    return data


def _update_yaml_keys(p, updates):
    """Set top-level scalar keys in a YAML file while preserving comments and other keys, with backup."""
    p = pathlib.Path(p)
    have = _load_yaml_map(p)
    raw = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    lines = raw.splitlines()
    for k, v in updates.items():
        rendered = f"{k}: {yamledit.scalar(v)}"
        pat = re.compile(rf"^{re.escape(k)}\s*:")
        hit = next((i for i, ln in enumerate(lines) if pat.match(ln)), None)
        if hit is not None:
            m = re.search(r"(\s+#.*)$", lines[hit])
            has_quoted_hash = bool(re.search(r"""["'][^"']*#""", lines[hit]))
            comment = m.group(1) if m and not has_quoted_hash else ""
            lines[hit] = rendered + comment
        else:
            lines.append(rendered)
    new_text = "\n".join(lines).lstrip("\n") + "\n"
    try:
        parsed = yaml.safe_load(new_text) or {}
    except yaml.YAMLError as e:
        raise SetupError(f"Could not update {p} safely ({e}). Add the settings by hand.")
    expected = {**have, **updates}
    if not isinstance(parsed, dict) or parsed != expected:
        raise SetupError(f"Could not update {p} safely. Add the settings by hand.")
    _backup(p)
    p.write_text(new_text, encoding="utf-8")


# ---- per tool -------------------------------------------------------------------------------------------------------
def _paths():
    h = _home()
    return {"claude_json": h / ".claude.json", "agy_mcp": h / ".gemini" / "antigravity-cli" / "mcp.json",
            "gemini": h / ".gemini" / "settings.json", "codex": h / ".codex" / "config.toml",
            "cursor": h / ".cursor" / "mcp.json", "bin": h / ".local" / "bin",
            "qwen": h / ".qwen" / "settings.json", "qwen_env": h / ".qwen" / ".env",
            "aider": h / ".aider.conf.yml"}


def _opencode_config():
    for name in ("opencode.jsonc", "opencode.json"):
        p = _home() / ".config" / "opencode" / name
        if p.exists():
            return p
    return None


_MARK = "rem cllm-launcher"


def _launcher(bin_dir):
    """Where the panel installs claude-cllm: a symlink on POSIX, a .cmd shim on Windows (symlinks need admin there)."""
    return bin_dir / ("claude-cllm.cmd" if os.name == "nt" else "claude-cllm")


def _install_launcher(dst):
    if os.name == "nt":
        lines = ["@echo off", f"{_MARK} {common.PKG_ROOT}",
                 f'set "PYTHONPATH={common.PKG_ROOT};%PYTHONPATH%"',
                 f'"{sys.executable}" -m gateway.claude_launcher %*']
        dst.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    else:
        os.symlink(common.PKG_ROOT / "bin" / "claude-cllm", dst)


def _ours(link):
    """True only for a claude-cllm launcher this install's panel created (symlink to bin/claude-cllm, or our .cmd shim)."""
    try:
        if link.is_symlink():
            return pathlib.Path(os.readlink(link)).resolve() == (common.PKG_ROOT / "bin" / "claude-cllm").resolve()
        if os.name == "nt" and link.suffix == ".cmd" and link.is_file():
            return f"{_MARK} {common.PKG_ROOT}" in link.read_text(encoding="utf-8", errors="replace")
        return False
    except OSError:
        return False


def _cllm_key(d):
    return any(str(k).lower().startswith("cllm") for k in (d or {}))


def _opt(what, label, state, detail, can_setup=False, can_undo=False):
    return {"what": what, "label": label, "state": state, "detail": detail, "can_setup": can_setup, "can_undo": can_undo}


def detect(force=False):
    if not force and _CACHE["rows"] is not None and time.time() - _CACHE["at"] < 30:
        return _CACHE["rows"]
    P, rows = _paths(), []

    claude = common.which("claude")
    launcher = common.which("claude-cllm")
    cj = {}
    try:
        cj = _load_json(P["claude_json"])
    except SetupError:
        pass
    mcp_on = _cllm_key(cj.get("mcpServers"))
    rows.append({"id": "claude-code", "name": "Claude Code", "installed": bool(claude), "version": _version(claude) if claude else None,
                 "command": "claude-cllm", "options": [
                     _opt("models", "Run on cllm's models", "on" if launcher else "off" if claude else "missing",
                          f"claude-cllm launcher at {launcher}" if launcher else "installs the claude-cllm launcher in ~/.local/bin",
                          can_setup=bool(claude) and not launcher, can_undo=_ours(_launcher(P["bin"]))),
                     _opt("mcp", "cllm tools over MCP", "on" if mcp_on else "off" if claude else "missing",
                          "cllm is in your Claude Code MCP servers" if mcp_on else "adds cllm with `claude mcp add --scope user`",
                          can_setup=bool(claude) and not mcp_on, can_undo=bool(claude) and "cllm" in (cj.get("mcpServers") or {}))]})

    oc = common.which("opencode")
    cfgp = _opencode_config()
    occ = {}
    if cfgp:
        try:
            occ = _load_json(cfgp, jsonc=True)
        except SetupError:
            occ = {}
    prov_on = "cllm" in (occ.get("provider") or {})
    ocmcp_on = _cllm_key(occ.get("mcp"))
    rows.append({"id": "opencode", "name": "opencode", "installed": bool(oc), "version": _version(oc) if oc else None,
                 "command": "opencode -m cllm/cllm", "options": [
                     _opt("models", "Run on cllm's models", "on" if prov_on else "off" if oc else "missing",
                          f"cllm provider in {cfgp}" if prov_on else f"adds the cllm provider to {cfgp or '~/.config/opencode/opencode.jsonc'}",
                          can_setup=bool(oc) and not prov_on, can_undo=bool(cfgp) and _has_backup(cfgp)),
                     _opt("mcp", "cllm tools over MCP", "on" if ocmcp_on else "off" if oc else "missing",
                          "cllm is in opencode's mcp servers" if ocmcp_on else "adds cllm as a remote MCP server",
                          can_setup=bool(oc) and not ocmcp_on, can_undo=bool(cfgp) and _has_backup(cfgp))]})

    agy = common.which("agy")
    am = {}
    try:
        am = _load_json(P["agy_mcp"]).get("mcpServers") or {}
    except SetupError:
        pass
    rows.append({"id": "agy", "name": "Antigravity", "installed": bool(agy), "version": _version(agy) if agy else None,
                 "command": "agy", "options": [
                     _opt("models", "Run on cllm's models", "unsupported", "Antigravity runs Google sign-in models. cllm joins it as tools over MCP."),
                     _opt("mcp", "cllm tools over MCP", "on" if _cllm_key(am) else "off" if agy else "missing",
                          f"cllm is in {P['agy_mcp']}" if _cllm_key(am) else f"adds cllm to {P['agy_mcp']}",
                          can_setup=bool(agy) and not _cllm_key(am), can_undo=_has_backup(P["agy_mcp"]))]})

    gem = common.which("gemini")
    gver = _version(gem) if gem else None
    if gver and "opencode" in gver.lower():          # some machines alias `gemini` to another tool
        gem = None
    gm = {}
    try:
        gm = _load_json(P["gemini"]).get("mcpServers") or {}
    except SetupError:
        pass
    rows.append({"id": "gemini", "name": "Gemini CLI", "installed": bool(gem), "version": gver if gem else None,
                 "command": "gemini", "options": [
                     _opt("models", "Run on cllm's models", "unsupported", "Gemini CLI runs Google models. cllm joins it as tools over MCP."),
                     _opt("mcp", "cllm tools over MCP", "on" if _cllm_key(gm) else "off" if gem else "missing",
                          f"cllm is in {P['gemini']}" if _cllm_key(gm) else f"adds cllm to {P['gemini']}",
                          can_setup=bool(gem) and not _cllm_key(gm), can_undo=_has_backup(P["gemini"]))]})

    codex = common.which("codex")
    ct = P["codex"].read_text(encoding="utf-8", errors="replace") if P["codex"].exists() else ""
    cprov = "[model_providers.cllm]" in ct
    cmcp = "[mcp_servers.cllm]" in ct
    rows.append({"id": "codex", "name": "Codex CLI", "installed": bool(codex), "version": _version(codex) if codex else None,
                 "command": "codex --profile cllm", "options": [
                     _opt("models", "Run on cllm's models", "on" if cprov else "off" if codex else "missing",
                          "cllm provider and profile in ~/.codex/config.toml" if cprov else "adds a cllm provider and a cllm profile",
                          can_setup=bool(codex) and not cprov, can_undo=_has_backup(P["codex"])),
                     _opt("mcp", "cllm tools over MCP", "on" if cmcp else "off" if codex else "missing",
                          "cllm is in Codex's mcp_servers" if cmcp else "adds cllm to ~/.codex/config.toml",
                          can_setup=bool(codex) and not cmcp, can_undo=_has_backup(P["codex"]))]})

    cursor_dir = P["cursor"].parent.exists()
    cm = {}
    try:
        cm = _load_json(P["cursor"]).get("mcpServers") or {}
    except SetupError:
        pass
    rows.append({"id": "cursor", "name": "Cursor", "installed": cursor_dir or None, "version": None, "command": None, "options": [
        _opt("models", "Run on cllm's models", "manual", "Settings, Models: override the OpenAI base URL with the relay address below."),
        _opt("mcp", "cllm tools over MCP", "on" if _cllm_key(cm) else "off" if cursor_dir else "missing",
             f"cllm is in {P['cursor']}" if _cllm_key(cm) else f"adds cllm to {P['cursor']}",
             can_setup=cursor_dir and not _cllm_key(cm), can_undo=_has_backup(P["cursor"]))]})

    qwen = common.which("qwen")
    qs = {}
    try:
        qs = _load_json(P["qwen"])
    except SetupError:
        pass
    qon = _qwen_has_cllm(qs)
    rows.append({"id": "qwen-code", "name": "Qwen Code", "installed": bool(qwen), "version": _version(qwen) if qwen else None,
                 "command": "qwen", "options": [
                     _opt("models", "Run on cllm's models", "on" if qon else "off" if qwen else "missing",
                          f"cllm provider in {P['qwen']}" if qon else f"adds a cllm provider to {P['qwen']} and selects it",
                          can_setup=bool(qwen) and not qon, can_undo=_has_backup(P["qwen"]))]})

    aider = common.which("aider")
    acfg = {}
    try:
        acfg = _load_yaml_map(P["aider"])
    except SetupError:
        pass
    aon = _aider_has_cllm(acfg)
    rows.append({"id": "aider", "name": "Aider", "installed": bool(aider), "version": _version(aider) if aider else None,
                 "command": "aider", "options": [
                     _opt("models", "Run on cllm's models", "on" if aon else "off" if aider else "missing",
                          f"cllm settings in {P['aider']}" if aon else f"sets openai-api-base and model in {P['aider']}",
                          can_setup=bool(aider) and not aon, can_undo=_has_backup(P["aider"]))]})

    for tid, name, detail in (("openai", "Other OpenAI-compatible apps", "Cline, Roo Code, Continue, Open WebUI: paste the base URL and key"),
                              ("code", "Python and JavaScript", "OpenAI SDK with base_url set to the relay"),
                              ("phone", "Phone through the tunnel", "needs the remote tunnel and a gateway key")):
        rows.append({"id": tid, "name": name, "installed": None, "version": None, "command": None,
                     "options": [_opt("models", "Run on cllm's models", "manual", detail)]})

    for r in rows:                                   # older fields the page used before options existed
        m = r["options"][0]
        r["configured"] = any(o["state"] == "on" for o in r["options"]) or None if r["installed"] is None else any(o["state"] == "on" for o in r["options"])
        r["can_setup"] = any(o["can_setup"] for o in r["options"])
        r["detail"] = m["detail"] if r["installed"] is not False else f"{r['name']} is not installed"
    _CACHE.update(at=time.time(), rows=rows)
    return rows


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise SetupError(((p.stderr or p.stdout) or f"{cmd[0]} failed").strip()[:400])
    return p.stdout


def setup(tool, what="models", relay="http://127.0.0.1:8080"):
    """-> message. Raises SetupError with the reason and the manual fix."""
    P = _paths()
    _CACHE["rows"] = None
    if tool == "claude-code":
        claude = common.which("claude")
        if not claude:
            raise SetupError("Claude Code is not installed: install it first, then press Set up again.")
        if what == "mcp":
            try:
                if _cllm_key(_load_json(P["claude_json"]).get("mcpServers")):
                    return "cllm is already in Claude Code's MCP servers."
            except SetupError:
                pass
            _run([claude, "mcp", "add", "--scope", "user", "--transport", "http", "cllm", f"{relay}/mcp"])
            return "Added cllm to Claude Code's MCP servers. New Claude Code sessions can start cllm agents."
        if common.which("claude-cllm"):
            return "claude-cllm is already installed."
        src = common.PKG_ROOT / "bin" / "claude-cllm"
        if os.name != "nt" and not src.exists():
            raise SetupError("This install has no bin/claude-cllm: run `pip install cllm-gateway`, which installs claude-cllm.")
        P["bin"].mkdir(parents=True, exist_ok=True)
        dst = _launcher(P["bin"])
        if dst.exists() or dst.is_symlink():
            raise SetupError(f"{dst} exists but is not on PATH: add {P['bin']} to PATH.")
        _install_launcher(dst)
        on_path = str(P["bin"]) in os.environ.get("PATH", "").split(os.pathsep)
        return f"Installed {dst}. Run claude-cllm." + ("" if on_path else f" Add {P['bin']} to PATH first.")
    if tool == "opencode":
        if not common.which("opencode"):
            raise SetupError("opencode is not installed: install it first, then press Set up again.")
        cur = _opencode_config() or (_home() / ".config" / "opencode" / "opencode.jsonc")
        if not cur.exists():
            _backup(cur)
            cur.write_text(json.dumps({"$schema": "https://opencode.ai/config.json"}, indent=2) + "\n", encoding="utf-8")
        have = _load_json(cur, jsonc=True)
        if what == "mcp":
            if _cllm_key(have.get("mcp")):
                return f"{cur} already has cllm's MCP server."
            _insert_jsonc(cur, ("mcp", "cllm"), {"type": "remote", "url": f"{relay}/mcp", "enabled": True})
            return f"Added cllm's MCP server to {cur}."
        if "cllm" in (have.get("provider") or {}):
            return f"{cur} already has the cllm provider."
        _insert_jsonc(cur, ("provider", "cllm"), _opencode_provider(relay))
        return f"Added the cllm provider to {cur}. Run `opencode -m cllm/cllm`."
    if tool == "qwen-code":
        if not common.which("qwen"):
            raise SetupError("Qwen Code is not installed: install it first (npm install -g @qwen-code/qwen-code), then press Set up again.")
        if what != "models":
            raise SetupError("cllm connects to Qwen Code as a model provider.")
        data = _load_json(P["qwen"])
        if _qwen_has_cllm(data):
            return f"{P['qwen']} already has the cllm provider."
        data.setdefault("modelProviders", {}).setdefault("openai", []).append(_qwen_provider(relay))
        data.setdefault("security", {}).setdefault("auth", {})["selectedType"] = "openai"
        data.setdefault("model", {})["name"] = "cllm"
        env = P["qwen_env"].read_text(encoding="utf-8", errors="replace") if P["qwen_env"].exists() else ""
        if not any(l.startswith(QWEN_KEY_ENV + "=") for l in env.splitlines()):
            _append_text(P["qwen_env"], f"{QWEN_KEY_ENV}=sk-cllm-local")   # the relay needs no key from this machine
        _write_json(P["qwen"], data)
        return f"Added cllm to {P['qwen']} and selected it. Run `qwen`; /model switches back to your other models."
    if tool == "aider":
        if not common.which("aider"):
            raise SetupError("Aider is not installed: install it first (pip install aider-chat), then press Set up again.")
        if what != "models":
            raise SetupError("cllm connects to Aider as a model provider.")
        data = _load_yaml_map(P["aider"])
        if _aider_has_cllm(data):
            return f"{P['aider']} already has the cllm settings."
        _update_yaml_keys(P["aider"], {
            "openai-api-base": f"{relay}/v1",
            "openai-api-key": "sk-cllm-local",
            "model": "openai/cllm",
        })
        return f"Configured cllm in {P['aider']}. Run `aider`."
    if tool in ("agy", "gemini", "cursor"):
        if what != "mcp":
            raise SetupError("This tool runs its own models; cllm joins it as tools over MCP only.")
        p = {"agy": P["agy_mcp"], "gemini": P["gemini"], "cursor": P["cursor"]}[tool]
        if tool == "cursor" and not p.parent.exists():
            raise SetupError("Cursor is not installed (no ~/.cursor folder).")
        if tool == "gemini" and common.which("gemini") and "opencode" in (_version(common.which("gemini")) or "").lower():
            raise SetupError("`gemini` on this machine runs opencode, not Gemini CLI. Install Gemini CLI to connect it.")
        if tool != "cursor" and not common.which("agy" if tool == "agy" else "gemini"):
            raise SetupError(f"{'Antigravity' if tool == 'agy' else 'Gemini CLI'} is not installed.")
        data = _load_json(p)
        servers = data.setdefault("mcpServers", {})
        if _cllm_key(servers):
            return f"cllm is already in {p}."
        servers["cllm"] = {"httpUrl": f"{relay}/mcp"} if tool == "gemini" else (
            {"url": f"{relay}/mcp"} if tool == "cursor" else _mcp_stdio())
        _write_json(p, data)
        return f"Added cllm to {p}. Restart the tool to load it."
    if tool == "codex":
        if not common.which("codex"):
            raise SetupError("Codex CLI is not installed: install it first, then press Set up again.")
        cur = P["codex"].read_text(encoding="utf-8", errors="replace") if P["codex"].exists() else ""
        if what == "mcp" and "[mcp_servers.cllm]" in cur:
            return "cllm is already in Codex's MCP servers."
        if what != "mcp" and "[model_providers.cllm]" in cur:
            return "Codex already has the cllm provider."
        if what == "mcp":
            m = _mcp_stdio()
            _append_text(P["codex"], "[mcp_servers.cllm]\n" + f"command = {_toml_str(m['command'])}\n"
                         + "args = [" + ", ".join(_toml_str(a) for a in m["args"]) + "]\n"
                         + f"cwd = {_toml_str(m.get('cwd', ''))}\n")
            return "Added cllm to Codex's MCP servers in ~/.codex/config.toml."
        _append_text(P["codex"], "[model_providers.cllm]\nname = \"cllm (Kaggle GPU)\"\n"
                     + f"base_url = {_toml_str(relay + '/v1')}\nwire_api = \"chat\"\n\n"
                     + "[profiles.cllm]\nmodel_provider = \"cllm\"\nmodel = \"cllm\"\n")
        return "Added a cllm provider and profile to ~/.codex/config.toml. Run `codex --profile cllm`."
    raise SetupError(f"'{tool}' has no automatic setup: follow the steps on the page.")


def undo(tool, what="models"):
    P = _paths()
    _CACHE["rows"] = None
    if tool == "claude-code":
        if what == "mcp":
            claude = common.which("claude")
            if not claude:
                raise SetupError("Claude Code is not installed.")
            _run([claude, "mcp", "remove", "--scope", "user", "cllm"])
            return "Removed cllm from Claude Code's MCP servers."
        dst = _launcher(P["bin"])
        if _ours(dst):
            dst.unlink()
            return f"Removed {dst}."
        raise SetupError("claude-cllm was not installed by the panel, so it is left alone.")
    if tool == "qwen-code":
        msg = _undo_file(P["qwen"])
        if _has_backup(P["qwen_env"]):
            _undo_file(P["qwen_env"])
        return msg
    p = {"opencode": _opencode_config(), "agy": P["agy_mcp"], "gemini": P["gemini"], "codex": P["codex"],
         "cursor": P["cursor"], "aider": P["aider"]}.get(tool)
    if not p:
        raise SetupError(f"Nothing to undo for {tool}.")
    return _undo_file(p)
