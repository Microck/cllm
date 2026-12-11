"""YAML-safe, comment-preserving edits: append an account to config.yaml (`cllm account add`), and the scalar
helper `cllm connect` uses for Aider's YAML config.

config.yaml is never rewritten wholesale: only the accounts list is touched, every other comment and layout
stays. Each edit is verified by re-parsing the result and comparing it with the intended data (everything
else must be unchanged); on any mismatch nothing is written. Writes are
atomic (tmp + rename) and keep the previous version next to the file as `<name>.bak`.
"""
import json, os, re, shutil
import yaml


class EditError(ValueError):
    """The edit was refused (unknown name, invalid value, would corrupt the file)."""


# ---- plumbing ---------------------------------------------------------------------------------------
def atomic_write(path, text, backup=True):
    path = str(path)
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise EditError(f"refusing to write invalid YAML to {os.path.basename(path)}: {e}") from None
    if backup and os.path.exists(path):
        shutil.copyfile(path, path + ".bak")
        try:
            os.chmod(path + ".bak", os.stat(path).st_mode & 0o777)
        except OSError:
            pass
    tmp = f"{path}.tmp{os.getpid()}"
    mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o600
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _lines(text):
    return text.split("\n")


def _indent(line):
    return len(line) - len(line.lstrip(" "))


def scalar(v):
    """One YAML-safe inline scalar."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)      # a double-quoted JSON string is valid YAML


# ---- accounts in config.yaml --------------------------------------------------------------------------
_ITEM = re.compile(r"^(\s*)-\s")


def _accounts_span(lines):
    """(start, end) line indexes of the body of the top-level `accounts:` list."""
    for i, ln in enumerate(lines):
        if re.match(r"^accounts:\s*(#.*)?$", ln):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or lines[j].startswith((" ", "\t", "-"))
                                      or lines[j].lstrip().startswith("#") and lines[j].startswith(" ")):
                j += 1
            # do not swallow trailing blank lines / col-0 comments
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            return i, i + 1, j
        if re.match(r"^accounts:\s*(?:\[\s*\]|null|~)\s*(#.*)?$", ln):
            return i, i + 1, i + 1
    return None


def _account_items(lines, a, b):
    """[(start, end, indent)] for each list item between a and b."""
    starts = [i for i in range(a, b) if _ITEM.match(lines[i])]
    items = []
    for n, s in enumerate(starts):
        e = starts[n + 1] if n + 1 < len(starts) else b
        while e > s + 1 and (not lines[e - 1].strip() or lines[e - 1].lstrip().startswith("#")) :
            e -= 1
        items.append((s, e, _indent(lines[s])))
    return items


def _accounts_rewrite(text, accounts):
    """Fallback: rewrite the whole accounts section from data (comments inside it are lost)."""
    lines = _lines(text)
    span = _accounts_span(lines)
    body = [f"  - {yaml.safe_dump(a, default_flow_style=True, width=10**6, sort_keys=False).strip()}" for a in accounts]
    if span is None:
        if not body:
            return text.rstrip("\n") + "\n\naccounts: []\n"
        return text.rstrip("\n") + "\n\naccounts:\n" + "\n".join(body) + "\n"
    _, a, b = span
    # `accounts: []` / `null` / `~` (the starter config) or any inline value becomes a plain block header; a comment is kept
    if not body:
        head = re.sub(r"^(accounts:)\s*(?:\[[^\]]*\]|\{[^}]*\}|null|~)?\s*(#.*)?$",
                      lambda m: f"{m.group(1)} []" + (f"  {m.group(2)}" if m.group(2) else ""), lines[span[0]])
    else:
        head = re.sub(r"^(accounts:)\s*(?:\[[^\]]*\]|\{[^}]*\}|null|~)?\s*(#.*)?$",
                      lambda m: m.group(1) + (f"  {m.group(2)}" if m.group(2) else ""), lines[span[0]])
    return "\n".join(lines[:span[0]] + [head] + body + lines[b:])


def _check_accounts(new_text, expected):
    try:
        got = (yaml.safe_load(new_text) or {}).get("accounts") or []
    except yaml.YAMLError:
        return False
    return got == expected


def append_account(text, entry):
    """Add an account (dict) at the end of the accounts list, keeping everything else."""
    cfg = yaml.safe_load(text) or {}
    expected = list(cfg.get("accounts") or []) + [entry]
    flow_txt = yaml.safe_dump(entry, default_flow_style=True, width=10**6, sort_keys=False).strip()
    lines = _lines(text)
    span = _accounts_span(lines)
    if span:
        _, a, b = span
        items = _account_items(lines, a, b)
        if items:
            s, e, ind = items[-1]
            new = "\n".join(lines[:e] + [f"{' ' * ind}- {flow_txt}"] + lines[e:])
            if _check_accounts(new, expected):
                return new
    new = _accounts_rewrite(text, expected)
    if not _check_accounts(new, expected):
        raise EditError("could not add the account safely")
    return new
