"""Comment-preserving YAML edits: appending accounts to config.yaml."""
import pathlib
import pytest, yaml
from gateway import yamledit as y

HERE = pathlib.Path(__file__).resolve().parent.parent
CFG = (HERE / "config.example.yaml").read_text(encoding="utf-8")


def accts(text):
    return (yaml.safe_load(text) or {}).get("accounts")


def test_append_account():
    new = y.append_account(CFG, {"name": "kg3", "user": "third"})
    assert [a["name"] for a in accts(new)] == ["kg1", "kg2", "kg3"]
    assert new.replace("  - {name: kg3, user: third}\n", "") == CFG
    empty = y.append_account("default_model: x\n", {"name": "kg1", "user": "u"})
    assert accts(empty) == [{"name": "kg1", "user": "u"}]


def test_atomic_write_validates_and_keeps_backup(tmp_path):
    f = tmp_path / "c.yaml"; f.write_text("a: 1\n", encoding="utf-8")
    y.atomic_write(f, "a: 2\n")
    assert f.read_text(encoding="utf-8") == "a: 2\n" and (tmp_path / "c.yaml.bak").read_text(encoding="utf-8") == "a: 1\n"
    with pytest.raises(y.EditError):
        y.atomic_write(f, "a: [1\n")
    assert f.read_text(encoding="utf-8") == "a: 2\n"


def test_first_account_on_a_starter_config():
    """A fresh install writes `accounts: []`; adding the first account must turn it into a valid block list."""
    from gateway import setup
    for start in ("accounts: []\n", "accounts: null\n", "x: 1\naccounts: []   # add yours\ny: 2\n",
                  setup.render_config(setup._example_text(), [])):
        t = y.append_account(start, {"name": "kg1", "user": "alice", "kaggle_home": "C:/h"})
        t = y.append_account(t, {"name": "kg2", "user": "bob"})
        got = yaml.safe_load(t)
        assert [a["name"] for a in got["accounts"]] == ["kg1", "kg2"]
        if "add yours" in start:
            assert "add yours" in t and got["x"] == 1 and got["y"] == 2
    assert y._check_accounts("accounts: [\n", []) is False
