"""Kaggle accepts Python scripts. Run the embedded Node worker outside provider outputs."""
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request


def node_binary():
    node = shutil.which("node")
    if node and subprocess.run([node, "-e", "process.exit(Number(process.versions.node.split('.')[0]) >= 24 ? 0 : 1)"]).returncode == 0:
        return node
    url = "https://registry.npmjs.org/node-linux-x64/-/node-linux-x64-24.24.0.tgz"
    digest = "xYN4A7XAcYxmqIBttSk7fqc+bJzsZoID7vOkRt0Q15P21Sjc9NdoOQWk94YYs8LQNaCUhN7P0Kz0quC7Q6+/TA=="
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    if hashlib.sha512(archive).digest() != base64.b64decode(digest):
        raise RuntimeError("Node archive checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        Path("node").write_bytes(tar.extractfile("package/bin/node").read())
    os.chmod("node", 0o700)
    return "./node"


with tempfile.TemporaryDirectory(prefix="cllm-", dir="/tmp") as work:
    os.chdir(work)
    bundle = json.loads(gzip.decompress(base64.b64decode("__CLLM_BUNDLE__")))
    for name, source in bundle["files"].items():
        Path(name).write_text(source, encoding="utf-8")
    subprocess.run([node_binary(), "main.js"], input=json.dumps(bundle["job"]).encode(), check=True)
