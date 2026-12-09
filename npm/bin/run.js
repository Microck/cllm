// npm launcher for cllm, which is a Python tool. It makes sure the release this npm version pins is installed as
// a uv tool, then hands every argument to it. A uv tool install (not a throwaway uvx env) matters: `cllm
// install-service` writes the tool's own Python path into the service file, so that path has to stay put.
"use strict";
const { spawnSync } = require("node:child_process");
const path = require("node:path");
const pkg = require("../package.json");

const SOURCE = `git+https://github.com/Microck/cllm@${pkg.cllm.ref}`;

function uv(args, opts = {}) {
  return spawnSync("uv", args, { encoding: "utf8", ...opts });
}

module.exports = function run(command) {
  if (uv(["--version"]).error) {
    console.error("cllm needs uv to install its Python package: https://docs.astral.sh/uv/getting-started/installation/");
    process.exit(1);
  }
  // `uv tool list` prints "cllm-gateway v0.4.0". Reinstall whenever it differs from the version npm pinned.
  const listed = /^cllm-gateway v(\S+)/m.exec(uv(["tool", "list"]).stdout || "");
  if (!listed || listed[1] !== pkg.version) {
    console.error(`cllm: installing ${pkg.version} with uv`);
    const r = uv(["tool", "install", "--force", SOURCE], { stdio: "inherit" });
    if (r.status !== 0) process.exit(r.status ?? 1);
  }
  const binDir = uv(["tool", "dir", "--bin"]).stdout.trim();
  const exe = path.join(binDir, command + (process.platform === "win32" ? ".exe" : ""));
  const r = spawnSync(exe, process.argv.slice(2), { stdio: "inherit" });
  if (r.error) {
    console.error(`cllm: could not start ${exe}: ${r.error.message}`);
    process.exit(1);
  }
  process.exit(r.status ?? 1);
};
