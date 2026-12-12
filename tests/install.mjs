import assert from "node:assert/strict";
import { execFile, execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { parse, stringify } from "yaml";

const base = mkdtempSync(join(tmpdir(), "cllm-install-"));
const root = join(base, "managed");

const env = {
  ...process.env,
  HOME: base,
  USERPROFILE: base,
  APPDATA: base,
  XDG_CONFIG_HOME: base,
  CLLM_ROOT: root,
};

const npm = (...args) =>
  execFileSync(process.execPath, [process.env.npm_execpath, ...args], {
    encoding: "utf8",
    timeout: 180000,
  });

const installed = join(base, "node_modules", "@microck", "cllm");
const cli = join(installed, "dist", "cli.js");

const execute = promisify(execFile);

const run = async (...args) => {
  const { stdout } = await execute(process.execPath, [cli, ...args], {
    cwd: base,
    env,
    encoding: "utf8",
    timeout: 30000,
  });

  return stdout.trim();
};

const get = (file) => readFileSync(join(root, file), "utf8");
let daemon;

try {
  const packed = JSON.parse(npm("pack", "--json", "--pack-destination", base))[0];
  npm("install", "--prefix", base, "--no-audit", "--no-fund", join(base, packed.filename));

  for (const command of ["cllm", "claude-cllm"]) {
    assert.ok(
      existsSync(
        join(base, "node_modules", ".bin", command + (process.platform === "win32" ? ".cmd" : "")),
      ),
    );
  }

  for (const file of [
    "kernel/bootstrap.py",
    "kernel/media.py",
    "dist/worker/main.js",
    "templates/qwen3.6.jinja",
  ])
    assert.ok(existsSync(join(installed, file)), file);
  assert.ok(!existsSync(join(installed, "gateway")));
  assert.match(await run("--help"), /ensure-serve/);
  await run(
    "init",
    "--non-interactive",
    "--provider",
    "colab",
    "--colab-gpu",
    "T4",
    "--no-network",
  );
  const config = parse(get("config.yaml"));
  assert.equal(config.accounts[0].gpu, "T4");
  assert.equal(await run("model", "validate-3b"), "validate-3b");
  assert.equal(await run("model"), "validate-3b");
  assert.match(await run("models"), /qwen3\.6-35b-abliterated/);
  assert.match(await run("speed", "validate-3b"), /tok\/s/);
  await run("connect", "opencode");
  await run("connect", "opencode", "--undo");
  await run("litellm-config");
  assert.equal(
    parse(get("litellm/config.yaml")).general_settings.master_key,
    config.gateway_api_key,
  );
  const service = await run("install-service", "--print");

  if (process.platform === "win32") assert.match(service, /<LogonTrigger>/);
  else assert.match(service, /PATH/);
  await run("uninstall", "--dry-run");
  assert.equal(parse(get("config.yaml")).default_model, "validate-3b");
  const socket = createServer();
  socket.listen(0, "127.0.0.1");
  await once(socket, "listening");
  const { port } = socket.address();
  socket.close();
  writeFileSync(
    join(root, "config.yaml"),
    stringify({ ...config, accounts: [], relay_port: port }),
  );
  const url = "http://127.0.0.1:" + port;
  const other = join(base, "unused");
  daemon = spawn(process.execPath, [cli, "serve", "--root", root, "--no-supervisor"], {
    cwd: base,
    env: { ...env, CLLM_ROOT: other },
    stdio: ["ignore", "pipe", "inherit"],
  });
  const exit = once(daemon, "exit");
  await Promise.race([
    once(daemon.stdout, "data"),
    exit.then(() => {
      throw Error("Gateway exited");
    }),
  ]);
  assert.ok(!existsSync(other));
  assert.equal((await fetch(url + "/health")).status, 200);
  assert.ok(!(await run("status", "--json")).includes(config.gateway_api_key));

  const state = async () => (await fetch(url + "/admin/api/state")).json();
  assert.equal((await state()).supervising, false);
  await run("watch");
  assert.equal((await state()).supervising, true);

  const noAccount = await fetch(url + "/v1/chat/completions", {
    method: "POST",
    body: '{"messages":[]}',
    signal: AbortSignal.timeout(3000),
  });

  assert.equal(noAccount.status, 503);
  assert.match(await noAccount.text(), /no_account/);

  const ping = await fetch(url + "/mcp", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: '{"jsonrpc":"2.0","id":1,"method":"ping"}',
  });

  assert.deepEqual(await ping.json(), { jsonrpc: "2.0", id: 1, result: {} });

  if (process.platform !== "win32") {
    const message = {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "spawn_harness_subagent",
        arguments: { harness: "shell", task_instructions: "printf cllm-live", cwd: base },
      },
    };

    const request = execute(process.execPath, [cli, "mcp"], {
      env,
      cwd: base,
      encoding: "utf8",
      timeout: 10000,
    });

    request.child.stdin.end(JSON.stringify(message) + "\n");
    const { stdout } = await request;
    const worker = JSON.parse(JSON.parse(stdout).result.content[0].text);
    assert.equal(worker.status, "COMPLETED");
    assert.equal(worker.subagent_summary, "cllm-live");
    const detail = await fetch(url + "/admin/api/subagents/" + worker.subagent_id);
    assert.deepEqual(await detail.json(), worker);
  }

  await run("stop");
  assert.equal((await exit)[0], 0);
  console.log("Installed package and isolated CLI workflow passed.");
} finally {
  if (daemon && daemon.exitCode === null) {
    daemon.kill();
    await once(daemon, "exit");
  }

  rmSync(base, { recursive: true, force: true, maxRetries: 3 });
}
