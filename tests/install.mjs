import assert from "node:assert/strict";
import { execFile, execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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
  TMPDIR: base,
  TMP: base,
  TEMP: base,
  NODE_COMPILE_CACHE: undefined,
};

const npm = (...args) =>
  execFileSync(process.execPath, [process.env.npm_execpath, ...args], {
    encoding: "utf8",
    timeout: 180_000,
  });

const installed = join(base, "node_modules", "@microck", "cllm");
const cli = join(installed, "dist", "cli.js");

const execute = promisify(execFile);

const runWith = async (environment, ...args) => {
  const { stdout } = await execute(process.execPath, [cli, ...args], {
    cwd: base,
    env: environment,
    encoding: "utf8",
    timeout: 30_000,
  });

  return stdout.trim();
};

const run = (...args) => runWith(env, ...args);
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
  ]) {
    assert.ok(existsSync(join(installed, file)), file);
  }

  assert.ok(!existsSync(join(installed, "gateway")));
  const help = await run("--help");
  assert.match(help, /ensure-serve/);

  assert.equal(await run("--help"), help);
  assert.equal(await runWith({ ...env, NODE_DISABLE_COMPILE_CACHE: "1" }, "--help"), help);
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
  const catalog = JSON.parse(await run("models", "--json"));
  const defaults = catalog.filter((row) => row.default);
  assert.equal(defaults.length, 1);
  assert.equal(defaults[0].key, "validate-3b");
  assert.match(defaults[0].id, /:Q4_K_M$/);
  assert.equal(defaults[0].ctx, 8192);
  assert.ok(catalog.some((row) => row.kind === "image" && row.hf && !row.id));
  assert.match(await run("speed", "validate-3b"), /tok\/s/);
  await run("connect", "opencode");
  await run("connect", "opencode", "--undo");
  const dir = join(base, ".continue");
  const profile = join(dir, "config.yaml");
  await assert.rejects(run("connect", "continue"), /Start Continue/);
  mkdirSync(dir);
  writeFileSync(join(dir, "config.json"), "{}");
  await assert.rejects(run("connect", "continue"), /legacy config.json/);
  const original = "name: dev\nmodels:\n  - name: local # keep\n    provider: ollama\n";
  writeFileSync(profile, original);
  await assert.rejects(run("connect", "continue", "--mcp"), /model setup only/);
  await run("connect", "continue");
  await run("connect", "continue");
  const edited = readFileSync(profile, "utf8");
  assert.match(edited, /# keep/);
  const { models } = parse(edited);
  assert.deepEqual(
    models.map((m) => m.provider),
    ["ollama", "openai"],
  );
  assert.equal(models[1].apiBase, `http://127.0.0.1:${config.relay_port}/v1`);
  await run("connect", "continue", "--undo");
  assert.equal(readFileSync(profile, "utf8"), original);
  await run("litellm-config");
  assert.equal(
    parse(get("litellm/config.yaml")).general_settings.master_key,
    config.gateway_api_key,
  );
  const service = await run("install-service", "--print");

  if (process.platform === "win32") {
    assert.match(service, /<LogonTrigger>/);
  } else {
    assert.match(service, /PATH/);
  }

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
  const registry = parse(get("models.yaml"));
  registry.models["qwen3.6-35b"].compact_reserve = 32_768;
  writeFileSync(join(root, "models.yaml"), stringify(registry));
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
    // Capture what the installed launcher passes to Claude without contacting a model.
    const launcher = join(installed, "dist", "claude.js");
    const limits = join(base, "claude-limits");
    writeFileSync(
      join(base, "claude"),
      '#!/bin/sh\necho "$CLAUDE_CODE_MAX_CONTEXT_TOKENS" > claude-limits\n',
      { mode: 0o700 },
    );

    const launch = async (overrides = {}) => {
      await execute(process.execPath, [launcher, "--model", "qwen3.6-35b"], {
        cwd: base,
        env: {
          ...env,
          PATH: base,
          CLLM_CTX: undefined,
          CLLM_AUTO_COMPACT_CTX: undefined,
          ...overrides,
        },
        timeout: 10_000,
      });

      return Number(readFileSync(limits, "utf8"));
    };

    assert.equal(await launch(), 229_376);
    assert.equal(await launch({ CLLM_CTX: "65536" }), 55_050);
    assert.equal(await launch({ CLLM_AUTO_COMPACT_CTX: "120000" }), 120_000);
    await assert.rejects(launch({ CLLM_AUTO_COMPACT_CTX: "400000" }), /CLLM_AUTO_COMPACT_CTX/);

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
      timeout: 10_000,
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
  process.stdout.write("Installed package and isolated CLI workflow passed.\n");
} finally {
  if (daemon && daemon.exitCode === null) {
    daemon.kill();
    await once(daemon, "exit");
  }

  rmSync(base, { recursive: true, force: true, maxRetries: 3 });
}
