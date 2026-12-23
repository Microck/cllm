import { Predicate } from "effect";
import { once } from "node:events";
import { createServer } from "node:http";
import type { Server, IncomingMessage, ServerResponse } from "node:http";
import { execFile, spawn } from "node:child_process";
import { seal, topic } from "../src/worker/channel.js";
import { chmod, copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { promisify } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WebSocket } from "ws";
import { expect, it } from "vitest";

function testServer(
  handle: (req: IncomingMessage, res: ServerResponse) => Promise<ServerResponse | void>,
) {
  return createServer((req, res) => {
    handle(req, res).catch(() => res.destroy());
  });
}

const execute = promisify(execFile);

async function listen(server: Server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const addr = server.address();

  if (!addr || !Predicate.isObject(addr)) {
    throw new Error("Expected TCP socket");
  }

  return addr.port;
}

it("serves both protocols, isolates credentials and releases a cancelled conversation", async () => {
  const root = await mkdtemp(join(tmpdir(), "cllm-test-"));
  const received: Array<string> = [];

  const backend = testServer(async (req, res) => {
    if (req.url === "/health") {
      return res.end("{}");
    }

    let body = "";

    for await (const part of req) {
      body += part;
    }

    received.push(req.headers.authorization ?? "");

    if (body.includes("oversize")) {
      res.writeHead(400, { "content-type": "application/json" });

      return res.end(
        JSON.stringify({
          error: { message: "request (123 tokens) exceeds the available context size (64 tokens)" },
        }),
      );
    }

    res.writeHead(200, { "content-type": "text/event-stream" });

    if (req.url === "/v1/messages") {
      for (const item of [
        { type: "message_start", message: { type: "message", model: "old" } },
        { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
        { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "test" } },
        { type: "content_block_stop", index: 0 },
        { type: "message_stop" },
      ]) {
        res.write("event: " + item.type + "\ndata: " + JSON.stringify(item) + "\n\n");
      }

      return res.end();
    }

    res.write('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n');

    if (!body.includes("hold")) {
      res.end(
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":12}}\n\ndata: [DONE]\n\n',
      );
    }
  });

  const port = await listen(backend);
  const reserve = createServer();
  const address = await listen(reserve);
  reserve.close();
  const url = "http://127.0.0.1:" + address;
  const env = { ...process.env, HOME: root, USERPROFILE: root, CLLM_ROOT: root };
  const hub = { authorization: "Bearer test-hub" };
  const remote = { "x-forwarded-for": "192.0.2.1", "x-api-key": "test-gateway" };

  const config = {
    accounts: [],
    relay_port: address,
    gateway_api_key: "test-gateway",
    autoscale: { enabled: false },
    swarm: { enabled: true, hub_key: "test-hub" },
    local_fallback: { enabled: true, url: "http://127.0.0.1:" + port, api_key: "test-backend" },
  };

  await writeFile(join(root, "config.yaml"), JSON.stringify(config));

  const child = spawn(process.execPath, ["dist/cli.js", "serve"], {
    env,
    stdio: ["ignore", "pipe", "inherit"],
  });

  const exit = once(child, "exit");

  const post = (route: string, prompt: string, stream = false) =>
    fetch(url + route, {
      method: "POST",
      headers: { ...remote, "content-type": "application/json" },
      body: JSON.stringify({
        model: "cllm",
        messages: [{ role: "user", content: prompt }],
        metadata: { user_id: "one" },
        stream,
      }),
      signal: AbortSignal.timeout(6000),
    });

  try {
    await Promise.race([
      once(child.stdout, "data"),
      exit.then(() => {
        throw Error("Relay exited");
      }),
    ]);

    for (const route of ["/v1/chat/completions", "/v1/messages"]) {
      for (const stream of [false, true]) {
        const res = await post(route, "hello", stream);
        expect(res.status).toBe(200);
        const body = await res.text();
        expect(body).toContain(route.endsWith("messages") ? "test" : "hi");
        expect(body.startsWith("data:") || body.startsWith("event:")).toBe(stream);
      }
    }

    expect(received).toEqual(Array(4).fill("Bearer test-backend"));

    for (const path of ["/__relay/health", "/admin/api/state", "/mcp", "/__relay/shutdown"]) {
      expect((await fetch(url + path, { headers: remote })).status).toBe(403);
    }

    expect(
      (await fetch(url + "/v1/models", { headers: { ...remote, "x-api-key": "bad" } })).status,
    ).toBe(401);
    const state = await (await fetch(url + "/admin/api/state")).text();
    expect(state).not.toContain("test-backend");
    const error = await post("/v1/messages", "oversize");
    expect(error.status).toBe(400);
    expect(await error.text()).toContain("prompt is too long");
    const hold = await post("/v1/chat/completions", "hold", true);
    const next = post("/v1/chat/completions", "queued");
    // Wait until the second request has reached the lock, even on a slow runner.
    const queued = AbortSignal.timeout(5000);

    while ((await (await fetch(url + "/__relay/demand", { signal: queued })).json()).queued !== 1) {
      queued.throwIfAborted();
    }

    expect(received).toHaveLength(6);
    await hold.body?.cancel();
    expect(await (await next).text()).toContain("hi");
    await verifySwarm(url, hub);
    await writeFile(
      join(root, "config.yaml"),
      JSON.stringify({ ...config, default_model: "validate-3b" }),
    );
    const updated = await post("/v1/chat/completions", "after switch");
    expect(await updated.json()).toMatchObject({ model: "validate-3b" });
    const logs = await readFile(join(root, "logs", "requests.jsonl"), "utf8");
    expect(logs).toContain('"out":12');
    expect(logs).not.toContain("test-backend");
    expect(logs).not.toContain("hello");

    for (const [example, reply] of [
      ["openai-chat", "hi"],
      ["anthropic-messages", "test"],
    ]) {
      const { stdout } = await execute(process.execPath, [`examples/${example}.ts`], {
        env: { ...env, CLLM_URL: url, CLLM_MODEL: "cllm", CLLM_API_KEY: "test-gateway" },
        timeout: 10_000,
      });

      expect(stdout.trim()).toBe(reply);
    }

    await fetch(url + "/__relay/shutdown", { method: "POST" });
    expect((await exit)[0]).toBe(0);
  } finally {
    if (child.exitCode === null) {
      child.kill();
    }

    await exit;
    backend.closeAllConnections();
    backend.close();
    await rm(root, { recursive: true, force: true });
  }
}, 20_000);

async function verifySwarm(url: string, headers: { authorization: string }) {
  expect((await fetch(url + "/swarm/status")).status).toBe(401);

  const ws = (stage: number) =>
    new WebSocket(url.replace("http:", "ws:") + "/swarm/ws/" + stage + "?total_stages=2", {
      headers,
    });

  const head = ws(0),
    tail = ws(1);

  try {
    await Promise.all([once(head, "open"), once(tail, "open")]);
    const frame = Buffer.alloc(70);
    frame.write("CLLM");
    frame.writeUInt16BE(2, 30);
    const received = once(tail, "message");
    head.send(frame);
    expect((await received)[0]).toEqual(frame);
    expect(await (await fetch(url + "/swarm/status", { headers })).json()).toMatchObject({
      frames_routed: 1,
      all_stages_ready: true,
    });
  } finally {
    head.terminate();
    tail.terminate();
  }
}

// This fixture is an executable with a POSIX shebang. It receives a real OpenSSH keypair.
it.runIf(process.platform !== "win32")(
  "reserves one session, authenticates the worker and stops that session",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "cllm-provider-"));
    const bin = join(root, "colab.mjs");
    await copyFile("tests/fixtures/provider.mjs", bin);
    await chmod(bin, 0o700);

    const local = testServer(async (req, res) => {
      if (req.url === "/health") {
        return res.end("{}");
      }

      if (req.url === "/v1/chat/completions") {
        return res.end(JSON.stringify({ choices: [{ message: { content: "started" } }] }));
      }

      const channel = await readFile(join(root, "channel"), "utf8").catch(() => "");

      if (!channel || !req.url?.startsWith("/" + topic(channel) + "/json")) {
        return res.end();
      }

      const message = seal(
        channel,
        JSON.stringify({
          event: "ready",
          account: "fixture",
          url: origin,
          ts: Math.floor(Date.now() / 1000),
        }),
      );

      res.end(JSON.stringify({ message }) + "\n");
    });

    const origin = "http://127.0.0.1:" + (await listen(local));
    const socket = createServer();
    const port = await listen(socket);
    socket.close();

    const cfg = {
      accounts: [{ name: "fixture", provider: "colab", gpu: "T4", colab_bin: bin }],
      relay_port: port,
      rendezvous_secret: "fixture-secret",
      ntfy_server: origin,
      default_model: "validate-3b",
      autoscale: { enabled: false },
    };

    await writeFile(join(root, "config.yaml"), JSON.stringify(cfg));

    const child = spawn(process.execPath, ["dist/cli.js", "serve"], {
      env: { ...process.env, HOME: root, CLLM_ROOT: root, HF_ENDPOINT: origin },
      stdio: ["ignore", "pipe", "inherit"],
    });

    const exit = once(child, "exit");
    const url = "http://127.0.0.1:" + port;

    const control = (action: string) =>
      fetch(url + "/__relay/control", {
        method: "POST",
        body: JSON.stringify({ action }),
        signal: AbortSignal.timeout(6000),
      });

    try {
      await Promise.race([
        once(child.stdout, "data"),
        exit.then(() => {
          throw Error("Gateway exited");
        }),
      ]);
      expect(await (await control("up")).json()).toEqual({ launched: ["fixture"] });
      expect((await control("up")).status).toBe(503);

      const response = await fetch(url + "/v1/chat/completions", {
        method: "POST",
        body: JSON.stringify({
          model: "validate-3b",
          messages: [{ role: "user", content: "ready?" }],
        }),
        signal: AbortSignal.timeout(17_000),
      });

      expect(await response.text()).toContain("started");
      expect((await (await fetch(url + "/admin/api/state")).json()).pool).toHaveLength(1);
      expect(await (await control("scale")).json()).toEqual({ launched: [] });
      expect((await (await fetch(url + "/admin/api/state")).json()).pool).toHaveLength(1);
      expect(await (await control("down")).json()).toEqual({ stopped: ["fixture"] });
      const log = (await readFile(join(root, "actions"), "utf8")).trim().split("\n");
      const name = log[0]?.split(" ")[1];
      expect(log).toEqual(["new " + name, "new " + name, "ssh " + name, "stop " + name]);
      await fetch(url + "/__relay/shutdown", { method: "POST" });
      expect((await exit)[0]).toBe(0);
      // A crashed relay leaves only the durable provider ID.
      const lost = "cllm-fixture-aabbccdd";
      await writeFile(join(root, "state", "fixture.session"), lost, { flag: "wx" });

      const down = spawn(process.execPath, ["dist/cli.js", "down"], {
        env: { ...process.env, HOME: root, CLLM_ROOT: root },
        stdio: ["ignore", "ignore", "inherit"],
      });

      expect((await once(down, "exit"))[0]).toBe(0);
      expect((await readFile(join(root, "actions"), "utf8")).trim().split("\n")).toEqual([
        ...log,
        "stop " + lost,
      ]);
    } finally {
      if (child.exitCode === null) {
        child.kill();
      }

      await exit;
      local.closeAllConnections();
      local.close();
      await rm(root, { recursive: true, force: true });
    }
  },
  30_000,
);

it.runIf(process.platform !== "win32")(
  "forgets a Colab session that is gone but keeps one that may still be running",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "cllm-lost-"));

    try {
      // Colab answers every stop with "not found" and lists whatever RUNNING holds.
      const bin = join(root, "colab.mjs");
      await writeFile(
        bin,
        `#!/usr/bin/env node
const [command, , name] = process.argv.slice(4);
if (command === "sessions") {
  console.log(process.env.RUNNING);
} else {
  console.error("[colab] Session '" + name + "' not found.");
  process.exitCode = 1;
}
`,
        { mode: 0o700 },
      );

      const socket = createServer();
      const port = await listen(socket);
      socket.close();

      const cfg = {
        accounts: [{ name: "fixture", provider: "colab", gpu: "T4", colab_bin: bin }],
        relay_port: port,
        rendezvous_secret: "fixture-secret",
        default_model: "validate-3b",
      };

      await writeFile(join(root, "config.yaml"), JSON.stringify(cfg));
      await mkdir(join(root, "state"));
      const marker = join(root, "state", "fixture.session");
      const lost = "cllm-fixture-aabbccdd";
      await writeFile(marker, lost);

      const down = (running: string) =>
        execute(process.execPath, ["dist/cli.js", "down"], {
          env: { ...process.env, HOME: root, CLLM_ROOT: root, RUNNING: running },
          timeout: 12_000,
        });

      await expect(down("[?] gpu-t4-abc | Hardware: T4")).rejects.toMatchObject({
        stderr: expect.stringContaining("running session without a name"),
      });
      expect(await readFile(marker, "utf8")).toBe(lost);

      const { stdout } = await down("[other-job] gpu-l4-xyz | Hardware: L4");
      expect(JSON.parse(stdout)).toEqual({ stopped: ["fixture"] });
      await expect(readFile(marker)).rejects.toMatchObject({ code: "ENOENT" });
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  },
  30_000,
);

it.runIf(process.platform !== "win32")(
  "releases a failed Kaggle build with its exact private kernel ID",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "cllm-build-"));
    const events = createServer((_req, res) => res.end());

    try {
      const bin = join(root, "kaggle.mjs");
      await copyFile("tests/fixtures/kaggle.mjs", bin);
      await chmod(bin, 0o700);
      const token = join(root, "access_token");
      await writeFile(token, "\uFEFFKGAT_fixture\n", "utf16le");

      const cfg = {
        accounts: [{ name: "kg1", provider: "kaggle", user: "fixture", access_token: token }],
        kaggle_bin: bin,
        rendezvous_secret: "fixture-secret",
        ntfy_server: "http://127.0.0.1:" + (await listen(events)),
        default_model: "validate-3b",
      };

      await writeFile(join(root, "config.yaml"), JSON.stringify(cfg));
      await expect(
        execute(process.execPath, ["dist/cli.js", "cache", "kg1"], {
          env: { ...process.env, HOME: root, CLLM_ROOT: root, KAGGLE_KEY: "unrelated" },
          timeout: 12_000,
        }),
      ).rejects.toMatchObject({ stderr: expect.stringContaining("GPU build failed") });
      expect((await readFile(join(root, "actions"), "utf8")).trim().split("\n")).toEqual([
        "push fixture/cllm-build-cache",
        "status fixture/cllm-build-cache",
        "delete fixture/cllm-build-cache",
      ]);
      await expect(readFile(join(root, "state", "kg1.session"))).rejects.toMatchObject({
        code: "ENOENT",
      });
    } finally {
      events.closeAllConnections();
      events.close();
      await rm(root, { recursive: true, force: true });
    }
  },
  16_000,
);

it.runIf(process.platform !== "win32")(
  "fails fast on private HF models, imports hf-token and clears cooldown on config edit or reset",
  async () => {
    const root = await mkdtemp(join(tmpdir(), "cllm-hf-"));
    const hfHome = join(root, "hf-cache");
    const bin = join(root, "colab.mjs");
    await copyFile("tests/fixtures/provider.mjs", bin);
    await chmod(bin, 0o700);
    await mkdir(join(root, "state"), { recursive: true });
    await mkdir(hfHome, { recursive: true });
    await writeFile(join(hfHome, "token"), "hf_fixture_secret\n");

    const hub = testServer(async (req, res) => {
      if (req.url === "/api/models/private/model/auth-check") {
        if (req.headers.authorization === "Bearer hf_fixture_secret") {
          res.writeHead(200, { "content-type": "application/json" });

          return res.end(JSON.stringify({ ok: true }));
        }

        res.writeHead(401, { "content-type": "application/json" });

        return res.end(JSON.stringify({ error: "Invalid credentials" }));
      }

      if (req.url === "/api/models/public/model/auth-check") {
        res.writeHead(200, { "content-type": "application/json" });

        return res.end(JSON.stringify({ ok: true }));
      }

      res.writeHead(404);

      return res.end();
    });

    const ntfy = createServer((_req, res) => res.end());
    const hfEndpoint = "http://127.0.0.1:" + (await listen(hub));
    const ntfyOrigin = "http://127.0.0.1:" + (await listen(ntfy));
    const socket = createServer();
    const port = await listen(socket);
    socket.close();

    const models = {
      models: {
        "private-test": { hf: "private/model", file: "model.gguf", ctx: 4096 },
        "public-test": { hf: "public/model", file: "model.gguf", ctx: 4096 },
      },
    };

    const cfg = {
      accounts: [{ name: "fixture", provider: "colab", gpu: "L4", colab_bin: bin }],
      relay_port: port,
      rendezvous_secret: "fixture-secret",
      ntfy_server: ntfyOrigin,
      default_model: "private-test",
      autoscale: { enabled: false },
    };

    const future = Math.floor(Date.now() / 1000) + 2400;

    await writeFile(join(root, "models.yaml"), JSON.stringify(models));
    await writeFile(join(root, "config.yaml"), JSON.stringify(cfg));
    await writeFile(
      join(root, "state", "quota.json"),
      JSON.stringify({
        fixture: { week: 2972, spent: 0, failures: 2, startup: 0, cooldown: future },
      }),
    );

    const { HF_TOKEN: _hf, ...baseEnv } = process.env;
    const env = { ...baseEnv, HOME: root, CLLM_ROOT: root, HF_ENDPOINT: hfEndpoint, HF_HOME: hfHome };

    const child = spawn(process.execPath, ["dist/cli.js", "serve"], {
      env,
      stdio: ["ignore", "pipe", "inherit"],
    });

    const exit = once(child, "exit");
    const url = "http://127.0.0.1:" + port;

    const control = (body: Record<string, string>) =>
      fetch(url + "/__relay/control", {
        method: "POST",
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(6000),
      });

    try {
      await Promise.race([
        once(child.stdout, "data"),
        exit.then(() => {
          throw Error("Gateway exited");
        }),
      ]);

      // 1. Private model fails instantly with 401 before touching any GPU.
      const denied = await control({ action: "up", model: "private-test" });
      expect(denied.status).toBe(401);
      expect(await denied.text()).toContain("cllm hf-token");
      await expect(readFile(join(root, "actions"), "utf8")).rejects.toMatchObject({
        code: "ENOENT",
      });

      // 2. Public model reports the active cooldown in the error and status.
      const blocked = await control({ action: "up", model: "public-test" });
      expect(blocked.status).toBe(503);
      expect(await blocked.text()).toContain("fixture in cooldown");

      const st = await (await fetch(url + "/__relay/status")).json();
      expect(st.cooldowns).toHaveLength(1);
      expect(st.cooldowns[0].account).toBe("fixture");

      // 3. Explicit reset clears cooldown via /__relay/control.
      expect(await (await control({ action: "reset" })).json()).toEqual({ cleared: ["fixture"] });
      expect((await (await fetch(url + "/__relay/status")).json()).cooldowns).toEqual([]);

      // 4. Re-seed cooldown, then configure hf_token via CLI: config reload clears cooldown and launches.
      await fetch(url + "/__relay/shutdown", { method: "POST" });
      expect((await exit)[0]).toBe(0);

      await writeFile(
        join(root, "state", "quota.json"),
        JSON.stringify({
          fixture: { week: 2972, spent: 0, failures: 2, startup: 0, cooldown: future },
        }),
      );

      const child2 = spawn(process.execPath, ["dist/cli.js", "serve"], {
        env,
        stdio: ["ignore", "pipe", "inherit"],
      });

      const exit2 = once(child2, "exit");

      try {
        await Promise.race([
          once(child2.stdout, "data"),
          exit2.then(() => {
            throw Error("Gateway 2 exited");
          }),
        ]);

        const { stdout } = await execute(
          process.execPath,
          ["dist/cli.js", "hf-token", "--from-cache"],
          { env, timeout: 10_000 },
        );

        expect(stdout).toContain("Saved hf_token");
        expect(stdout).not.toContain("hf_fixture_secret");

        const check = await execute(process.execPath, ["dist/cli.js", "hf-token"], {
          env,
          timeout: 10_000,
        });

        expect(check.stdout.trim()).toBe("hf_token: configured");

        // Next launch reloads config.yaml, clears stale cooldown, passes HF preflight, and launches.
        expect(await (await control({ action: "up", model: "private-test" })).json()).toEqual({
          launched: ["fixture"],
        });
        expect(await (await control({ action: "down" })).json()).toEqual({ stopped: ["fixture"] });
        await fetch(url + "/__relay/shutdown", { method: "POST" });
        expect((await exit2)[0]).toBe(0);
      } finally {
        if (child2.exitCode === null) {
          child2.kill();
        }

        await exit2;
      }
    } finally {
      if (child.exitCode === null) {
        child.kill();
      }

      await exit;
      hub.closeAllConnections();
      hub.close();
      ntfy.closeAllConnections();
      ntfy.close();
      await rm(root, { recursive: true, force: true });
    }
  },
  30_000,
);
