import { spawn } from "node:child_process";
import type { ChildProcess } from "node:child_process";
import { once } from "node:events";
import { readFileSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";
import { seal, topic } from "./channel.js";
import { Job } from "../model.js";
import { download, run, startEngine } from "./engine.js";
import { Option, Schema as S } from "effect";
import { awaitEngine, proxy } from "./proxy.js";

// A decode error can include the provider credentials in stdin.
const job = Option.getOrThrowWith(
  S.decodeOption(S.fromJsonString(Job))(readFileSync(0, "utf8")),
  () => new Error("Invalid cllm worker job"),
);

const started = Date.now();
let stage = "gpu";
let engine: ChildProcess | undefined;
let tunnel: ChildProcess | undefined;

async function announce(event: string, url?: string) {
  const secret = job.rendezvous_secret;

  const message = seal(
    secret,
    JSON.stringify({ event, url, account: job.account, stage, ts: Math.floor(Date.now() / 1000) }),
  );

  const gist = job.gist_id;

  const dest = gist
    ? `https://api.github.com/gists/${gist}`
    : `${job.ntfy_server}/${topic(secret)}`;

  const init = gist
    ? {
        method: "PATCH",
        headers: { authorization: "Bearer " + job.gist_token, "content-type": "application/json" },
        body: JSON.stringify({ files: { [`s-${job.account}.json`]: { content: message } } }),
      }
    : { method: "POST", body: message };

  const res = await fetch(dest, { ...init, signal: AbortSignal.timeout(12_000) }).catch(
    () => undefined,
  );

  await res?.body?.cancel();

  return res?.ok ?? false;
}

function terminate(code: number): never {
  tunnel?.kill();
  engine?.kill();
  process.exit(code);
}

process.once("SIGTERM", () => terminate(0));

process.once("SIGINT", () => terminate(0));

setTimeout(() => terminate(0), job.session_seconds * 1000);

async function connect() {
  const until = Date.now() + 300_000;

  for (let n = 0; Date.now() < until; n++) {
    const child = spawn(
      "./cloudflared",
      [
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        n % 2 ? "http2" : "quic",
        "--url",
        "http://127.0.0.1:8000",
      ],
      { stdio: ["ignore", "ignore", "pipe"] },
    );

    tunnel = child;
    const timeout = setTimeout(() => child.kill(), 45_000);

    try {
      let logs = "";

      for await (const chunk of child.stderr.iterator({ destroyOnReturn: false })) {
        logs = (logs + chunk).slice(-4096);
        const url = logs.match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com\b/)?.[0];

        if (url) {
          child.stderr.resume();

          return url;
        }
      }
    } finally {
      clearTimeout(timeout);
    }

    child.kill();
    await sleep(Math.min(60_000, 10_000 * 2 ** n));
  }

  throw new Error("Tunnel unavailable");
}

async function serve() {
  const served = await awaitEngine(job);
  await proxy(job, served);
  stage = "tunnel";
  await download(
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    "cloudflared",
  );
  await run("chmod", "+x", "cloudflared");
  const url = await connect();
  stage = "serving";

  while (!(await announce("ready", url))) {
    await sleep(10_000);
  }

  while (tunnel && tunnel.exitCode === null && tunnel.signalCode === null) {
    await sleep(90_000);
    await announce("alive", url);
  }

  throw new Error("Tunnel exited");
}

async function main() {
  await announce("boot");
  const gpus = await run("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader");
  const caps = gpus.split(/\r?\n/).map(Number);

  if (!caps.every((c) => c > 0)) {
    throw new Error("No GPU");
  }

  stage = job.build_only ? "build" : "engine";
  engine = await startEngine(job, caps);

  if (!engine) {
    if (!(await announce("built"))) {
      throw new Error("Build announcement failed");
    }

    return;
  }

  await Promise.race([
    serve(),
    once(engine, "exit").then(() => {
      throw new Error("Engine exited");
    }),
  ]);
}

try {
  await main();
  terminate(0);
} catch {
  process.stderr.write(
    `cllm failed during ${stage} after ${Math.floor((Date.now() - started) / 1000)}s\n`,
  );
  await announce("error");
  terminate(1);
}
