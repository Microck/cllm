import { recover } from "./providers.js";
import { clearSavedCooldown } from "./pool.js";
import { NodeRuntime, NodeServices } from "@effect/platform-node";
import { Console, Effect, Predicate, Layer, Schedule, Schema as S } from "effect";
import { SecureRandom } from "effect/crypto";
import { FetchHttpClient, HttpClient, HttpClientRequest as Request } from "effect/http";
import { once } from "node:events";
import { spawn } from "node:child_process";
import { openSync, closeSync } from "node:fs";
import { Home, problem } from "./config.js";
import type { Settings } from "./config.js";
import { object, string } from "./protocol.js";
import type { Json } from "./protocol.js";
import pkg from "../package.json" with { type: "json" };

export const version = pkg.version;

const platform = Layer.mergeAll(
  NodeServices.layer,
  SecureRandom.layerWebCrypto,
  FetchHttpClient.layer,
);

export const runtime = Home.layer.pipe(Layer.provideMerge(platform));

export function main<E>(program: Effect.Effect<unknown, E, Layer.Success<typeof runtime>>) {
  NodeRuntime.runMain(
    program.pipe(
      Effect.provide(runtime),
      Effect.catch((error) =>
        Effect.gen(function* () {
          if (Predicate.hasProperty(error, "message")) {
            yield* Console.error(`cllm: ${String(error.message)}`);
          }

          process.exitCode = 1;
        }),
      ),
    ),
  );
}

export type RequestBody = Readonly<Record<string, S.Json | undefined>>;

export const request = Effect.fn("gateway.request")(function* ({
  cfg,
  path,
  body,
  timeout = 10,
  probe,
}: {
  cfg: Settings;
  path: string;
  body?: RequestBody;
  timeout?: number;
  probe?: string;
}) {
  const url = cfg.base + path;

  const req =
    body === undefined ? Request.get(url) : Request.post(url).pipe(Request.bodyJsonUnsafe(body));

  const { status, reply } = yield* HttpClient.execute(
    probe ? Request.setHeader(req, "x-cllm-probe", probe) : req,
  ).pipe(
    Effect.mapError(() => problem("Relay unavailable. Run cllm serve.", 503, "offline")),
    Effect.flatMap((res) =>
      res.json.pipe(
        Effect.mapBoth({
          onSuccess: (reply) => ({ status: res.status, reply: object(reply) }),
          onFailure: () => problem("Expected a JSON response from cllm.", 502),
        }),
      ),
    ),
    Effect.timeoutOrElse({
      duration: `${timeout} seconds`,
      orElse: () =>
        Effect.fail(problem("Relay request timed out. Check cllm status.", 504, "timeout")),
    }),
  );

  if (status >= 400) {
    return yield* problem(string(object(reply.error).message) || `HTTP ${status}`, status);
  }

  return reply;
});

export const online = Effect.fn("gateway.online")(
  function* (cfg: Settings) {
    return (yield* request({ cfg, path: "/__relay/health", timeout: 3 })).ok === true;
  },
  Effect.orElseSucceed(() => false),
);

export const ensure = Effect.fn("gateway.ensure")(function* (cfg: Settings, wait = 30) {
  if (yield* online(cfg)) {
    return;
  }

  const home = yield* Home;
  const script = home.asset("dist", "cli.js");
  const log = home.file("logs", "serve.log");
  // The daemon must outlive this CLI invocation. All provider jobs belong to its Effect scope.
  yield* Effect.tryPromise({
    try: async () => {
      const fd = openSync(log, "a", 0o600);

      try {
        const child = spawn(process.execPath, [script, "serve"], {
          detached: true,
          windowsHide: true,
          stdio: ["ignore", fd, fd],
        });

        await once(child, "spawn");
        child.unref();
      } finally {
        closeSync(fd);
      }
    },
    catch: () => problem(`Cannot start the relay. Check ${log}`),
  });
  yield* online(cfg).pipe(
    Effect.repeat({ until: Boolean, schedule: Schedule.spaced("250 millis") }),
    Effect.timeout(`${wait} seconds`),
    Effect.mapError(() => problem(`Relay startup timed out. Check ${log}`)),
  );
});

export const showStatus = Effect.fn("gateway.status")(function* (cfg: Settings, asJson: boolean) {
  let state: Json;

  if (yield* online(cfg)) {
    state = yield* request({ cfg, path: "/__relay/status" });
  } else {
    state = {
      backends: [],
      pending: [],
      local_fallback: {
        enabled: cfg.local_fallback?.enabled ?? false,
        url: cfg.local_fallback?.enabled ? (cfg.local_fallback.url ?? null) : null,
        up: null,
      },
    };
  }

  if (asJson) {
    return yield* Console.log(JSON.stringify(state));
  }

  yield* Console.log("=== cllm status ===");

  const { backends, pending, cooldowns } = yield* S.decodeUnknownEffect(
    S.Struct({
      backends: S.Array(S.JsonObject),
      pending: S.Array(S.JsonObject),
      cooldowns: S.optionalKey(S.Array(S.JsonObject)),
    }),
  )(state);

  if (!backends.length && !pending.length) {
    yield* Console.log("No active or pending GPUs.");
  }

  for (const b of backends) {
    yield* Console.log(
      `${b.account}  ${b.model}  ${b.healthy ? "HEALTHY" : "UNREACHABLE"}  ${b.left_s}s left`,
    );
  }

  for (const p of pending) {
    yield* Console.log(`PENDING ${p.account}  ${p.model}  ${p.status}`);
  }

  for (const c of cooldowns ?? []) {
    yield* Console.log(
      `COOLDOWN ${c.account}  ${Math.ceil(Number(c.left_s) / 60)}m left (${c.failures} failures; run cllm reset to clear)`,
    );
  }

  if (object(state.local_fallback).enabled) {
    yield* Console.log("Local fallback", object(state.local_fallback).up ? "up" : "unavailable");
  }
});

export const manage = Effect.fn("gateway.manage")(function* (
  cfg: Settings,
  input: RequestBody,
  wait: boolean,
) {
  if (input.action === "down" && !(yield* online(cfg))) {
    return yield* Console.log(
      JSON.stringify({ stopped: yield* recover({ config: cfg, name: string(input.account) }) }),
    );
  }

  if (input.action === "reset" && !(yield* online(cfg))) {
    return yield* Console.log(
      JSON.stringify({ cleared: yield* clearSavedCooldown(string(input.account) || undefined) }),
    );
  }

  yield* ensure(cfg);
  const result = yield* request({ cfg, path: "/__relay/control", body: input, timeout: 360 });
  yield* Console.log(JSON.stringify(result));

  if (!wait || !Array.isArray(result.launched) || !result.launched.length) {
    return;
  }

  const accounts = new Set(result.launched);

  const check = Effect.gen(function* () {
    const snapshot = yield* request({ cfg, path: "/admin/api/state" });
    const running = yield* S.decodeUnknownEffect(S.Array(S.JsonObject))(snapshot.pool);
    const pending = yield* S.decodeUnknownEffect(S.Array(S.JsonObject))(snapshot.pending);

    for (const b of running) {
      accounts.delete(b.account);
    }

    if (accounts.size > pending.filter((b) => accounts.has(b.account)).length) {
      return yield* problem("Launch failed. Check cllm kstatus and the relay log.");
    }

    return !accounts.size;
  });

  yield* check.pipe(
    Effect.repeat({ until: Boolean, schedule: Schedule.spaced("3 seconds") }),
    Effect.timeout("45 minutes"),
  );
  yield* Console.log("Ready.");
});
