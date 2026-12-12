import { makeHub } from "./swarm.js";
import { adaptImages } from "./vision.js";
import { timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { NodeHttpServer } from "@effect/platform-node";
import {
  Clock,
  Exit,
  Fiber,
  Deferred,
  Effect,
  FileSystem,
  Layer,
  Option,
  Redacted,
  Schedule,
  Schema as S,
  Stream,
} from "effect";
import {
  HttpClient,
  HttpClientRequest as Request,
  HttpServer,
  HttpServerRequest,
  HttpServerResponse as Response,
} from "effect/http";
import { restrictedKeys, Home, problem } from "./config.js";
import type { Model, Settings, Problem } from "./config.js";
import { makeFleet, rpc } from "./agents.js";
import type { Fleet } from "./agents.js";
import { benchIdle } from "./speed.js";
import { Control, Pool } from "./pool.js";
import { nowSeconds, resolveRequest } from "./scheduler.js";
import type { Endpoint } from "./scheduler.js";
import {
  affinity,
  isJsonArray,
  asStream,
  contextMessage,
  done,
  events,
  frame,
  object,
  readObject,
  Reply,
  streamError,
  string,
} from "./protocol.js";
import type { Json } from "./protocol.js";

const localNames = new Set(["127.0.0.1", "localhost", "::1", "[::1]", "::ffff:127.0.0.1"]);

const forwarded = [
  "x-forwarded-for",
  "x-real-ip",
  "forwarded",
  "cf-connecting-ip",
  "cf-ray",
  "x-forwarded-host",
  "true-client-ip",
];

function denied(req: HttpServerRequest.HttpServerRequest, cfg: Settings, path: string) {
  const headers = req.headers;

  const local =
    localNames.has(Option.getOrElse(req.peerAddress, () => "")) &&
    !forwarded.some((h) => h in headers);

  const publicRoute = path.startsWith("/v1/") || path === "/v1" || path === "/health";

  if (!local) {
    const key = cfg.gateway_api_key ? Redacted.value(cfg.gateway_api_key).trim() : "";

    if (!publicRoute || restrictedKeys.has(key)) {
      return problem("Remote access is disabled for this endpoint.", 403, "forbidden");
    }

    const token = headers.authorization?.replace(/^Bearer\s+/i, "") ?? headers["x-api-key"] ?? "";
    const bytes = Buffer.from(token);

    if (bytes.length !== Buffer.byteLength(key) || !timingSafeEqual(bytes, Buffer.from(key))) {
      return problem("Missing or invalid gateway API key.", 401, "authentication_error");
    }
  } else {
    return localAccess(req, cfg);
  }
}

function localAccess(req: HttpServerRequest.HttpServerRequest, cfg: Settings) {
  const headers = req.headers;
  const allowed = (host: string) => localNames.has(host) || cfg.allowed_hosts?.includes(host);
  const host = URL.parse(`http://${headers.host}`)?.hostname;

  if (
    !host ||
    !allowed(host) ||
    (headers.origin && !allowed(URL.parse(headers.origin)?.hostname ?? ""))
  ) {
    return problem("Untrusted Host or Origin.", 403, "forbidden");
  }

  if (req.method !== "GET" && headers["sec-fetch-site"] === "cross-site") {
    return problem("Cross-site request denied.", 403, "forbidden");
  }
}

const json = Response.jsonUnsafe;

function failure(e: Problem, anthropic: boolean) {
  return json(
    { type: anthropic ? "error" : undefined, error: { message: e.message, type: e.code } },
    { status: e.status },
  );
}

const clientNames = new Map(
  Object.entries({
    "cllm-bench": "cllm bench",
    claude: "Claude Code",
    opencode: "opencode",
    codex: "Codex",
    cursor: "Cursor",
    gemini: "Gemini CLI",
    antigravity: "Antigravity",
  }),
);

const logRequest = Effect.fn("relay.log")(
  function* (
    reply: Reply,
    model: Model,
    endpoint: Endpoint,
    ua: string,
    start: number,
    status: number,
  ) {
    const home = yield* Home;
    const fs = yield* FileSystem.FileSystem;
    const now = yield* Clock.currentTimeMillis;
    const client = [...clientNames].find(([name]) => ua.toLowerCase().includes(name))?.[1] ?? "API";
    const seconds = (now - reply.first) / 1000;
    const tps = reply.first && seconds > 0 && reply.output > 1 ? (reply.output - 1) / seconds : 0;

    const entry = {
      ts: Math.floor(now / 1000),
      client,
      model: model.key,
      gpu: endpoint.gpu,
      backend: endpoint.label,
      status,
      ms: now - start,
      ttft_ms: reply.first ? reply.first - start : null,
      prompt_n: reply.prompt,
      cached: reply.cached,
      out: reply.output,
      gen_tps: reply.timings.predicted_per_second ?? Math.round(tps * 10) / 10,
      prompt_tps: reply.timings.prompt_per_second ?? null,
      loop_cut: reply.cut,
      thinking_chars: reply.thinkingChars,
      answer_chars: reply.answerChars,
    };

    yield* fs.writeFileString(home.file("logs", "requests.jsonl"), JSON.stringify(entry) + "\n", {
      flag: "a",
      mode: 0o600,
    });
  },
  Effect.catch(() => Effect.logWarning("Could not write request metrics")),
);

const modelPaths = new Set(["/v1/chat/completions", "/chat/completions", "/v1/messages"]);

const kindFor = (path: string) =>
  path === "/v1/images/generations"
    ? "image"
    : path === "/v1/videos/generations"
      ? "video"
      : "chat";

const readBody = Effect.fn("relay.readBody")(
  function* (req: HttpServerRequest.HttpServerRequest) {
    return yield* S.decodeUnknownEffect(S.JsonObject)(yield* req.json);
  },
  Effect.mapError(() => problem("Expected a JSON object.")),
);

const open = Effect.fn("relay.open")(function* (input: {
  path: string;
  payload: Json;
  model: Model;
  key: string;
  pin?: string;
  ua: string;
  query: string;
}) {
  const { path, payload, model, key, pin, ua, query } = input;
  const pool = yield* Pool;
  const start = yield* Clock.currentTimeMillis;
  const reply = new Reply();
  const anthropic = path === "/v1/messages";
  const chat = modelPaths.has(path);
  const body = JSON.stringify(chat ? asStream(payload, anthropic) : payload);

  if (key) {
    yield* pool.lock(key);
  }

  const endpoint = yield* pool.admit({ model, key, big: body.length > 4000, pin });
  const dest = endpoint.url + path + query;
  let req = Request.post(dest).pipe(Request.bodyText(body, "application/json"));

  if (endpoint.key) {
    req = Request.bearerToken(req, endpoint.key);
  }

  const res = yield* HttpClient.execute(req).pipe(
    Effect.timeout("30 minutes"),
    Effect.orElseSucceed(() => undefined),
  );

  if (!res || [502, 503, 504, 524, 530].includes(res.status)) {
    endpoint.unavailableUntil = nowSeconds() + 30;

    if (res) {
      yield* res.text.pipe(Effect.orElseSucceed(() => ""));
    }

    // A lost response does not imply the backend rejected this generation.
    yield* logRequest(reply, model, endpoint, ua, start, res?.status ?? 502);

    return yield* problem("Model backend is unreachable.", res?.status ?? 502, "all_down");
  }

  if (res.status >= 400) {
    const text = yield* res.text.pipe(
      Effect.mapError(() => problem("Could not read the upstream error.", 502)),
    );

    yield* logRequest(reply, model, endpoint, ua, start, res.status);

    const decoded = yield* readObject(text).pipe(Effect.option);

    const message = Option.isSome(decoded)
      ? string(object(decoded.value.error).message) || text
      : text;

    const detail = anthropic ? contextMessage(message) : message;

    return yield* problem(
      detail,
      res.status,
      detail.includes("prompt is too long") ? "invalid_request_error" : "upstream_error",
    );
  }

  if (key) {
    pool.remember(key, path, payload);
  }

  yield* Effect.addFinalizer((exit) =>
    logRequest(reply, model, endpoint, ua, start, Exit.isSuccess(exit) ? res.status : 499),
  );

  return { res, endpoint, reply, anthropic };
});

function chunks(
  { res, reply, anthropic }: Effect.Success<ReturnType<typeof open>>,
  model: string,
  collect: boolean,
) {
  return events(res.stream).pipe(
    Stream.mapError(() => problem("The model stream ended unexpectedly.", 502)),
    Stream.mapEffect((event) =>
      Effect.gen(function* () {
        if (event === null) {
          return done;
        }

        if (event.error) {
          return yield* problem(
            contextMessage(string(object(event.error).message) || JSON.stringify(event.error)),
            502,
          );
        }

        reply.observe(event, yield* Clock.currentTimeMillis, collect);

        const chunk = anthropic
          ? event.type === "message_start"
            ? { ...event, message: { ...object(event.message), model } }
            : event
          : { ...event, model };

        return collect
          ? ""
          : frame(chunk, anthropic ? string(event.type) : "") +
              (reply.cut ? reply.finishStream(anthropic, model) : "");
      }),
    ),
    Stream.takeUntil((s) => s === done || reply.cut),
  );
}

const proxy = Effect.fn("relay.proxy")(function* (
  req: HttpServerRequest.HttpServerRequest,
  path: string,
  query: string,
) {
  const pool = yield* Pool;
  yield* pool.refresh();
  const original = yield* readBody(req);
  const kind = kindFor(path);
  const requested = string(original.model).replace(/^cllm\//, "");

  const name = resolveRequest(
    requested,
    kind,
    pool.settings,
    pool.models,
    pool.running().map((b) => b.model.key),
  );

  const model = name ? pool.models.get(name) : undefined;

  if (!model || model.kind !== kind) {
    return yield* problem(
      `No ${kind} model matching '${requested}'. Run cllm models.`,
      400,
      "model_not_found",
    );
  }

  if (!pool.canServe(model)) {
    return yield* problem("No account for this model. Run cllm init.", 503, "no_account");
  }

  const payload = kind === "chat" && !model.mmproj ? yield* adaptImages(original) : original;
  const pin = req.headers["x-cllm-backend"];
  const session = kind === "chat" && !pin && !req.headers["x-cllm-probe"] ? affinity(payload) : "";
  const key = session ? model.key + ":" + session : "";
  const input = { path, payload, model, key, pin, query, ua: req.headers["user-agent"] ?? "" };
  const anthropic = path === "/v1/messages";

  if (payload.stream === true && modelPaths.has(path)) {
    // Preserve fast HTTP errors. If admission takes longer, keep the same fiber alive while sending heartbeats.
    const pending = yield* Effect.forkScoped(open(input));
    const early = yield* Fiber.join(pending).pipe(Effect.timeoutOption("2 seconds"));

    const stream = Stream.unwrap(
      Fiber.join(pending).pipe(Effect.map((up) => chunks(up, model.key, false))),
    ).pipe(
      Stream.merge(
        Stream.fromSchedule(Schedule.spaced("5 seconds")).pipe(
          Stream.map(() => ": keep-alive\n\n"),
        ),
        { haltStrategy: "left" },
      ),
      Stream.catchTag("Problem", (e) => Stream.make(streamError(anthropic, e.message))),
      Stream.encodeText,
    );

    return Response.stream(stream, {
      contentType: "text/event-stream",
      headers: {
        "cache-control": "no-cache",
        "x-cllm-backend": Option.isSome(early) ? early.value.endpoint.label : "queued",
      },
    });
  }

  const up = yield* open(input);
  const headers = { "x-cllm-backend": up.endpoint.label };

  if (!modelPaths.has(path)) {
    return Response.stream(up.res.stream, {
      headers,
      contentType: up.res.headers["content-type"] ?? "application/json",
      status: up.res.status,
    });
  }

  if (!up.res.headers["content-type"]?.includes("text/event-stream")) {
    const result = yield* up.res.json.pipe(
      Effect.mapError(() => problem("Invalid model response.", 502)),
    );

    return json({ ...object(result), model: model.key }, { headers });
  }

  yield* Stream.runDrain(chunks(up, model.key, true));

  return json(yield* up.reply.json(model.key, anthropic), { headers });
});

const commands = Effect.fn("relay.post")(function* (
  req: HttpServerRequest.HttpServerRequest,
  path: string,
  stop: Deferred.Deferred<void>,
) {
  const pool = yield* Pool;

  if (req.method === "POST") {
    if (path === "/__relay/shutdown") {
      yield* Deferred.succeed(stop, undefined);

      return json({ ok: true });
    }

    if (path === "/__relay/control") {
      const input = yield* S.decodeUnknownEffect(Control)(yield* readBody(req)).pipe(
        Effect.mapError(() => problem("Invalid pool action")),
      );

      yield* pool.refresh();

      return json(yield* pool.control(input));
    }

    if (
      modelPaths.has(path) ||
      kindFor(path) !== "chat" ||
      path === "/v1/messages/count_tokens" ||
      path === "/v1/completions" ||
      path === "/v1/embeddings"
    ) {
      return yield* proxy(req, path, req.url.slice(path.length));
    }
  }

  return yield* problem("Unknown endpoint.", 404, "not_found");
});

const info = Effect.fn("relay.info")(function* (path: string) {
  const pool = yield* Pool;

  switch (path) {
    case "/":
      return json({ name: "cllm", openai_api: "/v1", anthropic_api: "/v1/messages", mcp: "/mcp" });
    case "/health":
    case "/__relay/health":
      return json({
        ok: true,
        inflight: pool.running().reduce((n, b) => n + (b.endpoint?.inflight ?? 0), 0),
      });
    case "/__relay/demand":
      return json(pool.sessions());
    case "/__relay/status":
      return json(yield* pool.status());
    case "/admin/api/state":
      return json(pool.snapshot());
    case "/v1/models":
      return json({
        object: "list",
        data: ["cllm", ...pool.models.keys()].map((id) => ({
          id,
          object: "model",
          owned_by: "cllm",
        })),
      });
  }

  return yield* problem("Unknown endpoint.", 404, "not_found");
});

const agentRoute = Effect.fn("relay.agents")(function* ({
  fleet,
  req,
  path,
}: {
  fleet: Fleet;
  req: HttpServerRequest.HttpServerRequest;
  path: string;
}) {
  const [, , , , id, action] = path.split("/");

  if (req.method === "GET" && !id) {
    const status = new URLSearchParams(req.url.split("?")[1]).get("status") ?? undefined;

    return json(yield* fleet.list_subagents({ status }));
  }

  if (req.method === "POST" && id === "spawn") {
    return json(yield* fleet.spawn_harness_subagent(yield* readBody(req)));
  }

  if (id && req.method === "POST" && action === "cancel") {
    return json(yield* fleet.cancel_subagent({ id }));
  }

  if (id && req.method === "GET" && !action) {
    return json(yield* fleet.get_subagent_status({ id }));
  }

  return yield* problem("Unknown subagent route.", 404);
});

const route = Effect.fn("relay.request")(function* (
  stop: Deferred.Deferred<void>,
  fleet: Fleet,
  hub: ReturnType<typeof makeHub>,
) {
  const req = yield* HttpServerRequest.HttpServerRequest;
  const pool = yield* Pool;
  const path = req.url.split("?")[0] ?? "/";

  if (path.startsWith("/swarm/")) {
    return yield* hub(req, path, pool.settings.swarm);
  }

  const deniedRequest = denied(req, pool.settings, path);

  if (deniedRequest) {
    return yield* deniedRequest;
  }

  if (
    req.method === "POST" &&
    (path.startsWith("/admin/") || path === "/mcp") &&
    !req.headers["content-type"]?.startsWith("application/json")
  ) {
    return yield* problem("Expected application/json.", 415);
  }

  if (path === "/mcp" && req.method === "POST") {
    const input = yield* req.json.pipe(
      Effect.mapError(() => problem("Expected a JSON-RPC message.")),
    );

    const batch = isJsonArray(input);

    const replies = yield* Effect.forEach(batch ? input : [input], (m) => rpc(fleet, object(m)), {
      concurrency: 1,
    });

    const messages = replies.filter((m) => m !== undefined);

    return messages.length ? json(batch ? messages : messages[0]) : Response.empty({ status: 204 });
  }

  if (path === "/admin/api/subagents" || path.startsWith("/admin/api/subagents/")) {
    return yield* agentRoute({ fleet, req, path });
  }

  if (req.method === "GET") {
    return yield* info(path);
  }

  return yield* commands(req, path, stop);
});

export const serve = Effect.fn("relay.serve")(function* (supervise: boolean) {
  const pool = yield* Pool;
  const stop = yield* Deferred.make<void>();
  const fleet = yield* makeFleet;

  const hub = makeHub(yield* Clock.currentTimeMillis);

  const handler = route(stop, fleet, hub).pipe(
    Effect.catchTag("Problem", (e) =>
      Effect.map(HttpServerRequest.HttpServerRequest, (req) =>
        failure(e, req.url.startsWith("/v1/messages")),
      ),
    ),
    Effect.orElseSucceed(() =>
      json({ error: { message: "Could not process request" } }, { status: 500 }),
    ),
  );

  if (supervise) {
    yield* pool.control({ action: "watch" });
  }

  yield* HttpServer.serveEffect(handler);

  const pass = pool.refresh().pipe(
    Effect.catch(() =>
      Effect.logWarning("Invalid configuration. Keeping the last valid settings."),
    ),
    Effect.andThen(pool.tick()),
  );

  yield* pass.pipe(Effect.repeat(Schedule.spaced("5 seconds")), Effect.forkScoped);
  yield* benchIdle().pipe(
    Effect.catch(() => Effect.logError("Queued benchmark failed.")),
    Effect.repeat(Schedule.spaced("15 seconds")),
    Effect.forkScoped,
  );
  yield* HttpServer.logAddress;
  yield* Deferred.await(stop);
});

export const serverLayer = (cfg: Settings) =>
  Layer.merge(
    Pool.layer,
    NodeHttpServer.layerServer(() => createServer(), {
      host: cfg.relay_host,
      port: cfg.relay_port,
    }),
  );
