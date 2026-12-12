import { isObject, isString } from "effect/Predicate";
import { timingSafeEqual } from "node:crypto";
import { createServer, request } from "node:http";
import type { IncomingMessage, ServerResponse } from "node:http";
import { once } from "node:events";
import { setTimeout as sleep } from "node:timers/promises";
import type { Job } from "../model.js";

const origin = "http://127.0.0.1:8001";

const api = new Set([
  "/v1/models",
  "/v1/chat/completions",
  "/chat/completions",
  "/v1/messages",
  "/v1/completions",
  "/v1/embeddings",
  "/v1/messages/count_tokens",
  "/v1/images/generations",
  "/v1/videos/generations",
  "/slots",
  "/metrics",
  "/props",
  "/health",
]);

function authorized(req: IncomingMessage, key: string) {
  const given = Buffer.from(req.headers.authorization ?? "");
  const expected = Buffer.from("Bearer " + key);

  return given.length === expected.length && timingSafeEqual(given, expected);
}

export async function awaitEngine(job: Job) {
  const headers = { authorization: "Bearer " + job.api_key };
  const deadline = Date.now() + (job.start_timeout ?? 1800) * 1000;

  while (Date.now() < deadline) {
    const res = await fetch(origin + "/health", {
      headers,
      signal: AbortSignal.timeout(5000),
    }).catch(() => undefined);

    await res?.body?.cancel();

    if (res?.ok) {
      if (job.runtime === "vllm") {
        return job.key;
      }

      if (job.runtime !== "custom") {
        return;
      }

      const models = await fetch(origin + "/v1/models", {
        headers,
        signal: AbortSignal.timeout(5000),
      });

      if (!models.ok) {
        throw new Error("Custom engine did not list models");
      }

      const catalog: unknown = await models.json();

      const first: unknown =
        isObject(catalog) && Array.isArray(catalog.data) ? catalog.data[0] : undefined;

      const id = isObject(first) ? first.id : undefined;

      if (!isString(id) || !id) {
        throw new Error("Missing served model");
      }

      const warmup = await fetch(origin + "/v1/chat/completions", {
        headers: { ...headers, "content-type": "application/json" },
        method: "POST",
        body: JSON.stringify({
          model: id,
          messages: [{ role: "user", content: "Hello" }],
          max_tokens: 1,
        }),
        signal: AbortSignal.timeout(120_000),
      });

      const reply: unknown = warmup.ok ? await warmup.json() : null;

      if (!isObject(reply) || !Array.isArray(reply.choices) || !reply.choices.length) {
        throw new Error("Custom engine warmup failed");
      }

      return id;
    }

    await sleep(2000);
  }

  throw new Error("Model startup timed out");
}

function lateFailure(out: ServerResponse, sse: boolean, anthropic: boolean, status: number) {
  const error = JSON.stringify({
    type: "error",
    error: { type: "upstream_error", message: `Engine request failed (HTTP ${status})` },
  });

  if (!out.headersSent) {
    out.writeHead(status, { "content-type": "application/json" });
  } else if (sse) {
    out.end(anthropic ? `event: error\ndata: ${error}\n\n` : `data: ${error}\n\ndata: [DONE]\n\n`);

    return;
  }

  out.end(error);
}

async function forward(req: IncomingMessage, out: ServerResponse, job: Job, served?: string) {
  const path = req.url?.split("?")[0] ?? "";

  if (!authorized(req, job.api_key)) {
    return out.writeHead(401).end();
  }

  if (!api.has(path)) {
    return out.writeHead(404).end();
  }

  const buffers: Array<Buffer> = [];
  let size = 0;

  const chunks: AsyncIterable<Buffer> = req;

  for await (const part of chunks) {
    size += part.length;

    if (size > 128 * 1024 * 1024) {
      return out.writeHead(413).end();
    }

    buffers.push(part);
  }

  const raw = Buffer.concat(buffers);
  const payload: unknown = size ? JSON.parse(raw.toString()) : null;
  const hasBody = isObject(payload);
  const stream = hasBody && payload.stream === true;

  if (served && hasBody && payload.model) {
    payload.model = served;
  }

  const upstream = request(origin + req.url, {
    method: req.method,
    headers: { "content-type": "application/json", authorization: "Bearer " + job.api_key },
  });

  // Never cancel a slow prefill while sending keepalives. Media responses permit JSON whitespace.
  const beat = () => {
    if (!out.headersSent) {
      out.writeHead(200, { "content-type": stream ? "text/event-stream" : "application/json" });
    }

    out.write(stream ? ": prefill\n\n" : " ");
  };

  let timer: NodeJS.Timeout | undefined;

  const hold = setTimeout(() => {
    beat();
    timer = setInterval(beat, 5000);
  }, 15_000);

  function stop() {
    clearTimeout(hold);
    clearInterval(timer);
  }

  out.on("close", () => {
    stop();
    upstream.destroy();
  });
  upstream.on("error", () => {
    stop();

    if (!out.destroyed) {
      lateFailure(out, stream, path === "/v1/messages", 502);
    }
  });
  upstream.on("response", (response) => {
    stop();
    const status = response.statusCode ?? 502;

    if (!out.headersSent) {
      out.writeHead(status, {
        "content-type": response.headers["content-type"] ?? "application/json",
      });
    } else if (status >= 400) {
      response.resume();

      return lateFailure(out, stream, path === "/v1/messages", status);
    }

    response.on("error", () => out.destroy());
    response.pipe(out);
  });
  upstream.end(served && size ? JSON.stringify(payload) : raw);
}

export async function proxy(job: Job, served?: string) {
  const server = createServer((req, out) => {
    forward(req, out, job, served).catch(() => out.writeHead(400).end());
  });

  server.listen(8000, "127.0.0.1");
  await once(server, "listening");

  return server;
}
