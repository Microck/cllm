import { timingSafeEqual } from "node:crypto";
import { Clock, Effect, Predicate, Redacted, Stream } from "effect";
import type { HttpServerRequest } from "effect/http";
import { HttpServerResponse as Response } from "effect/http";
import type { Socket } from "effect/socket";
import { problem } from "./config.js";
import type { Settings } from "./config.js";
import { object, string } from "./protocol.js";

// The PyTorch shard uses network byte order. The first 28 bytes hold magic, UUID, sequence and step.
export function destination(bytes: Uint8Array, total: number, source?: number) {
  if (bytes.length < 64 || bytes.length > 32 * 1024 * 1024) {
    return;
  }

  const header = new DataView(bytes.buffer, bytes.byteOffset, 64);

  if (header.getUint32(0) !== 0x43_4c_4c_4d || header.getUint16(30) !== total) {
    return;
  }

  const stage = header.getUint16(28);

  if (stage >= total || (source !== undefined && stage !== source)) {
    return;
  }

  return (stage + 1) % total;
}

const coordinator = -1;

export function makeHub(started: number) {
  const peers = new Map<number, Socket.Writer>();

  let stages = 0,
    frames = 0,
    bytes = 0,
    url = "";

  const send = Effect.fn("swarm.send")(function* (stage: number, body: string | Uint8Array) {
    const target = peers.get(stage);

    if (!target) {
      return false;
    }

    return yield* target.write(body).pipe(Effect.timeout("10 seconds"), Effect.isSuccess);
  });

  const forward = Effect.fn("swarm.forward")(function* (packet: Uint8Array, source?: number) {
    const next = destination(packet, stages, source);

    if (next === undefined) {
      return;
    }

    if (next === 0) {
      yield* send(coordinator, packet);
    }

    if (!(yield* send(next, packet))) {
      return;
    }

    frames++;
    bytes += packet.length;

    return next;
  });

  const register = Effect.fn("swarm.register")(function* (
    req: HttpServerRequest.HttpServerRequest,
    id: string,
  ) {
    const count = Number(new URLSearchParams(req.url.split("?")[1]).get("total_stages"));
    const stage = id === "coordinator" ? coordinator : Number(id);

    if (stage !== coordinator) {
      if (
        !Number.isInteger(count) ||
        count < 2 ||
        count > 256 ||
        !Number.isInteger(stage) ||
        stage < 0 ||
        stage >= count
      ) {
        return yield* problem("Invalid stage number.");
      }

      if (stages && count !== stages) {
        return yield* problem("Stage count does not match the running cluster.", 409);
      }

      stages = count;
    }

    if (peers.has(stage)) {
      return yield* problem("This stage is already connected.", 409);
    }

    const socket = yield* req.upgrade;
    const writer = yield* socket.writer;
    peers.set(stage, writer);
    yield* Effect.addFinalizer(() =>
      Effect.sync(() => {
        if (peers.get(stage) === writer) {
          peers.delete(stage);
        }

        if (!peers.size) {
          stages = 0;
          url = "";
        }
      }),
    );
    yield* Stream.fromPull(Effect.map(socket.reader, (r) => r.pull)).pipe(
      Stream.runForEach((packet) => {
        if (stage === coordinator) {
          return send(0, packet);
        }

        return Predicate.isString(packet) ? Effect.void : forward(packet, stage);
      }),
      Effect.ignore,
    );

    return Response.empty();
  }, Effect.scoped);

  return Effect.fn("swarm.route")(function* (
    req: HttpServerRequest.HttpServerRequest,
    path: string,
    cfg: Settings["swarm"],
  ) {
    if (!cfg?.enabled || !cfg.hub_key) {
      return yield* problem("Swarm hub disabled.", 404);
    }

    const auth = Buffer.from(req.headers.authorization ?? "");
    const expected = Buffer.from("Bearer " + Redacted.value(cfg.hub_key));

    if (auth.length !== expected.length || !timingSafeEqual(auth, expected)) {
      return yield* problem("Invalid swarm key.", 401);
    }

    const json = Response.jsonUnsafe;

    if (path === "/swarm/ping") {
      return json({ status: "ok", timestamp: (yield* Clock.currentTimeMillis) / 1000 });
    }

    if (path === "/swarm/status") {
      const connected = [...peers.keys()].filter((k) => k !== coordinator).sort((a, b) => a - b);

      return json({
        uptime_seconds: ((yield* Clock.currentTimeMillis) - started) / 1000,
        total_stages: stages,
        connected_stages: connected,
        all_stages_ready: stages > 0 && connected.length === stages,
        coordinator_connected: peers.has(coordinator),
        frames_routed: frames,
        bytes_routed: bytes,
        stage0_url: url || null,
      });
    }

    if (path.startsWith("/swarm/ws/")) {
      return yield* register(req, path.slice(10));
    }

    if (req.method !== "POST") {
      return yield* problem("Unknown hub route.", 404);
    }

    if (path === "/swarm/route") {
      const body = new Uint8Array(yield* req.arrayBuffer);
      const next = yield* forward(body);

      if (next === undefined) {
        return yield* problem("No route for this frame.", 503);
      }

      return json({ status: "routed", next_stage: next, bytes: body.length });
    }

    const body = object(yield* req.json);

    if (path === "/swarm/tunnel" && Number(body.stage ?? 0) === 0) {
      url = string(body.url);

      return json({ status: "ok", stage0_url: url });
    }

    if (path === "/swarm/dispatch" && (yield* send(0, JSON.stringify(body)))) {
      return json({ status: "dispatched" });
    }

    return yield* problem("Stage 0 unavailable.", 503);
  });
}
