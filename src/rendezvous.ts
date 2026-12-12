import { topic, unseal } from "./worker/channel.js";
import { Effect, Option, Redacted, Schema as S } from "effect";
import {
  HttpClient,
  HttpClientRequest as Request,
  HttpClientResponse as Response,
} from "effect/http";
import { problem } from "./config.js";
import type { Settings } from "./config.js";

const Announcement = S.Struct({
  ts: S.Finite,
  account: S.String,
  event: S.String,
  url: S.optionalKey(S.String),
  stage: S.optionalKey(S.String),
});

const parseEvent = S.decodeUnknownOption(S.fromJsonString(Announcement));
const parseRow = S.decodeUnknownOption(S.fromJsonString(S.Struct({ message: S.String })));

const Gist = S.Struct({
  files: S.Record(S.String, S.Struct({ content: S.optionalKey(S.String) })),
});

export const latest = Effect.fn("rendezvous.latest")(function* ({
  cfg,
  account,
  since,
  channel,
}: {
  cfg: Settings;
  account: string;
  since: number;
  channel: Redacted.Redacted<string>;
}) {
  const secret = Redacted.value(channel);
  const events: Array<string> = [];

  if (cfg.rendezvous === "gist") {
    if (!cfg.gist_token || !cfg.gist_id) {
      return yield* problem("Missing gist configuration");
    }

    const response = yield* HttpClient.execute(
      Request.get(`https://api.github.com/gists/${cfg.gist_id}`).pipe(
        Request.bearerToken(cfg.gist_token),
      ),
    );

    const gist = yield* Response.schemaBodyJson(Gist)(yield* Response.filterStatusOk(response));
    const row = gist.files[`s-${account}.json`]?.content;

    if (row) {
      events.push(unseal(secret, row) ?? "");
    }
  } else {
    const server = cfg.ntfy_server;
    const response = yield* HttpClient.get(`${server}/${topic(secret)}/json?poll=1&since=${since}`);
    const text = yield* (yield* Response.filterStatusOk(response)).text;

    for (const line of text.split("\n")) {
      const row = parseRow(line);

      if (Option.isNone(row)) {
        continue;
      }

      const event = unseal(secret, row.value.message);

      if (event) {
        events.push(event);
      }
    }
  }

  return events
    .flatMap((line) => Option.toArray(parseEvent(line)))
    .filter((e) => e.account === account && e.ts >= since)
    .sort((a, b) => b.ts - a.ts)[0];
}, Effect.timeout("20 seconds"));
