import { Effect, Predicate, Schema as S, Stream } from "effect";
import { createHash } from "node:crypto";
import { problem } from "./config.js";

export type Json = { [key: string]: S.Json };

function isObject(value: S.Json | undefined): value is Json {
  return Predicate.isObject(value);
}

export const object = (value: S.Json | undefined): Json => (isObject(value) ? value : {});

export const isJsonArray = (value: S.Json | undefined): value is ReadonlyArray<S.Json> =>
  Array.isArray(value);

export const array = (value: S.Json | undefined): ReadonlyArray<S.Json> =>
  isJsonArray(value) ? value : [];

export const string = (value: S.Json | undefined) => (Predicate.isString(value) ? value : "");
export const readObject = S.decodeUnknownEffect(S.fromJsonString(S.JsonObject));

export const contextMessage = (message: string) =>
  message.replace(
    /request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)[^"]*/,
    "prompt is too long: $1 tokens > $2 maximum",
  );

export function affinity(body: Json) {
  const meta = object(body.metadata);
  const messages = array(body.messages);
  const firstUser = messages.findIndex((m) => object(m).role === "user");

  if (!meta.user_id && !messages.length && !body.system) {
    return "";
  }

  const opening = meta.user_id
    ? [meta.user_id, meta.subagent_id ?? meta.agent_id]
    : [
        body.system,
        ...messages
          .slice(0, firstUser < 0 ? messages.length : firstUser + 1)
          .map((m) => object(m).content),
      ];

  return createHash("sha256").update(JSON.stringify(opening)).digest("hex").slice(0, 24);
}

const budgets = new Map(
  Object.entries({
    off: 0,
    none: 0,
    minimal: 1024,
    low: 2048,
    medium: 6144,
    high: 16_384,
    xhigh: 28_672,
    max: -1,
  }),
);

function thinking(body: Json, anthropic: boolean) {
  if (
    !anthropic &&
    (!body.reasoning_effort ||
      "thinking_budget_tokens" in body ||
      "reasoning_budget_tokens" in body)
  ) {
    return {};
  }

  const explicit = object(body.thinking);

  if (explicit.type === "enabled" && explicit.budget_tokens) {
    return {};
  }

  const effort = anthropic ? object(body.output_config).effort : body.reasoning_effort;
  const limit = Number(body.max_tokens ?? body.max_completion_tokens);
  const requested = budgets.get(string(effort).toLowerCase()) ?? 16_384;
  const room = Math.max(limit - 4096, Math.floor(limit / 2));

  const budget = limit
    ? limit < 1024
      ? 0
      : Math.min(room, requested < 0 ? room : requested)
    : requested;

  if (explicit.type === "disabled" || budget === 0) {
    return {
      chat_template_kwargs: { ...object(body.chat_template_kwargs), enable_thinking: false },
    };
  }

  if (budget < 0) {
    return {};
  }

  return anthropic
    ? { thinking: { type: "enabled", budget_tokens: budget } }
    : { reasoning_budget_tokens: budget };
}

export function asStream(body: Json, anthropic: boolean) {
  const options: Json = anthropic
    ? {}
    : { stream_options: { ...object(body.stream_options), include_usage: true } };

  const out: Mutable = {};
  Object.assign(out, body, thinking(body, anthropic), options, { stream: true });

  if (["off", "none"].includes(string(body.reasoning_effort))) {
    delete out.reasoning_effort;
  }

  out.chat_template_kwargs = { preserve_thinking: true, ...object(out.chat_template_kwargs) };

  return out;
}

// Check the shortest period first. Long runs of punctuation and table padding are common in source code.
export function repeating(text: string) {
  if (text.length < 1200) {
    return false;
  }

  for (let period = 1; period <= Math.min(1500, text.length / 8); period++) {
    const span = Math.max(1200, period * 8);
    let i = text.length - 1;

    while (i >= text.length - span + period && text[i] === text[i - period]) {
      i--;
    }

    if (i < text.length - span + period) {
      return period >= 20;
    }
  }

  return false;
}

export const frame = (body: Json, event = "") =>
  (event ? `event: ${event}\n` : "") + `data: ${JSON.stringify(body)}\n\n`;

export const done = "data: [DONE]\n\n";

export function streamError(anthropic: boolean, message: string) {
  const type = message.includes("prompt is too long")
    ? "invalid_request_error"
    : "overloaded_error";

  return anthropic
    ? frame({ type: "error", error: { message, type } }, "error")
    : frame({ error: { message, type: "cllm" } }) + done;
}

export function events<E>(stream: Stream.Stream<Uint8Array, E>) {
  let fields: Array<string> = [];

  return stream.pipe(
    Stream.decodeText(),
    Stream.splitLines,
    Stream.concat(Stream.make("")),
    Stream.map((line) => {
      if (line.startsWith("data:")) {
        fields.push(line.slice(5).trimStart());
      }

      if (line !== "" || !fields.length) {
        return "";
      }

      const data = fields.join("\n");
      fields = [];

      return data;
    }),
    Stream.filter((s) => s !== ""),
    Stream.mapEffect((data) =>
      data === "[DONE]"
        ? Effect.succeed(null)
        : readObject(data).pipe(
            Effect.mapError(() => problem("Malformed event from model", 502, "upstream_error")),
          ),
    ),
  );
}

type Mutable = Record<string, S.Json>;

type Block = { content: Mutable; partial: string };

type Choice = {
  role: string;
  text: string;
  reasoning: string;
  finish: S.Json;
  tools: Map<number, { id: string; name: string; args: string }>;
};

export class Reply {
  private message: Mutable = {};
  private readonly blocks = new Map<number, Block>();
  private readonly choices = new Map<number, Choice>();
  private tail = "";
  private unchecked = 0;
  private openBlock: number | undefined;
  cut = false;
  first = 0;
  output = 0;
  prompt = 0;
  cached = 0;
  timings: Json = {};
  usage: Json = {};
  thinkingChars = 0;
  answerChars = 0;

  private chat(chunk: Json) {
    for (const k of ["id", "created", "system_fingerprint"]) {
      if (chunk[k] !== undefined) {
        this.message[k] = chunk[k];
      }
    }

    for (const item of array(chunk.choices)) {
      const choice = object(item),
        index = Number(choice.index ?? 0),
        delta = object(choice.delta);

      const current: Choice = this.choices.get(index) ?? {
        role: "assistant",
        text: "",
        reasoning: "",
        finish: null,
        tools: new Map(),
      };

      current.role = string(delta.role) || current.role;
      current.text += string(delta.content);
      current.reasoning += string(delta.reasoning_content ?? delta.reasoning);
      current.finish = choice.finish_reason ?? current.finish;

      for (const call of array(delta.tool_calls)) {
        const tool = object(call),
          i = Number(tool.index ?? 0),
          fn = object(tool.function);

        const part = current.tools.get(i) ?? { id: "", name: "", args: "" };
        part.id += string(tool.id);
        part.name += string(fn.name);
        part.args += string(fn.arguments);
        current.tools.set(i, part);
      }

      this.choices.set(index, current);
    }
  }

  private anthropic(event: Json) {
    const idx = Number(event.index ?? 0);
    const block = this.blocks.get(idx);

    switch (string(event.type)) {
      case "message_start":
        this.message = { ...object(event.message) };
        break;
      case "message_delta":
        Object.assign(this.message, object(event.delta));
        break;
      case "content_block_start":
        this.openBlock = idx;
        this.blocks.set(idx, { content: { ...object(event.content_block) }, partial: "" });
        break;
      case "content_block_delta": {
        if (!block) {
          break;
        }

        const delta = object(event.delta);

        for (const key of ["text", "thinking", "signature"]) {
          if (Predicate.isString(delta[key])) {
            block.content[key] = string(block.content[key]) + delta[key];
          }
        }

        block.partial += string(delta.partial_json);
        break;
      }

      case "content_block_stop":
        this.openBlock = undefined;
    }
  }

  observe(chunk: Json, now: number, collect: boolean) {
    const msg = object(chunk.message);
    const delta = chunk.type ? object(chunk.delta) : object(object(array(chunk.choices)[0]).delta);
    const answer = string(delta.content ?? delta.text ?? delta.partial_json);
    const reasoning = string(delta.thinking ?? delta.reasoning_content ?? delta.reasoning);

    if ((answer || reasoning) && !this.first) {
      this.first = now;
    }

    this.thinkingChars += reasoning.length;
    this.answerChars += answer.length;
    this.measure(chunk, msg);
    this.guardLoop(reasoning + answer);

    if (collect) {
      if (chunk.type) {
        this.anthropic(chunk);
      } else {
        this.chat(chunk);
      }
    } else if (chunk.type === "content_block_start") {
      this.openBlock = Number(chunk.index);
    } else if (chunk.type === "content_block_stop") {
      this.openBlock = undefined;
    }
  }

  private measure(chunk: Json, msg: Json) {
    this.usage = { ...this.usage, ...object(msg.usage), ...object(chunk.usage) };
    this.timings = { ...this.timings, ...object(chunk.timings) };
    this.output = Number(
      this.usage.completion_tokens ?? this.usage.output_tokens ?? this.timings.predicted_n ?? 0,
    );
    this.prompt = Number(
      this.usage.prompt_tokens ?? this.usage.input_tokens ?? this.timings.prompt_n ?? 0,
    );
    this.cached = Number(
      this.usage.cache_read_input_tokens ??
        object(this.usage.prompt_tokens_details).cached_tokens ??
        this.timings.cache_n ??
        0,
    );
  }

  private guardLoop(text: string) {
    this.tail += text;
    this.unchecked += text.length;

    if (this.unchecked >= 160) {
      this.tail = this.tail.slice(-12_000);
      this.cut = repeating(this.tail);
      this.unchecked = 0;
    }
  }

  finishStream(anthropic: boolean, model: string) {
    if (!anthropic) {
      return (
        frame({
          model,
          object: "chat.completion.chunk",
          choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
        }) + done
      );
    }

    const stop =
      this.openBlock === undefined
        ? ""
        : frame({ type: "content_block_stop", index: this.openBlock }, "content_block_stop");

    return (
      stop +
      frame(
        {
          type: "message_delta",
          delta: { stop_reason: "end_turn", stop_sequence: null },
          usage: { output_tokens: this.output },
        },
        "message_delta",
      ) +
      frame({ type: "message_stop" }, "message_stop")
    );
  }

  json(model: string, anthropic: boolean) {
    const { message, usage, blocks, choices: parts, timings, cut } = this;

    return Effect.gen(function* () {
      const base = { ...message, model, usage };

      if (anthropic) {
        const content = [];

        for (const { partial, content: block } of blocks.values()) {
          if (partial) {
            block.input = yield* readObject(partial).pipe(
              Effect.mapError(() => problem("Incomplete tool input", 502)),
            );
          }

          content.push(block);
        }

        if (!message.type) {
          return yield* problem("Empty Anthropic response", 502);
        }

        return cut ? { ...base, content, stop_reason: "end_turn" } : { ...base, content };
      }

      if (!parts.size) {
        return yield* problem("Empty chat response", 502);
      }

      const choices = Array.from(parts, ([index, c]) => {
        const tool_calls = Array.from(c.tools.values(), (tool) => ({
          id: tool.id,
          type: "function",
          function: { name: tool.name, arguments: tool.args },
        }));

        return {
          index,
          finish_reason: cut ? "stop" : c.finish,
          message: {
            role: c.role,
            content: c.text || (tool_calls.length ? null : ""),
            reasoning_content: c.reasoning || undefined,
            tool_calls: tool_calls.length ? tool_calls : undefined,
          },
        };
      });

      return {
        ...base,
        object: "chat.completion",
        choices,
        timings: Object.keys(timings).length ? timings : undefined,
      };
    });
  }
}
