import { it } from "@effect/vitest";
import { expect } from "vitest";
import { Effect, Stream } from "effect";
import { Reply, affinity, asStream, events, frame, repeating } from "../src/protocol.js";
import type { Json } from "../src/protocol.js";

const tool = (args: string) =>
  frame({
    choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: args } }] } }],
  });

it.effect("joins split UTF-8 bytes and tool arguments across SSE events", () =>
  Effect.gen(function* () {
    const wire =
      ": keep-alive\r\n\r\n" +
      tool('{"city":"') +
      tool('Málaga"}') +
      frame({
        choices: [{ finish_reason: "tool_calls", delta: {} }],
        usage: { completion_tokens: 12 },
      }) +
      "data: [DONE]\n\n";

    const reply = new Reply();
    const bytes = Array.from(new TextEncoder().encode(wire), (byte) => Uint8Array.of(byte));
    yield* events(Stream.fromIterable(bytes)).pipe(
      Stream.runForEach((event) =>
        Effect.sync(() => {
          if (event) {
            reply.observe(event, 1, true);
          }
        }),
      ),
    );
    expect(yield* reply.json("chat", false)).toMatchObject({
      model: "chat",
      usage: { completion_tokens: 12 },
      choices: [
        {
          finish_reason: "tool_calls",
          message: { tool_calls: [{ function: { arguments: '{"city":"Málaga"}' } }] },
        },
      ],
    });
  }),
);

it.effect("rebuilds indexed Anthropic blocks and merges usage", () =>
  Effect.gen(function* () {
    const reply = new Reply();

    const chunks: Array<Json> = [
      { type: "message_start", message: { type: "message", usage: { input_tokens: 52 } } },
      { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "" } },
      { type: "content_block_delta", index: 0, delta: { thinking: "plan" } },
      {
        type: "content_block_start",
        index: 1,
        content_block: { type: "tool_use", name: "search", input: {} },
      },
      { type: "content_block_delta", index: 1, delta: { partial_json: '{"q":"abc"}' } },
      { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 6 } },
    ];

    for (const item of chunks) {
      reply.observe(item, 1, true);
    }

    expect(yield* reply.json("chat", true)).toMatchObject({
      content: [{ thinking: "plan" }, { name: "search", input: { q: "abc" } }],
      stop_reason: "tool_use",
      usage: { input_tokens: 52, output_tokens: 6 },
    });
  }),
);

it("keeps explicit template and reasoning choices", () => {
  expect(
    asStream(
      { chat_template_kwargs: { preserve_thinking: false }, reasoning_budget_tokens: 100 },
      false,
    ),
  ).toMatchObject({
    chat_template_kwargs: { preserve_thinking: false },
    reasoning_budget_tokens: 100,
    stream_options: { include_usage: true },
  });
  expect(asStream({ max_tokens: 8000, output_config: { effort: "high" } }, true).thinking).toEqual({
    type: "enabled",
    budget_tokens: 4000,
  });
});

it("separates subagents without losing conversation affinity", () => {
  const body = { messages: [{ role: "user", content: "hello" }] };
  expect(affinity(body)).toBe(
    affinity({ messages: [...body.messages, { role: "assistant", content: "hello back" }] }),
  );
  expect(affinity({ metadata: { user_id: "1" } })).not.toBe(
    affinity({ metadata: { user_id: "1", subagent_id: "2" } }),
  );
});

it("cuts sustained loops and leaves formatting alone", () => {
  expect(repeating("short ".repeat(1000))).toBe(false);
  expect(repeating("This is an exact repeated sentence. ".repeat(40))).toBe(true);
  expect(repeating("This is an exact repeated sentence. ".repeat(7))).toBe(false);
});
