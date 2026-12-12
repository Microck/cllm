import { it } from "@effect/vitest";
import { expect } from "vitest";
import { parse } from "yaml";
import { Effect, Redacted } from "effect";
import { compactAt, normalize, resolveCatalog } from "../src/config.js";
import type { Model } from "../src/config.js";
import {
  Demand,
  plan,
  quota,
  rankAccounts,
  usageAfter,
  resolveRequest,
  week,
} from "../src/scheduler.js";
import type { Backend, History } from "../src/scheduler.js";
import { candidates, parseSource, pick, vllm } from "../src/inspect.js";
import { configure } from "../src/connect.js";
import { size } from "../src/speed.js";
import { serviceFile } from "../src/operations.js";
import { seal, unseal, channelKey } from "../src/worker/channel.js";

const a = { name: "first", provider: "kaggle" } as const;
const b = { ...a, name: "second" };

const c = normalize({
  accounts: [
    a,
    b,
    { name: "disabled", provider: "kaggle", disabled: true },
    { name: "lab", provider: "colab" },
  ],
  runtime: "kaggle",
  default_model: "big",
});

const model: Model = {
  key: "big",
  target: "big",
  hf: "org/model-35B-A3B",
  runtime: "llama.cpp",
  kind: "chat",
  ctx: 8192,
  quant: "Q4_K_M",
};

const models = new Map([["big", model]]);
const now = 1_780_000_000;

function pending(account: string = a.name, age = 500): Backend {
  return {
    account: { ...a, name: account },
    config: c,
    model,
    started: now - age,
    manual: false,
    failures: 0,
    seconds: 3600,
  };
}

function ready(account: string, age = 600): Backend {
  return {
    ...pending(account, age),
    booted: now - age,
    ready: now - age + 30,
    endpoint: {
      label: account,
      gpu: "T4",
      url: "https://example.invalid",
      inflight: 0,
      lastUsed: now,
      unavailableUntil: 0,
    },
  };
}

it("respects provider pins, disabled accounts, cooldowns and the weekly usage boundary", () => {
  const history = new Map<string, History>([
    [a.name, { spent: 29 * 3600, week: week(now), startup: 0, failures: 0, cooldown: 0 }],
  ]);

  expect(rankAccounts(c, model, new Map(), history, now)).toEqual([b]);
  expect(
    rankAccounts(c, { ...model, provider: "colab" }, new Map(), history, now).map((a) => a.name),
  ).toEqual(["lab"]);
  expect(quota(history.get(a.name), now + 7 * 86_400)).toBe(30 * 3600);
  const monday = Date.parse("2026-12-07T00:00:00Z") / 1000;
  expect(usageAfter(undefined, monday - 60, monday + 10, false)).toBe(10);
  expect(usageAfter(undefined, undefined, monday, true)).toBe(30 * 3600);
  history.set(b.name, { week: week(now), spent: 0, startup: 0, failures: 1, cooldown: now + 60 });
  expect(rankAccounts(c, model, new Map(), history, now)).toEqual([]);
});

it("hedges one slow queue and releases it only once another launch boots", () => {
  const demand = new Demand();
  demand.updateWaiting("big", 1);
  const first = pending();
  const second = pending("second");
  const decide = (...pool: Array<Backend>) => plan(c, pool, demand, models, now);
  expect(decide(first)).toEqual({ launch: [model], stop: new Set() });
  expect(decide(first, second).launch).toHaveLength(0);
  second.booted = now - 20;
  expect(decide(first, second).stop).toEqual(new Set([first]));
  first.manual = true;
  expect(decide(first, second).stop.size).toBe(0);
});

it("replaces a busy expiring session, preserves an idle floor and retires hard failures", () => {
  const demand = new Demand();
  const old = ready("old", 3500);
  const idle = ready("idle");

  if (!old.endpoint || !idle.endpoint) {
    throw Error("Expected endpoints");
  }

  old.endpoint.inflight = 1;
  expect(plan(c, [old], demand, models, now).launch).toEqual([model]);
  old.endpoint.inflight = 0;
  idle.endpoint.lastUsed = now - 3000;
  expect(plan(c, [idle], demand, models, now).stop.has(idle)).toBe(true);
  expect(
    plan({ ...c, autoscale: { ...c.autoscale, min_backends: 1 } }, [idle], demand, models, now).stop
      .size,
  ).toBe(0);
  idle.failures = 3;
  expect(plan(c, [old, idle], demand, models, now + 101).stop.size).toBe(2);
});

it("keeps conversations sticky while respecting slot limits and expiry", () => {
  const demand = new Demand();

  const x = ready("x"),
    y = ready("y");

  const s = demand.record("id", "big", true, now);

  if (!s || !x.endpoint) {
    throw Error("Expected active conversation");
  }

  s.backend = "x";
  expect(demand.choose([y, x], s, now, c)).toBe(x.endpoint);
  expect(demand.choose([x, y], undefined, now, c)).toBe(y.endpoint);
  x.endpoint.inflight = 2;
  expect(demand.choose([x, y], s, now, c)).toBe(y.endpoint);
  demand.active.add("id");
  expect(demand.current(60, now + 120)).toHaveLength(1);
  demand.active.clear();
  expect(demand.current(60, now + 120)).toHaveLength(0);
  expect(resolveRequest("cllm", "chat", c, models, [])).toBe("big");
});

it.effect("resolves aliases and named engines, rejecting cycles", () =>
  Effect.gen(function* () {
    const registry = yield* resolveCatalog({
      engines: { demo: { start: "serve" } },
      models: { a: { hf: "org/a", runtime: "demo" }, b: { alias_of: "a", ctx: 2048 } },
    });

    expect(registry.get("b")).toMatchObject({
      start: "serve",
      ctx: 2048,
      runtime: "custom",
      target: "a",
    });
    expect(
      yield* Effect.flip(
        resolveCatalog({ models: { a: { alias_of: "b" }, b: { alias_of: "a" } } }),
      ),
    ).toMatchObject({ status: 400 });
  }),
);

it("matches split GGUF weights, ignores projectors and chooses compatible vLLM parsers", () => {
  expect(
    parseSource("https://huggingface.co/org/test/resolve/main/q/file.gguf?download=true"),
  ).toEqual({ repo: "org/test", wanted: "q/file.gguf" });

  const weights = candidates(
    [
      "mmproj.gguf",
      "m-Q4_K_M-00001-of-00002.gguf",
      "m-Q5_K_M-00001-of-00002.gguf",
      "m-Q5_K_M-00002-of-00002.gguf",
    ].map((path) => ({ path, size: 1e9 })),
  );

  expect(weights).toHaveLength(1);
  expect(pick(weights, 15)).toMatchObject({ size: 2, quant: "Q5_K_M" });
  expect(
    vllm("org/Qwen3-Coder", [{ path: "model.safetensors", size: 5e9 }], { model_type: "qwen3" }, 20)
      ?.entry.args,
  ).toContain("qwen3_coder");
  expect(size(model)).toEqual({ gb: (3 * 4.89) / 8, moe: true });
});

it("keeps room for compaction without exceeding the backend context", () => {
  expect(compactAt("dense", 32_768)).toBe(27_525);
  expect(compactAt("dense", 131_072)).toBe(90_000);
  expect(compactAt("dense-256k", 262_144)).toBe(150_000);
  expect(compactAt("dense-256k", 131_072)).toBe(111_072);
  expect(compactAt("hybrid", 262_144, 32_768)).toBe(229_376);
  expect(compactAt("small", 16_384, 15_000)).toBe(8192);
  expect(compactAt("tiny", 4096, 1024)).toBe(4096);
});

const configureContinue = (yaml: string) =>
  configure("continue", false, yaml, "http://localhost:8080", 8192);

it("rejects malformed Continue model lists and creates a valid empty profile", () => {
  expect(parse(configureContinue(""))).toMatchObject({
    name: "cllm",
    version: "0.0.1",
    schema: "v1",
    models: [{ provider: "openai", model: "cllm", apiBase: "http://localhost:8080/v1" }],
  });
  expect(() =>
    configureContinue("models: [{ provider: openai, model: cllm, apiBase: other }]"),
  ).toThrow(/another API base/);
  expect(() => configureContinue("models: [")).toThrow();
  expect(() => configureContinue("models: wrong")).toThrow();
});

it("round-trips JSONC and TOML client edits without duplicate providers", () => {
  const url = "http://127.0.0.1:8080";

  for (const tool of ["opencode", "codex"] as const) {
    const source = tool === "codex" ? "# keep\n" : '{ // keep\n  "other":true,\n}';
    const once = configure(tool, false, source, url, 8192);
    expect(once).toContain("keep");
    expect(configure(tool, false, once, url, 8192)).toBe(once);
    expect(configure(tool, true, once, url, 8192)).toContain("mcp");
  }

  expect(serviceFile("linux", "/path with spaces", "node", "cli.js", "/bin")).toContain(
    "CLLM_ROOT=/path with spaces",
  );
});

it("rejects forged announcements and messages from older launches", () => {
  const secret = Redacted.make("rendezvous");
  const key = channelKey(Redacted.value(secret), "run1");
  const body = seal(key, "ready");
  expect(unseal(key, body)).toBe("ready");
  expect(unseal(channelKey(Redacted.value(secret), "run2"), body)).toBeUndefined();
  expect(unseal(key, body.slice(0, -5) + "aaaaa")).toBeUndefined();
});

it("applies current policy to existing GPU sessions without suppressing health checks", () => {
  const live = ready("live");

  if (!live.endpoint) {
    throw Error("Expected endpoint");
  }

  live.endpoint.lastUsed = now - 3000;
  const paused = { ...c, autoscale: { ...c.autoscale, enabled: false }, health_fail_limit: 2 };
  const decide = () => plan(paused, [live], new Demand(), models, now).stop.has(live);
  live.failures = 1;
  expect(decide()).toBe(false);
  live.failures = 2;
  expect(decide()).toBe(true);
});
