#!/usr/bin/env node
import { Config, Effect, Stdio } from "effect";
import { Home, problem, outputBudget } from "./config.js";
import { ensure, main, request } from "./runtime.js";
import { array, object, string } from "./protocol.js";
import { start } from "./process.js";

const launch = Effect.gen(function* () {
  const home = yield* Home;
  yield* home.prepare();
  const cfg = yield* home.load();
  yield* ensure(cfg);
  const args = yield* (yield* Stdio.Stdio).args;
  const state = yield* request({ cfg, path: "/admin/api/state" });
  const pool = array(state.pool).map(object);
  const flag = args.findIndex((a) => a === "--model" || a.startsWith("--model="));

  const explicit =
    flag < 0 ? undefined : args[flag] === "--model" ? args[flag + 1] : args[flag]?.slice(8);

  const requested = explicit ?? (yield* Config.String("CLLM_MODEL").pipe(Config.withDefault("")));

  const model =
    requested ||
    (!pool.length || pool.some((b) => b.model_key === cfg.default_model)
      ? cfg.default_model
      : "cllm");

  const live = pool
    .filter((b) => model === "cllm" || b.model_key === model)
    .map((b) => Number(b.ctx))
    .filter((n) => n > 0);

  const entry = array(state.models)
    .map(object)
    .find((m) => string(m.key) === model);

  const ctx = live.length ? Math.min(...live) : Number(entry?.ctx ?? 32768);

  const limit = yield* Config.String("CLLM_MAX_OUTPUT").pipe(
    Config.withDefault(String(outputBudget(ctx))),
  );

  const lean = yield* Config.String("LEAN").pipe(Config.withDefault("1"));

  const env = {
    ANTHROPIC_API_KEY: undefined,
    ANTHROPIC_BASE_URL: cfg.base,
    ANTHROPIC_MODEL: model,
    ANTHROPIC_DEFAULT_SONNET_MODEL: model,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: model,
    ANTHROPIC_DEFAULT_OPUS_MODEL: "nanbeige4.3-33b-128k",
    ANTHROPIC_AUTH_TOKEN: yield* Config.String("CLLM_API_KEY").pipe(
      Config.withDefault("sk-cllm-local"),
    ),
    CLAUDE_CODE_MAX_CONTEXT_TOKENS: String(ctx),
    CLAUDE_CODE_MAX_OUTPUT_TOKENS: limit,
    CLAUDE_CODE_SUBAGENT_MODEL: model,
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    CLAUDE_CODE_ATTRIBUTION_HEADER: "0",
    API_TIMEOUT_MS: "3600000",
    CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS: "3600000",
    CLAUDE_STREAM_IDLE_TIMEOUT_MS: "3600000",
  };

  const options = explicit ? [] : ["--model", model];

  if (lean === "1")
    options.push(
      "--strict-mcp-config",
      "--mcp-config",
      '{"mcpServers":{}}',
      "--tools",
      "Bash,Read,Edit,Write,WebFetch,NotebookEdit,Glob,Grep",
    );

  const child = yield* start({
    bin: "claude",
    args: [...options, ...args],
    options: {
      env,
      stdin: "inherit",
      stdout: "inherit",
      stderr: "inherit",
    },
  });

  const code = yield* child.exitCode;

  if (code !== 0) return yield* problem(`Claude Code exited with status ${code}`);
});

main(Effect.scoped(launch));
