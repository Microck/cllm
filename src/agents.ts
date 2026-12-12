import {
  Clock,
  Console,
  Effect,
  Fiber,
  FiberMap,
  FileSystem,
  Path,
  Schema as S,
  Stdio,
  Stream,
} from "effect";
import { atomicWrite, mcpSnippet, Home, problem, randomKey } from "./config.js";
import type { Settings } from "./config.js";
import { array, object, readObject, string } from "./protocol.js";
import type { Json } from "./protocol.js";
import { run } from "./process.js";
import { ensure, request, version } from "./runtime.js";

export const harnesses = [
  "claude-code",
  "claude-cllm",
  "claude",
  "opencode",
  "shell",
  "bash",
  "agy",
] as const;

const Task = S.Struct({
  harness: S.Literals(harnesses).pipe(
    S.withDecodingDefaultKey(Effect.succeed("claude-code" as const)),
  ),
  task_instructions: S.NonEmptyString,
  permitted_files: S.optionalKey(S.Array(S.String)),
  verification_command: S.optionalKey(S.String),
  timeout_seconds: S.Int.check(S.isBetween({ minimum: 5, maximum: 3600 })).pipe(
    S.withDecodingDefaultKey(Effect.succeed(600)),
  ),
  cwd: S.optionalKey(S.String),
  model: S.optionalKey(S.String),
  wait: S.Boolean.pipe(S.withDecodingDefaultKey(Effect.succeed(true))),
  resume_session_id: S.optionalKey(S.String),
});

type Task = typeof Task.Type;

const statusPath = "/admin/api/subagents";

function command(task: Task, model: string): [string, Array<string>] {
  const text = task.task_instructions;

  const prompt = task.permitted_files?.length
    ? text + "\nOnly edit these paths:\n" + task.permitted_files.join("\n")
    : text;

  switch (task.harness) {
    case "bash":
    case "shell":
      return ["bash", ["-c", text]];
    case "opencode":
      return ["opencode", ["run", "--model", "cllm/" + model, prompt]];
    case "agy":
      return ["agy", ["-p", prompt]];
    default:
      return [
        "claude",
        [
          "-p",
          prompt,
          "--model",
          model,
          "--output-format",
          "json",
          ...(task.resume_session_id ? ["--resume", task.resume_session_id] : []),
        ],
      ];
  }
}

const changedFiles = Effect.fn("agents.changes")(function* (cwd: string) {
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;

  const status = yield* run({
    bin: "git",
    args: [
      "-c",
      "status.relativePaths=true",
      "status",
      "--short",
      "--no-renames",
      "-z",
      "--untracked-files=all",
      "--",
      ".",
    ],
    options: { cwd },
  });

  const files = new Map<string, string>();

  if (status.code !== 0) {
    return files;
  }

  for (const entry of status.stdout.split("\0")) {
    if (entry.length < 4) {
      continue;
    }

    const name = entry.slice(3);
    const stat = yield* fs.stat(path.join(cwd, name)).pipe(Effect.option);
    files.set(name, entry.slice(0, 2) + JSON.stringify(stat));
  }

  return files;
});

const execute = Effect.fn("agents.execute")(function* (task: Task, cfg: Settings) {
  const home = yield* Home;
  const cwd = task.cwd ?? home.root;
  const model = task.model ?? cfg.default_model;

  const env = {
    CLLM_RELAY: cfg.base,
    CLLM_MODEL: model,
    OPENAI_BASE_URL: cfg.base + "/v1",
    OPENAI_API_KEY: "sk-cllm-local",
    ANTHROPIC_BASE_URL: cfg.base,
    ANTHROPIC_AUTH_TOKEN: "sk-cllm-local",
    ANTHROPIC_API_KEY: undefined,
    ANTHROPIC_MODEL: model,
  };

  const before = yield* changedFiles(cwd);
  const [bin, args] = command(task, model);

  const output = yield* run({
    bin,
    args,
    options: { cwd, env },
    keep: bin === "claude" ? undefined : -16_000,
  });

  const after = yield* changedFiles(cwd);

  const files = [...new Set([...before.keys(), ...after.keys()])].filter(
    (file) => before.get(file) !== after.get(file),
  );

  const violations = files.filter(
    (file) =>
      task.permitted_files?.length &&
      !task.permitted_files.some((p) => file === p || file.startsWith(p.replace(/\/$/, "") + "/")),
  );

  const diff = files.length
    ? (yield* run({
        bin: "git",
        args: ["diff", "HEAD", "--", ...files],
        options: { cwd },
        keep: 16_000,
      })).stdout
    : "";

  const verify =
    task.verification_command && output.code === 0
      ? yield* run({
          bin: "bash",
          args: ["-c", task.verification_command],
          options: { cwd, env },
          keep: -4000,
        })
      : undefined;

  const raw = (output.stdout + "\n" + output.stderr).trim();

  const packet =
    bin === "claude"
      ? yield* readObject(output.stdout).pipe(Effect.orElseSucceed((): Json => ({})))
      : {};

  return {
    status:
      output.code !== 0
        ? "FAILED"
        : violations.length || verify?.code
          ? "NEEDS_REVIEW"
          : "COMPLETED",
    exit_code: Number(output.code),
    files_modified: files,
    scope_violations: violations,
    git_diff: diff.slice(0, 16_000),
    verification_status: !verify ? "SKIPPED" : verify.code === 0 ? "PASSED" : "FAILED",
    verification_output: verify ? (verify.stdout + verify.stderr).slice(-4000) : "",
    subagent_summary: (string(packet.result) || raw).slice(-4000),
    raw_output: raw.slice(-16_000),
    claude_session_id: packet.session_id ?? null,
  };
});

export const makeFleet = Effect.gen(function* () {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const dir = home.file("state", "subagents");
  yield* fs.makeDirectory(dir, { recursive: true, mode: 0o700 });
  const jobs = yield* FiberMap.make<string>();
  const records = new Map<string, Json>();

  const saved = Effect.fn("agents.saved")(function* (id: string) {
    if (!/^[a-f0-9]{16}$/.test(id)) {
      return;
    }

    const path = home.file("state", "subagents", id + ".json");

    if (!(yield* fs.exists(path))) {
      return;
    }

    return yield* readObject(yield* fs.readFileString(path));
  });

  const spawn = Effect.fn("agents.spawn")(function* (body: Json) {
    const task = yield* S.decodeUnknownEffect(Task)(body).pipe(
      Effect.mapError(() => problem("Invalid task, harness or timeout.")),
    );

    const cfg = yield* home.load();
    const id = yield* randomKey(8);
    const start = (yield* Clock.currentTimeMillis) / 1000;

    const initial = {
      subagent_id: id,
      harness: task.harness,
      created_at: start,
      status: "RUNNING",
    };

    records.set(id, initial);
    let completed: Json | undefined;

    const work = execute(task, cfg).pipe(
      Effect.timeoutOrElse({
        duration: `${task.timeout_seconds} seconds`,
        orElse: () => Effect.succeed({ status: "TIMEOUT" }),
      }),
      Effect.catch((error) =>
        Effect.succeed({
          status: "FAILED",
          reason: error._tag,
          error: "Worker failed. Check the executable and working directory.",
        }),
      ),
      Effect.tap((final) => Effect.sync(() => records.set(id, { ...initial, ...final }))),
      Effect.ensuring(
        Effect.gen(function* () {
          const previous = records.get(id) ?? initial;
          const end = (yield* Clock.currentTimeMillis) / 1000;

          const row = {
            ...previous,
            status: previous.status === "RUNNING" ? "CANCELLED" : previous.status,
            completed_at: end,
            execution_time_seconds: end - start,
          };

          completed = row;
          yield* atomicWrite(
            home.file("state", "subagents", id + ".json"),
            JSON.stringify(row),
          ).pipe(
            Effect.matchEffect({
              onSuccess: () => Effect.sync(() => records.delete(id)),
              onFailure: () =>
                Effect.gen(function* () {
                  records.set(id, row);
                  yield* Effect.logWarning("Could not save worker result", id);
                }),
            }),
          );
        }),
      ),
    );

    const job = yield* FiberMap.run(jobs, id, work);

    if (task.wait) {
      yield* Fiber.await(job);
    }

    return completed ?? initial;
  });

  const list = Effect.fn("agents.list")(function* ({ status }: { status?: string }) {
    const all = new Map(records);

    for (const file of yield* fs.readDirectory(dir)) {
      if (!file.endsWith(".json")) {
        continue;
      }

      const id = file.slice(0, -5);
      const row = yield* saved(id);

      if (row) {
        all.set(id, row);
      }
    }

    return {
      subagents: [...all.values()]
        .filter((r) => !status || r.status === status)
        .sort((a, b) => Number(b.created_at) - Number(a.created_at)),
    };
  });

  const get = Effect.fn("agents.get")(function* ({ id }: { id: string }) {
    const item = records.get(id) ?? (yield* saved(id));

    if (!item) {
      return yield* problem("Subagent not found", 404);
    }

    return item;
  });

  const cancel = Effect.fn("agents.cancel")(function* ({ id }: { id: string }) {
    yield* get({ id });
    yield* FiberMap.remove(jobs, id);

    return { ok: true, subagent_id: id };
  });

  return {
    spawn_harness_subagent: spawn,
    list_subagents: list,
    get_subagent_status: get,
    cancel_subagent: cancel,
  };
});

export type Fleet = Effect.Success<typeof makeFleet>;

const descriptions = [
  ["spawn_harness_subagent", "Run a task in a local harness."],
  ["get_subagent_status", "Inspect a worker's result."],
  ["list_subagents", "List worker runs."],
  ["cancel_subagent", "Cancel an active worker."],
] as const;

const tools = descriptions.map(([name, description]) => {
  const spawn = name === "spawn_harness_subagent",
    list = name === "list_subagents";

  const properties = spawn
    ? {
        harness: { type: "string", enum: harnesses },
        task_instructions: { type: "string" },
        permitted_files: { type: "array", items: { type: "string" } },
        verification_command: { type: "string" },
        timeout_seconds: { type: "integer" },
        cwd: { type: "string" },
        model: { type: "string" },
        wait: { type: "boolean" },
        resume_session_id: { type: "string" },
      }
    : list
      ? { status: { type: "string" } }
      : { subagent_id: { type: "string" } };

  return {
    name,
    description,
    inputSchema: {
      type: "object",
      properties,
      required: list ? [] : [spawn ? "task_instructions" : "subagent_id"],
    },
  };
});

export const rpc = Effect.fn("mcp.handle")(function* (fleet: Fleet, msg: Json) {
  const { method, id } = msg;

  if (id === undefined) {
    return;
  }

  const reply = { jsonrpc: "2.0", id };
  const params = object(msg.params);

  switch (method) {
    case "initialize":
      return {
        ...reply,
        result: {
          protocolVersion: params.protocolVersion ?? "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "cllm-subagent-spawner", version },
        },
      };
    case "ping":
      return { ...reply, result: {} };
    case "resources/list":
      return { ...reply, result: { resources: [] } };
    case "prompts/list":
      return { ...reply, result: { prompts: [] } };
    case "tools/list":
      return { ...reply, result: { tools } };
    case "tools/call": {
      const args = object(params.arguments);
      const tool = tools.find((t) => t.name === params.name);

      if (!tool) {
        return { ...reply, error: { code: -32_602, message: "Unknown tool" } };
      }

      const runTool = Effect.gen(function* () {
        if (tool.name === "spawn_harness_subagent") {
          return yield* fleet.spawn_harness_subagent(args);
        }

        if (tool.name === "list_subagents") {
          return yield* fleet.list_subagents({ status: string(args.status) });
        }

        return yield* fleet[tool.name]({ id: string(args.subagent_id) });
      });

      const result = yield* runTool.pipe(
        Effect.map((value) => ({ content: [{ type: "text", text: JSON.stringify(value) }] })),
        Effect.orElseSucceed(() => ({
          isError: true,
          content: [{ type: "text", text: "Worker request failed. Check the task and worker ID." }],
        })),
      );

      return { ...reply, result };
    }

    default:
      return { ...reply, error: { code: -32_601, message: "Method not found" } };
  }
});

export const stdio = Effect.fn("mcp.stdio")(function* (config: boolean) {
  if (config) {
    return yield* Console.log(JSON.stringify(mcpSnippet, null, 2));
  }

  const fleet = yield* makeFleet;
  const io = yield* Stdio.Stdio;
  yield* io.stdin.pipe(
    Stream.decodeText(),
    Stream.splitLines,
    Stream.runForEach((line) =>
      Effect.gen(function* () {
        if (!line.trim()) {
          return;
        }

        const result = yield* readObject(line).pipe(
          Effect.flatMap((msg) => rpc(fleet, msg)),
          Effect.orElseSucceed(() => ({
            jsonrpc: "2.0",
            id: null,
            error: { code: -32_700, message: "Parse error" },
          })),
        );

        if (result) {
          yield* Console.log(JSON.stringify(result));
        }
      }),
    ),
  );
}, Effect.scoped);

export const agentCommand = Effect.fn("agents.command")(function* (
  cfg: Settings,
  input: {
    task?: string;
    harness?: string;
    scope?: ReadonlyArray<string>;
    timeout?: number;
    cwd?: string;
    model?: string;
    async?: boolean;
    verify?: string;
    id?: string;
    cancel?: string;
    status?: string;
  },
) {
  yield* ensure(cfg);

  if (input.task !== undefined) {
    const task = {
      harness: input.harness,
      task_instructions: input.task,
      permitted_files: input.scope?.flatMap((s) => s.split(",")),
      timeout_seconds: input.timeout,
      cwd: input.cwd ?? process.cwd(),
      verification_command: input.verify,
      model: input.model,
      wait: !input.async,
    };

    return yield* Console.log(
      JSON.stringify(
        yield* request({
          cfg,
          path: statusPath + "/spawn",
          body: task,
          timeout: (input.timeout ?? 600) + 30,
        }),
        null,
        2,
      ),
    );
  }

  const suffix = input.cancel
    ? "/" + input.cancel + "/cancel"
    : input.id
      ? "/" + input.id
      : input.status
        ? "?status=" + encodeURIComponent(input.status)
        : "";

  const data = yield* request({
    cfg,
    path: statusPath + suffix,
    body: input.cancel ? {} : undefined,
  });

  yield* Console.log(
    JSON.stringify(input.id || input.cancel ? data : array(data.subagents), null, 2),
  );
});
