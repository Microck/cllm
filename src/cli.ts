import { Console, Effect, Option, Schema as S } from "effect";
import { Argument as A, Command as C, Flag as F } from "effect/cli";
import { gpuNames, tools, Home, problem } from "./config.js";
import type { Model, Settings } from "./config.js";
import { ensure, main, manage, request, showStatus, version } from "./runtime.js";
import { accounts, cache, kstatus } from "./accounts.js";
import { doctor, service, tunnel, uninstall, update } from "./operations.js";
import { agentCommand, harnesses, stdio } from "./agents.js";
import { bench, speed } from "./speed.js";
import { configureHfToken, setup } from "./setup.js";
import type { RequestBody } from "./runtime.js";

const flag = (name: string) => F.Boolean(name).pipe(F.withDefault(false));
const optional = <T>(flag: F.Flag<T>) => flag.pipe(F.optional, F.map(Option.getOrUndefined));
const opt = (name: string) => optional(F.String(name));
const arg = (name: string) => A.String(name).pipe(A.optional, A.map(Option.getOrUndefined));
const positive = (name: string) => F.Int(name).pipe(F.withSchema(S.Int.check(S.isGreaterThan(0))));

const model = opt("model"),
  account = opt("account");

const describe = C.withDescription;
const modelSource = (m: Model) => (m.quant ? `${m.hf}:${m.quant}` : m.hf);

const init = C.make(
  "init",
  {
    provider: optional(F.Literals("provider", ["colab", "kaggle"])),
    gpu: optional(F.Literals("colab-gpu", gpuNames)),
    auth: F.Literals("colab-auth", ["oauth2", "adc"]).pipe(F.withDefault("oauth2" as const)),
    accounts: F.String("account").pipe(F.atLeast(0)),
    force: flag("force"),
    nonInteractive: flag("non-interactive"),
    apiKey: optional(F.Redacted("api-key")),
    hfToken: optional(F.Redacted("hf-token")),
    githubToken: optional(F.Redacted("github-token")),
    gistId: opt("gist-id"),
    gistUser: opt("gist-user"),
    noNetwork: flag("no-network"),
    noGist: flag("no-gist"),
  },
  setup,
).pipe(describe("Configure Colab or Kaggle without launching a GPU"));

const configured = <T, E, R>(action: (cfg: Settings) => Effect.Effect<T, E, R>) =>
  Effect.gen(function* () {
    const home = yield* Home;
    yield* home.prepare();

    return yield* action(yield* home.load());
  });

const server = Effect.fn("cli.server")(function* (
  cfg: Settings,
  supervise: boolean,
  remote = false,
) {
  const { serve, serverLayer } = yield* Effect.promise(() => import("./relay.js"));
  const relay = serve(supervise).pipe(Effect.provide(serverLayer(cfg)));

  return yield* Effect.scoped(
    remote || cfg.remote_enabled ? Effect.raceFirst(relay, tunnel(cfg)) : relay,
  );
});

const clients = Effect.promise(() => import("./connect.js"));
const control = (cmd: RequestBody, wait = true) => configured((cfg) => manage(cfg, cmd, wait));

const commands = [
  init,
  C.make(
    "account",
    {
      action: A.Literals("action", ["add", "list"]),
      token: A.Redacted("token").pipe(A.optional, A.map(Option.getOrUndefined)),
      name: opt("name"),
    },
    (o) => configured((c) => accounts(c, o)),
  ).pipe(describe("List accounts or add a Kaggle credential")),
  C.make("cache", { account: arg("account"), all: flag("all") }, (o) =>
    configured((c) => cache(c, o.account, o.all)),
  ).pipe(describe("Build a private llama.cpp dataset on Kaggle")),
  C.make("kstatus", { account: arg("account") }, (o) =>
    configured((c) => kstatus(c, o.account)),
  ).pipe(describe("Query the provider for current kernel status")),
  C.make("doctor", {}, () => configured(doctor)).pipe(
    describe("Check model configuration, relay, GPU pool and tools"),
  ),
  C.make(
    "install-service",
    { print: flag("print"), noStart: flag("no-start"), uninstall: flag("uninstall") },
    service,
  ).pipe(describe("Manage the background login service")),
  C.make("remote", { port: A.Int("port").pipe(A.optional, A.map(Option.getOrUndefined)) }, (o) =>
    configured((c) => Effect.scoped(tunnel(c, o.port))),
  ).pipe(describe("Expose the authenticated model API through cloudflared")),
  C.make("update", { check: flag("check") }, (o) => update(o.check)).pipe(
    describe("Check npm for updates or install the latest release"),
  ),
  C.make(
    "uninstall",
    {
      yes: flag("yes").pipe(F.withAlias("y")),
      dryRun: flag("dry-run"),
      keepConfig: flag("keep-config"),
    },
    uninstall,
  ).pipe(describe("Remove the service, local files and package")),
  C.make(
    "spawn",
    {
      task: A.String("task"),
      harness: optional(F.Literals("harness", harnesses)),
      scope: F.String("scope").pipe(F.atLeast(0)),
      verify: opt("verify"),
      timeout: optional(positive("timeout")),
      cwd: opt("cwd"),
      model,
      async: flag("async"),
    },
    (o) => configured((c) => agentCommand(c, o)),
  ).pipe(describe("Run a task in a local harness")),
  C.make("subagents", { id: opt("id"), status: opt("status"), cancel: opt("cancel") }, (o) =>
    configured((c) => agentCommand(c, o)),
  ).pipe(describe("List, inspect or cancel workers")),
  C.make("mcp", { config: flag("config") }, (o) => configured(() => stdio(o.config))).pipe(
    describe("Run the MCP server over stdio"),
  ),
  C.make(
    "connect",
    {
      tool: A.Literals("tool", tools).pipe(A.optional, A.map(Option.getOrUndefined)),
      mcp: flag("mcp"),
      undo: flag("undo"),
    },
    (o) => Effect.flatMap(clients, ({ connect }) => configured((c) => connect(c, o))),
  ).pipe(describe("Configure a client or restore its backup")),
  C.make("litellm-config", {}, () =>
    Effect.flatMap(clients, ({ liteConfig }) => configured(liteConfig)),
  ).pipe(describe("Generate the optional LiteLLM configuration")),
  C.make(
    "add",
    {
      source: A.String("source"),
      name: opt("name"),
      file: opt("file"),
      ctx: optional(positive("ctx")),
      engine: optional(F.Literals("engine", ["llama.cpp", "vllm"])),
      default: flag("default"),
      dryRun: flag("dry-run"),
      force: flag("force"),
    },
    (o) =>
      configured((c) =>
        Effect.flatMap(
          Effect.promise(() => import("./inspect.js")),
          ({ addModel }) => addModel(c, o),
        ),
      ),
  ).pipe(describe("Inspect a Hugging Face model and add it to the catalog")),
  C.make("speed", { key: arg("key") }, (o) =>
    configured((c) => speed(c, o.key ?? c.default_model)),
  ).pipe(describe("Estimate model speed on each GPU")),
  C.make("bench", { key: arg("key"), next: flag("next") }, (o) =>
    configured((c) => bench(c, o.key, o.next)),
  ).pipe(describe("Measure speed now or at the next idle launch")),
  C.make(
    "serve",
    { noSupervisor: flag("no-supervisor"), remote: flag("remote"), root: opt("root") },
    (o) => {
      const run = configured((c) => server(c, !o.noSupervisor, o.remote));

      return o.root ? run.pipe(Effect.provide(Home.at(o.root))) : run;
    },
  ).pipe(describe("Serve the gateway and manage GPU lifetimes")),
  C.make("relay", {}, () => configured((c) => server(c, false))).pipe(
    describe("Run just the HTTP relay"),
  ),
  C.make("ensure-serve", { wait: positive("wait").pipe(F.withDefault(30)) }, (o) =>
    configured((c) => ensure(c, o.wait)),
  ).pipe(describe("Start the relay in the background if needed")),
  C.make("status", { json: flag("json") }, (o) => configured((c) => showStatus(c, o.json))).pipe(
    describe("Show backend health and remaining time"),
  ),
  C.make("stop", {}, () =>
    configured((c) =>
      request({ cfg: c, path: "/__relay/shutdown", body: {} }).pipe(
        Effect.andThen(Console.log("Stopping cllm.")),
      ),
    ),
  ).pipe(describe("Stop the relay")),
  C.make("sessions", {}, () =>
    configured((c) =>
      request({ cfg: c, path: "/__relay/demand" }).pipe(
        Effect.flatMap((s) => Console.log(JSON.stringify(s, null, 2))),
      ),
    ),
  ).pipe(describe("Show session placement and demand")),
  C.make(
    "up",
    { model, account, session: optional(positive("session")), noWait: flag("no-wait") },
    (o) => control({ action: "up", ...o }, !o.noWait),
  ).pipe(describe("Launch a model on a free account")),
  C.make("down", { account }, (o) => control({ action: "down", ...o }, false)).pipe(
    describe("Stop all GPUs or one account"),
  ),
  C.make("reset", { account }, (o) => control({ action: "reset", ...o }, false)).pipe(
    describe("Clear account failure cooldowns"),
  ),
  C.make(
    "hf-token",
    {
      token: A.Redacted("token").pipe(A.optional, A.map(Option.getOrUndefined)),
      fromCache: flag("from-cache"),
      clear: flag("clear"),
    },
    (o) => configured((c) => configureHfToken(c, o)),
  ).pipe(describe("Set, import or clear the Hugging Face token")),
  C.make("scale", { count: A.Int("count"), model }, (o) => control({ action: "scale", ...o })).pipe(
    describe("Add backends until the pool reaches the requested size"),
  ),
  C.make("rotate", { model, account }, (o) => control({ action: "rotate", ...o })).pipe(
    describe("Start a replacement before retiring a backend"),
  ),
  C.make("watch", { size: optional(F.Int("size")) }, (o) =>
    configured((c) =>
      Effect.gen(function* () {
        if (o.size !== undefined) {
          if (o.size < 0) {
            return yield* problem("Pool size cannot be negative");
          }

          yield* (yield* Home).edit([[["desired_pool"], o.size]]);
        }

        yield* ensure(c);
        yield* request({ cfg: c, path: "/__relay/control", body: { action: "watch" } });
        yield* Console.log("The relay is supervising the GPU pool.");
      }),
    ),
  ).pipe(describe("Enable background supervision")),
  C.make(
    "autoscale",
    { mode: A.Literals("mode", ["on", "off"]).pipe(A.optional), max: optional(positive("max")) },
    (o) =>
      configured(() =>
        Effect.gen(function* () {
          const home = yield* Home;
          const changes: Array<[Array<string>, unknown]> = [];

          if (Option.isSome(o.mode)) {
            changes.push([["autoscale", "enabled"], o.mode.value === "on"]);
          }

          if (o.max !== undefined) {
            changes.push([["autoscale", "max_backends"], o.max]);
          }

          if (changes.length) {
            yield* home.edit(changes);
          }

          yield* Console.log(JSON.stringify((yield* home.load()).autoscale, null, 2));
        }),
      ),
  ).pipe(describe("Show or change autoscaling")),
  C.make("models", { json: flag("json") }, ({ json }) =>
    configured((c) =>
      Effect.gen(function* () {
        const catalog = yield* (yield* Home).catalog();

        if (json) {
          const rows = Array.from(catalog.values(), (m) => ({
            key: m.key,
            default: m.key === c.default_model,
            kind: m.kind,
            vram_gb: m.vram_gb ?? null,
            desc: m.desc ?? "",
            ...(m.kind === "chat"
              ? {
                  id: m.target !== m.key ? m.target : modelSource(m),
                  ctx: m.ctx,
                }
              : { hf: m.hf }),
          }));

          return yield* Console.log(JSON.stringify(rows, null, 2));
        }

        const lines = Array.from(
          catalog.values(),
          (m) =>
            `${m.key === c.default_model ? "*" : " "} ${m.key.padEnd(38)} ${m.runtime.padEnd(10)} ${m.kind === "chat" ? m.ctx : m.kind}  ${modelSource(m)}`,
        );

        yield* Console.log(lines.join("\n"));
      }),
    ),
  ).pipe(describe("List the model catalog")),
  C.make("model", { key: arg("key") }, ({ key }) =>
    configured((c) =>
      Effect.gen(function* () {
        const home = yield* Home;

        if (key) {
          const selected = (yield* home.catalog()).get(key);

          if (!selected) {
            return yield* problem(`Unknown model ${key}`);
          }

          if (selected.kind !== "chat") {
            return yield* problem("Default model must be a chat model.");
          }

          const field = "default_model";
          yield* home.edit([[[field], key]]);
        }

        yield* Console.log(key ?? c.default_model);
      }),
    ),
  ).pipe(describe("Read or set the default model")),
  C.make(
    "test",
    {
      prompt: A.String("prompt").pipe(A.withDefault("Reply with exactly: cllm online.")),
      limit: positive("max-tokens").pipe(F.withDefault(64)),
      timeout: positive("timeout").pipe(F.withDefault(300)),
    },
    (o) =>
      configured((c) =>
        Effect.gen(function* () {
          const reply = yield* request({
            cfg: c,
            path: "/v1/chat/completions",
            body: {
              model: "cllm",
              messages: [{ role: "user", content: o.prompt }],
              max_tokens: o.limit,
            },
            timeout: o.timeout,
          });

          yield* Console.log(JSON.stringify(reply, null, 2));
        }),
      ),
  ).pipe(describe("Send a chat prompt through the relay")),
];

const cli = C.make("cllm").pipe(
  describe("Run open-weight models on Colab or Kaggle"),
  C.withSubcommands(commands),
);

main(C.run(cli, { version }));
