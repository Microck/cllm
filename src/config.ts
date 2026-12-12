import { Config, Context, Effect, FileSystem, Layer, Path, Schema as S } from "effect";
import { Hex } from "effect/encoding";
import { SecureRandom } from "effect/crypto";
import { homedir, platform } from "node:os";

export class Problem extends S.TaggedError<Problem>()("Problem", {
  message: S.String,
  status: S.Number,
  code: S.String,
}) {}

export const problem = (message: string, status = 400, code = "invalid_request_error") =>
  new Problem({ message, status, code });

const text = S.optionalKey(S.String);
const number = S.optionalKey(S.Number);
const bool = S.optionalKey(S.Boolean);
const list = S.optionalKey(S.Array(S.String));
const secret = S.optionalKey(S.RedactedFromValue(S.String));
const positive = S.Int.check(S.isGreaterThan(0));
const count = S.Int.check(S.isGreaterThanOrEqualTo(0));
const Provider = S.Literals(["colab", "kaggle"]);

export const tools = [
  "claude-code",
  "opencode",
  "agy",
  "gemini",
  "codex",
  "cursor",
  "qwen-code",
  "aider",
  "continue",
] as const;

export const mcpSnippet = { mcpServers: { cllm: { command: "cllm", args: ["mcp"] } } };

export const gpuNames = ["T4", "L4", "A100", "H100", "G4"] as const;
export const gpuMemory = { T4: 15, L4: 22.5, A100: 40, H100: 80, G4: 96, "2xT4": 30 };

export const Account = S.Struct({
  name: S.String.check(S.isPattern(/^[a-zA-Z0-9][a-zA-Z0-9_-]*$/)),
  provider: Provider.pipe(S.withDecodingDefaultKey(Effect.succeed("kaggle" as const))),
  user: text,
  gpu: S.optionalKey(S.Literals(gpuNames)),
  auth: S.optionalKey(S.Literals(["oauth2", "adc"])),
  colab_bin: text,
  kaggle_json: text,
  kaggle_config_dir: text,
  kaggle_home: text,
  access_token: text,
  kernel_slug: text,
  kernel_title: text,
  disabled: bool,
});

export interface Account extends S.Schema.Type<typeof Account> {}

const autoscale = S.Struct({
  enabled: S.optionalKey(S.Boolean),
  min_backends: S.optionalKey(count),
  max_backends: S.optionalKey(positive),
  sessions_per_backend: S.optionalKey(positive),
  slots_per_backend: S.optionalKey(positive),
  idle_stop_minutes: number,
  session_active_seconds: number,
  queue_timeout_seconds: number,
  load_timeout_minutes: number,
  manual_queue_timeout_minutes: number,
  max_wait_seconds: number,
  min_quota_hours: number,
  fail_cooldown_minutes: number,
  queue_cooldown_minutes: number,
  max_queued_per_model: S.optionalKey(positive),
  spare_backends: S.optionalKey(count),
});

export const defaults = { colab: "qwen4-35b-a3b-cyber", kaggle: "qwen3.6-35b-abliterated" };

export const Settings = S.Struct({
  runtime: S.optionalKey(Provider),
  accounts: S.Array(Account),
  default_model: text,
  default_image_model: text,
  default_video_model: text,
  account_allow_prefixes: list,
  relay_host: text,
  relay_port: S.optionalKey(positive.check(S.isLessThanOrEqualTo(65535))),
  gateway_api_key: secret,
  hf_token: secret,
  remote_enabled: bool,
  litellm_enabled: bool,
  litellm_port: number,
  local_fallback: S.optionalKey(S.Struct({ enabled: S.Boolean, url: text, api_key: secret })),
  cloudflared_bin: text,
  kernel_slug: text,
  kaggle_bin: text,
  extra_server_args: list,
  llamacpp_build: text,
  llamacpp_repo: text,
  llamacpp_ref: text,
  desired_pool: S.optionalKey(count),
  session_seconds: S.optionalKey(positive),
  prelaunch_lead_seconds: number,
  health_interval_seconds: S.optionalKey(positive),
  health_fail_limit: S.optionalKey(positive),
  autoscale: S.optionalKey(autoscale),
  rendezvous: S.optionalKey(S.Literals(["gist", "ntfy"])),
  rendezvous_secret: secret,
  ntfy_server: text,
  gist_id: text,
  gist_token: secret,
  gist_user: text,
  swarm: S.optionalKey(S.Struct({ enabled: bool, hub_key: secret, hub_url: text, spec_k: number })),
  allowed_hosts: list,
});

export function normalize(raw: typeof Settings.Type) {
  const runtime =
    raw.runtime ?? (raw.accounts.some((a) => a.provider === "colab") ? "colab" : "kaggle");

  const port = raw.relay_port ?? 8080;

  return {
    ...raw,
    ntfy_server: (raw.ntfy_server ?? "https://ntfy.sh").replace(/\/+$/, ""),
    runtime,
    default_model: raw.default_model ?? defaults[runtime],
    relay_port: port,
    relay_host: raw.relay_host ?? "127.0.0.1",
    base: `http://127.0.0.1:${port}`,
    session_seconds: raw.session_seconds ?? 39600,
    prelaunch_lead_seconds: raw.prelaunch_lead_seconds ?? 1500,
    autoscale: {
      enabled: true,
      max_backends: 3,
      sessions_per_backend: 2,
      slots_per_backend: 2,
      session_active_seconds: 900,
      idle_stop_minutes: 45,
      queue_timeout_seconds: 240,
      load_timeout_minutes: 25,
      manual_queue_timeout_minutes: 120,
      max_wait_seconds: 1200,
      min_quota_hours: 1.5,
      fail_cooldown_minutes: 20,
      queue_cooldown_minutes: 30,
      max_queued_per_model: 2,
      spare_backends: 1,
      ...raw.autoscale,
      min_backends: Math.max(raw.desired_pool ?? 0, raw.autoscale?.min_backends ?? 0),
    },
  };
}

export type Settings = ReturnType<typeof normalize>;

export const restrictedKeys = new Set(["", "sk-change-me", "sk-cllm-local", "changeme"]);

export const outputBudget = (context: number) =>
  context >= 65536 ? 32768 : Math.min(16384, Math.floor(context / 2));

// Dense models slow down at depth. A measured reserve lets other models compact later.
export function compactAt(key: string, ctx: number, reserve?: number) {
  const floor = Math.min(8192, ctx);

  if (reserve !== undefined) return Math.max(floor, ctx - reserve);

  if (key.toLowerCase().includes("256k"))
    return ctx > 220000 ? 150000 : Math.max(floor, ctx - 20000);

  return ctx > 130000 ? 90000 : Math.max(1, Math.floor(ctx * 0.84));
}

export const defaultColabGpu = "L4";

export const selectedGpu = (c: Settings, provider = c.runtime) =>
  provider === "colab"
    ? (c.accounts.find((a) => a.provider === "colab")?.gpu ?? defaultColabGpu)
    : "2xT4";

export const gpu = (account?: Account) =>
  account?.provider === "colab" ? (account.gpu ?? defaultColabGpu) : "2xT4";

const args = S.optionalKey(S.Array(S.Union([S.String, S.Number])));

const Entry = S.Struct({
  hf: text,
  alias_of: text,
  provider: S.optionalKey(Provider),
  runtime: text,
  kind: S.optionalKey(S.Literals(["chat", "image", "video"])),
  quant: text,
  file: text,
  ctx: S.optionalKey(positive),
  compact_reserve: S.optionalKey(positive),
  vram_gb: number,
  active_b: number,
  desc: text,
  tags: list,
  args,
  template: text,
  mmproj: text,
  mmproj_repo: text,
  image_max_tokens: number,
  pipeline: text,
  opts: S.optionalKey(S.JsonObject),
  setup: text,
  start: text,
  start_timeout: number,
  llamacpp_build: text,
  llamacpp_ref: text,
  llamacpp_repo: text,
  prefer_cached_binary: bool,
  stages: number,
  layers_per_stage: S.optionalKey(S.Array(S.Number)),
  total_layers: number,
  hidden_dim: number,
  num_heads: number,
  num_kv_heads: number,
  head_dim: number,
  num_experts: number,
  vocab_size: number,
  dataset: text,
  spec_k: number,
  draft_model: text,
  draft_file: text,
  draft_hf: text,
  draft_quant: text,
  draft_ngld: number,
  draft_args: args,
});

export type Entry = typeof Entry.Type;

const Registry = S.Struct({
  models: S.Record(S.String, Entry),
  engines: S.optionalKey(S.Record(S.String, Entry)),
});

const engines = ["llama.cpp", "vllm", "custom", "diffusers", "comfyui", "fastvideo", "swarm"];

export interface Model extends Entry {
  readonly key: string;
  readonly target: string;
  readonly hf: string;
  readonly ctx: number;
  readonly runtime: string;
  readonly kind: "image" | "video" | "chat";
  readonly engine?: string;
}

function incomplete(entry: Entry, runtime: string) {
  return (
    (runtime === "custom" && !entry.start) ||
    (runtime === "llama.cpp" && !entry.file && !entry.quant)
  );
}

export const resolveCatalog = Effect.fn("catalog.resolve")(function* (
  registry: typeof Registry.Type,
) {
  const models = new Map<string, Model>();

  for (const [key, original] of Object.entries(registry.models)) {
    let entry = original,
      target = key;

    const seen = new Set([key]);

    while (entry.alias_of) {
      target = entry.alias_of;
      const parent = registry.models[target];

      if (!Object.hasOwn(registry.models, target) || !parent || seen.has(target))
        return yield* problem(`Invalid model alias ${key} -> ${target}`);
      seen.add(target);
      entry = { ...parent, ...entry, alias_of: parent.alias_of };
    }

    const name = entry.runtime ?? "llama.cpp";
    const engine = engines.includes(name) ? undefined : name;

    if (engine && !Object.hasOwn(registry.engines ?? {}, engine))
      return yield* problem(`Unknown engine ${name} in ${key}`);
    const resolved = engine ? { ...registry.engines?.[engine], ...entry } : entry;
    const runtime = engine ? "custom" : name;

    const kind =
      resolved.kind ??
      (runtime === "diffusers"
        ? "image"
        : ["comfyui", "fastvideo"].includes(runtime)
          ? "video"
          : "chat");

    if (!resolved.hf || incomplete(resolved, runtime))
      return yield* problem(`Incomplete ${runtime} configuration for ${key} in models.yaml`);
    models.set(key, {
      ...resolved,
      key,
      target,
      hf: resolved.hf,
      ctx: resolved.ctx ?? 32768,
      engine,
      runtime,
      kind,
    });
  }

  return models;
});

export type Catalog = ReadonlyMap<string, Model>;

export const randomKey = Effect.fn("config.randomKey")(function* (bytes = 32) {
  return Hex.encode(yield* (yield* SecureRandom.SecureRandom).randomBytes(bytes));
});

export const atomicWrite = Effect.fn("files.replace")(function* (file: string, content: string) {
  const fs = yield* FileSystem.FileSystem;
  const directory = (yield* Path.Path).dirname(file);
  yield* fs.makeDirectory(directory, { recursive: true, mode: 0o700 });
  const staging = yield* fs.makeTempFileScoped({ directory, prefix: ".cllm-" });
  yield* fs.writeFileString(staging, content);
  yield* fs.rename(staging, file);
}, Effect.scoped);

const makeHome = Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;

  const home = yield* Config.String(platform() === "win32" ? "USERPROFILE" : "HOME").pipe(
    Config.withDefault(homedir()),
  );

  const base =
    platform() === "win32"
      ? yield* Config.String("APPDATA").pipe(
          Config.withDefault(path.join(home, "AppData", "Roaming")),
        )
      : yield* Config.String("XDG_CONFIG_HOME").pipe(
          Config.withDefault(path.join(home, ".config")),
        );

  const expand = (file: string) => path.resolve(file.replace(/^~(?=[\\/]|$)/, () => home));
  const pkg = yield* path.fromFileUrl(new URL("../", import.meta.url));

  const root = expand(
    yield* Config.String("CLLM_ROOT").pipe(Config.withDefault(path.join(base, "cllm"))),
  );

  const file = (...parts: string[]) => path.join(root, ...parts);
  const asset = (...parts: string[]) => path.join(pkg, ...parts);

  const config = file("config.yaml"),
    models = file("models.yaml");

  const yaml = Effect.promise(() => import("yaml"));

  const readYaml = Effect.fn("config.readYaml")(function* (filename: string) {
    const source = yield* fs.readFileString(filename);
    const doc = (yield* yaml).parseDocument(source);

    if (doc.errors.length)
      return yield* problem(
        `Invalid YAML in ${filename} at line ${doc.errors[0]?.linePos?.[0]?.line ?? "?"}`,
      );

    return doc;
  });

  const load = Effect.fn("config.load")(function* () {
    const doc = yield* readYaml(config);

    const raw = yield* S.decodeUnknownEffect(Settings)(doc.toJS()).pipe(
      Effect.mapError(() =>
        problem(`Invalid settings in ${config}. Check accounts, runtime, ports and autoscale.`),
      ),
    );

    if (new Set(raw.accounts.map((a) => a.name)).size !== raw.accounts.length)
      return yield* problem("Duplicate account name");

    return normalize(raw);
  });

  const catalog = Effect.fn("config.catalog")(function* () {
    const doc = yield* readYaml(models);

    return yield* resolveCatalog(yield* S.decodeUnknownEffect(Registry)(doc.toJS()));
  });

  const edit = Effect.fn("config.edit")(function* (
    changes: ReadonlyArray<readonly [string[], unknown]>,
    filename = config,
  ) {
    const doc = yield* readYaml(filename);

    for (const [keys, value] of changes) doc.setIn(keys, value);
    yield* atomicWrite(filename, doc.toString({ lineWidth: 0 }));
  });

  const initialize = Effect.fn("config.initialize")(function* (
    settings: Partial<typeof Settings.Encoded>,
    backup = false,
  ) {
    if (backup && (yield* fs.exists(config))) yield* fs.copyFile(config, config + ".bak");
    yield* atomicWrite(
      config,
      (yield* yaml).stringify({
        accounts: [],
        default_model: defaults.kaggle,
        relay_host: "127.0.0.1",
        relay_port: 8080,
        gateway_api_key: "sk-" + (yield* randomKey()),
        rendezvous: "ntfy",
        rendezvous_secret: yield* randomKey(),
        autoscale: { enabled: true, idle_stop_minutes: 25, max_backends: 6 },
        ...settings,
      }),
    );
  });

  const prepare = Effect.fn("config.prepare")(function* (starter = true) {
    for (const directory of ["state", "logs"])
      yield* fs.makeDirectory(file(directory), { recursive: true, mode: 0o700 });

    if (!(yield* fs.exists(models))) yield* fs.copyFile(asset("models.yaml"), models);

    if (starter && !(yield* fs.exists(config))) yield* initialize({});
  });

  return {
    root,
    home,
    file,
    asset,
    expand,
    load,
    catalog,
    edit,
    initialize,
    prepare,
    config,
    models,
  };
});

export class Home extends Context.Service<Home, Effect.Success<typeof makeHome>>()("cllm/Home") {
  static readonly layer = Layer.effect(Home, makeHome);
}
