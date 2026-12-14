import { Config, Context, Effect, FileSystem, Layer, Option, Path, Schema as S } from "effect";
import { Hex } from "effect/encoding";
import { SecureRandom } from "effect/crypto";
import { homedir, platform } from "node:os";

import { Entry, Provider } from "./model.js";
import type { Model } from "./model.js";

export type { Entry, Model } from "./model.js";

export class Problem extends S.TaggedError<Problem, { readonly brand: unique symbol }>()(
  "Problem",
  {
    message: S.String,
    status: S.Finite,
    code: S.String,
  },
) {}

export const problem = (message: string, status = 400, code = "invalid_request_error") =>
  Problem.make({ message, status, code });

const text = S.optionalKey(S.String);
const number = S.optionalKey(S.Finite);
const bool = S.optionalKey(S.Boolean);
const list = S.optionalKey(S.Array(S.String));
const secret = S.optionalKey(S.RedactedFromValue(S.String));
const positive = S.Int.check(S.isGreaterThan(0));
const count = S.Int.check(S.isGreaterThanOrEqualTo(0));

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

export type Account = typeof Account.Type;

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
  relay_port: S.optionalKey(positive.check(S.isLessThanOrEqualTo(65_535))),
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
    session_seconds: raw.session_seconds ?? 39_600,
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
  context >= 65_536 ? 32_768 : Math.min(16_384, Math.floor(context / 2));

// Dense models slow down at depth. A measured reserve lets other models compact later.
export function compactAt(key: string, ctx: number, reserve?: number) {
  const floor = Math.min(8192, ctx);

  if (reserve !== undefined) {
    return Math.max(floor, ctx - reserve);
  }

  if (key.toLowerCase().includes("256k")) {
    return ctx > 220_000 ? 150_000 : Math.max(floor, ctx - 20_000);
  }

  return ctx > 130_000 ? 90_000 : Math.max(1, Math.floor(ctx * 0.84));
}

export const defaultColabGpu = "L4";

export const selectedGpu = (c: Settings, provider = c.runtime) =>
  provider === "colab"
    ? (c.accounts.find((a) => a.provider === "colab")?.gpu ?? defaultColabGpu)
    : "2xT4";

export const gpu = (account?: Account) =>
  account?.provider === "colab" ? (account.gpu ?? defaultColabGpu) : "2xT4";

const Registry = S.Struct({
  models: S.Record(S.String, Entry),
  engines: S.optionalKey(S.Record(S.String, Entry)),
});

const engines = new Set([
  "llama.cpp",
  "vllm",
  "custom",
  "diffusers",
  "comfyui",
  "fastvideo",
  "swarm",
]);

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

      if (!Object.hasOwn(registry.models, target) || !parent || seen.has(target)) {
        return yield* problem(`Invalid model alias ${key} -> ${target}`);
      }

      seen.add(target);
      entry = Object.assign({}, parent, entry, { alias_of: parent.alias_of });
    }

    const name = entry.runtime ?? "llama.cpp";
    const engine = engines.has(name) ? undefined : name;

    if (engine && !Object.hasOwn(registry.engines ?? {}, engine)) {
      return yield* problem(`Unknown engine ${name} in ${key}`);
    }

    const resolved = engine ? { ...registry.engines?.[engine], ...entry } : entry;
    const runtime = engine ? "custom" : name;

    const kind =
      resolved.kind ??
      (runtime === "diffusers"
        ? "image"
        : ["comfyui", "fastvideo"].includes(runtime)
          ? "video"
          : "chat");

    if (!resolved.hf || incomplete(resolved, runtime)) {
      return yield* problem(`Incomplete ${runtime} configuration for ${key} in models.yaml`);
    }

    models.set(key, {
      ...resolved,
      key,
      target,
      hf: resolved.hf,
      ctx: resolved.ctx ?? 32_768,
      engine,
      runtime,
      kind,
    });
  }

  return models;
});

export type Catalog = ReadonlyMap<string, Model>;

export const resolveHfToken = Effect.fn("config.hfToken")(function* (cfg: Settings) {
  return (
    cfg.hf_token ??
    Option.getOrUndefined(yield* Config.Redacted("HF_TOKEN").pipe(Config.option))
  );
});

export const randomKey = Effect.fn("config.randomKey")(function* (bytes: number = 32) {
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

const makeHome = Effect.fn("config.makeHome")(function* (rootOverride?: string) {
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
    rootOverride ??
      (yield* Config.String("CLLM_ROOT").pipe(Config.withDefault(path.join(base, "cllm")))),
  );

  const file = (...parts: Array<string>) => path.join(root, ...parts);
  const asset = (...parts: Array<string>) => path.join(pkg, ...parts);

  const config = file("config.yaml"),
    models = file("models.yaml");

  const yaml = Effect.promise(() => import("yaml"));

  const readYaml = Effect.fn("config.readYaml")(function* (filename: string) {
    const source = yield* fs.readFileString(filename);
    const doc = (yield* yaml).parseDocument(source);

    if (doc.errors.length) {
      return yield* problem(
        `Invalid YAML in ${filename} at line ${doc.errors[0]?.linePos?.[0]?.line ?? "?"}`,
      );
    }

    return doc;
  });

  const load = Effect.fn("config.load")(function* () {
    const doc = yield* readYaml(config);

    const raw = yield* S.decodeUnknownEffect(Settings)(doc.toJS()).pipe(
      Effect.mapError(() =>
        problem(`Invalid settings in ${config}. Check accounts, runtime, ports and autoscale.`),
      ),
    );

    if (new Set(raw.accounts.map((a) => a.name)).size !== raw.accounts.length) {
      return yield* problem("Duplicate account name");
    }

    return normalize(raw);
  });

  const catalog = Effect.fn("config.catalog")(function* () {
    const doc = yield* readYaml(models);

    return yield* resolveCatalog(yield* S.decodeUnknownEffect(Registry)(doc.toJS()));
  });

  const edit = Effect.fn("config.edit")(function* (
    changes: ReadonlyArray<readonly [Array<string>, unknown]>,
    filename: string = config,
  ) {
    const doc = yield* readYaml(filename);

    for (const [keys, value] of changes) {
      if (value === undefined) {
        doc.deleteIn(keys);
      } else {
        doc.setIn(keys, value);
      }
    }

    yield* atomicWrite(filename, doc.toString({ lineWidth: 0 }));
  });

  const initialize = Effect.fn("config.initialize")(function* (
    settings: Partial<typeof Settings.Encoded>,
    backup = false,
  ) {
    if (backup && (yield* fs.exists(config))) {
      yield* fs.copyFile(config, config + ".bak");
    }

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
    for (const directory of ["state", "logs"]) {
      yield* fs.makeDirectory(file(directory), { recursive: true, mode: 0o700 });
    }

    if (!(yield* fs.exists(models))) {
      yield* fs.copyFile(asset("models.yaml"), models);
    }

    if (starter && !(yield* fs.exists(config))) {
      yield* initialize({});
    }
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

export class Home extends Context.Service<Home, Effect.Success<ReturnType<typeof makeHome>>>()(
  "cllm/Home",
) {
  static at(root?: string) {
    return Layer.effect(Home, makeHome(root));
  }

  static readonly layer = Home.at();
}
