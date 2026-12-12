import { Config, Console, Effect, Predicate, FileSystem, Path, Redacted } from "effect";
import { applyEdits, modify, parse } from "jsonc-parser";
import type { ParseError } from "jsonc-parser";
import { parse as parseToml } from "smol-toml";
import { isMap, isSeq, parseDocument, stringify } from "yaml";
import { atomicWrite, tools, mcpSnippet, Home, problem } from "./config.js";
import type { Settings } from "./config.js";
import { array, object } from "./protocol.js";
import { Schema as S } from "effect";

type Tool = (typeof tools)[number];

const paths = {
  "claude-code": ".claude.json",
  opencode: ".config/opencode/opencode.jsonc",
  agy: ".gemini/antigravity-cli/mcp.json",
  gemini: ".gemini/settings.json",
  codex: ".codex/config.toml",
  cursor: ".cursor/mcp.json",
  "qwen-code": ".qwen/settings.json",
  aider: ".aider.conf.yml",
  continue: ".continue/config.yaml",
};

const modelsOnly = new Set<Tool>(["aider", "qwen-code", "continue"]);
const mcpOnly = new Set<Tool>(["agy", "gemini", "cursor"]);
const format = { formattingOptions: { insertSpaces: true, tabSize: 2, eol: "\n" } };

const update = (source: string, path: Array<string | number>, value: S.Json | undefined) =>
  applyEdits(source, modify(source, path, value, format));

function jsonConfig(
  tool: Exclude<Tool, "continue">,
  mcp: boolean,
  source: string,
  url: string,
  ctx: number,
) {
  const errors: Array<ParseError> = [];
  const text = source.trim() ? source : "{}\n";
  const root = S.decodeUnknownSync(S.JsonObject)(parse(text, errors, { allowTrailingComma: true }));

  if (errors.length) {
    throw Error("Invalid JSON");
  }

  if (tool === "qwen-code") {
    const providers = array(object(root.modelProviders).openai);

    if (providers.some((provider) => object(provider).id === "cllm")) {
      return source;
    }

    const entry = {
      id: "cllm",
      name: "cllm (cloud GPU)",
      envKey: "CLLM_API_KEY",
      baseUrl: url + "/v1",
      generationConfig: {
        timeout: 1_800_000,
        streamIdleTimeoutMs: 1_800_000,
        maxRetries: 1,
        contextWindowSize: ctx,
      },
    };

    let out = update(text, ["modelProviders", "openai"], [...providers, entry]);
    out = update(out, ["security", "auth", "selectedType"], "openai");

    return update(out, ["model", "name"], "cllm");
  }

  const section = tool === "opencode" ? (mcp ? "mcp" : "provider") : "mcpServers";

  if (Object.hasOwn(object(root[section]), "cllm")) {
    return source;
  }

  const endpoint = url + "/mcp";

  const servers = {
    opencode: { type: "remote", url: endpoint, enabled: true },
    gemini: { httpUrl: endpoint },
    cursor: { url: endpoint },
    "claude-code": { type: "http", url: endpoint },
    agy: mcpSnippet.mcpServers.cllm,
  };

  const provider = {
    npm: "@ai-sdk/openai-compatible",
    name: "cllm (cloud GPU)",
    options: { baseURL: url + "/v1", apiKey: "sk-cllm-local", timeout: 1_800_000 },
    models: {
      cllm: {
        name: "cllm",
        tool_call: true,
        reasoning: true,
        limit: { context: ctx, output: Math.min(32_768, ctx) },
      },
    },
  };

  const settings =
    tool === "opencode" && !mcp
      ? provider
      : tool === "aider" || tool === "codex"
        ? undefined
        : servers[tool];

  return update(text, [section, "cllm"], settings);
}

function continueConfig(source: string, url: string) {
  const doc = parseDocument(source);

  if (doc.errors.length || (doc.contents && !isMap(doc.contents))) {
    throw Error("Invalid Continue YAML");
  }

  if (!doc.contents || (isMap(doc.contents) && !doc.contents.items.length)) {
    doc.set("name", "cllm");
    doc.set("version", "0.0.1");
    doc.set("schema", "v1");
  }

  const models = doc.get("models");

  if (doc.has("models") && !isSeq(models)) {
    throw Error("Expected a list of models");
  }

  const entry = {
    name: "cllm (cloud GPU)",
    provider: "openai",
    model: "cllm",
    apiBase: url + "/v1",
    apiKey: "sk-cllm-local",
  };

  if (isSeq(models)) {
    for (const model of models.items) {
      if (
        !isMap(model) ||
        model.get("provider") !== entry.provider ||
        model.get("model") !== entry.model
      ) {
        continue;
      }

      if (model.get("apiBase") !== entry.apiBase) {
        throw Error("Continue already uses cllm with another API base");
      }

      return source;
    }

    models.add(doc.createNode(entry));
  } else {
    doc.set("models", [entry]);
  }

  return doc.toString({ lineWidth: 0 });
}

export function configure(tool: Tool, mcp: boolean, source: string, url: string, ctx = 131_072) {
  if (tool === "continue") {
    return continueConfig(source, url);
  }

  if (tool === "codex") {
    const current = parseToml(source);
    const group = mcp ? "mcp_servers" : "model_providers";
    const entries = current[group];

    if (Predicate.isObject(entries) && Object.hasOwn(entries, "cllm")) {
      return source;
    }

    const block = mcp
      ? '[mcp_servers.cllm]\ncommand = "cllm"\nargs = ["mcp"]'
      : `[model_providers.cllm]\nname = "cllm (cloud GPU)"\nbase_url = "${url}/v1"\nwire_api = "chat"\n\n[profiles.cllm]\nmodel_provider = "cllm"\nmodel = "cllm"`;

    const next = source.trimEnd() + "\n\n" + block + "\n";
    parseToml(next);

    return next;
  }

  if (tool === "aider") {
    const doc = parseDocument(source || "{}");

    if (doc.errors.length) {
      throw Error("Invalid YAML");
    }

    doc.set("openai-api-base", url + "/v1");
    doc.set("openai-api-key", "sk-cllm-local");
    doc.set("model", "openai/cllm");

    return doc.toString();
  }

  return jsonConfig(tool, mcp, source, url, ctx);
}

interface ConnectOptions {
  tool?: Tool;
  mcp: boolean;
  undo: boolean;
}

const read = Effect.fn("connect.read")(function* (file: string) {
  const fs = yield* FileSystem.FileSystem;

  return (yield* fs.exists(file)) ? yield* fs.readFileString(file) : null;
});

const readClient = Effect.fn("connect.readClient")(function* (
  tool: Tool,
  file: string,
  mcp: boolean,
  model: string,
) {
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;
  const source = yield* read(file);

  if (tool === "continue" && source === null) {
    const dir = path.dirname(file);

    if (!(yield* fs.exists(dir))) {
      return yield* problem("Start Continue once before setup.");
    }

    if (yield* fs.exists(path.join(dir, "config.json"))) {
      return yield* problem(
        "Continue uses a legacy config.json. Create config.yaml in Continue first.",
      );
    }
  }

  const needsContext = !mcp && (tool === "opencode" || tool === "qwen-code");
  const ctx = needsContext ? (yield* (yield* Home).catalog()).get(model)?.ctx : undefined;

  return { source, ctx };
});

const save = Effect.fn("connect.save")(function* (
  file: string,
  source: string | null,
  replacement: string,
  mode: string,
) {
  if (source === replacement) {
    return;
  }

  const backup = file + ".cllm-" + mode + ".bak";
  const original = yield* read(backup);

  if (original !== null) {
    return yield* problem(`Backup already exists at ${backup}. Undo the previous change first.`);
  }

  yield* atomicWrite(backup, JSON.stringify({ original: source, written: replacement }));
  yield* atomicWrite(file, replacement);
});

const undo = Effect.fn("connect.undo")(function* (
  file: string,
  mode: string,
  onlyMatching = false,
) {
  const fs = yield* FileSystem.FileSystem;
  const backup = file + ".cllm-" + mode + ".bak";
  const source = yield* read(backup);

  if (source === null) {
    return false;
  }

  const saved = yield* S.decodeEffect(
    S.fromJsonString(S.Struct({ original: S.NullOr(S.String), written: S.String })),
  )(source);

  if ((yield* read(file)) !== saved.written) {
    if (onlyMatching) {
      return false;
    }

    return yield* problem(`${file} changed since setup. Review ${backup} before restoring.`);
  }

  if (saved.original === null) {
    yield* fs.remove(file);
  } else {
    yield* atomicWrite(file, saved.original);
  }

  yield* fs.remove(backup);

  return true;
});

export const restoreClients = Effect.fn("connect.restoreClients")(function* () {
  const home = yield* Home;
  const path = yield* Path.Path;
  const fs = yield* FileSystem.FileSystem;
  const files = [...Object.values(paths), ".config/opencode/opencode.json", ".qwen/.env"];

  for (const relative of files) {
    const file = path.join(home.home, relative);

    // Either mode may be the outermost edit. Undo only the layer matching the current file.
    for (const mode of ["mcp", "models", "mcp"]) {
      yield* undo(file, mode, true);
    }

    for (const mode of ["mcp", "models"]) {
      if (yield* fs.exists(file + ".cllm-" + mode + ".bak")) {
        yield* Console.warn(`Kept changes and backup for ${file}.`);
      }
    }
  }
});

export const connect = Effect.fn("connect.tool")(function* (
  cfg: Settings,
  { tool, mcp, undo: restore }: ConnectOptions,
) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;

  const fileFor = Effect.fn("connect.location")(function* (id: Tool) {
    const file = path.join(home.home, paths[id]);

    if (id === "opencode" && !(yield* fs.exists(file)) && (yield* fs.exists(file.slice(0, -1)))) {
      return file.slice(0, -1);
    }

    return file;
  });

  const list = Effect.fn("connect.list")(function* () {
    const dirs = (yield* Config.String("PATH")).split(path.sep === "\\" ? ";" : ":");

    for (const id of tools) {
      const file = yield* fileFor(id);
      const bin = id === "claude-code" ? "claude" : id === "qwen-code" ? "qwen" : id;
      const names = path.sep === "\\" ? [bin + ".exe", bin + ".cmd"] : [bin];
      let installed = yield* fs.exists(id === "continue" ? path.dirname(file) : file);

      if (!installed && id !== "continue") {
        for (const dir of dirs) {
          if (
            (yield* Effect.forEach(names, (name) => fs.exists(path.join(dir, name)), {
              concurrency: 1,
            })).some(Boolean)
          ) {
            installed = true;
            break;
          }
        }
      }

      const mode = mcpOnly.has(id) ? "--mcp" : modelsOnly.has(id) ? "models" : "models or --mcp";

      yield* Console.log(`${id.padEnd(13)} ${installed ? "detected" : "not installed"}  ${mode}`);
    }

    return;
  });

  if (!tool) {
    return yield* list();
  }

  if (tool === "claude-code" && !mcp) {
    return yield* Console.log("The npm package includes claude-cllm. Run claude-cllm to use it.");
  }

  if (mcp && modelsOnly.has(tool)) {
    return yield* problem("This tool supports model setup only.");
  }

  if (!mcp && mcpOnly.has(tool)) {
    return yield* problem("This tool requires --mcp.");
  }

  const file = yield* fileFor(tool);
  const envFile = path.join(home.home, ".qwen", ".env");
  const mode = mcp ? "mcp" : "models";

  if (restore) {
    if (!(yield* undo(file, mode))) {
      return yield* problem(`No backup for ${file}`);
    }

    if (tool === "qwen-code") {
      yield* undo(envFile, mode);
    }

    return yield* Console.log(`Restored ${file}`);
  }

  const { source, ctx } = yield* readClient(tool, file, mcp, cfg.default_model);

  const replacement = yield* Effect.try({
    try: () => configure(tool, mcp, source ?? "", cfg.base, ctx),
    catch: () => problem(`Cannot edit ${file}. Check its syntax and existing cllm settings.`),
  });

  if (source === replacement) {
    return yield* Console.log("cllm is already configured.");
  }

  yield* save(file, source, replacement, mode);

  if (tool === "qwen-code") {
    const env = yield* read(envFile);

    if (!/^CLLM_API_KEY=/m.test(env ?? "")) {
      yield* save(envFile, env, (env ?? "") + "\nCLLM_API_KEY=sk-cllm-local\n", mode);
    }
  }

  yield* Console.log(
    `Configured ${file}. Undo with cllm connect ${tool}${mcp ? " --mcp" : ""} --undo`,
  );
});

export const liteConfig = Effect.fn("connect.litellm")(function* (cfg: Settings) {
  const home = yield* Home;

  const models = Array.from((yield* home.catalog()).values())
    .filter((m) => m.kind === "chat")
    .map((m) => m.key);

  const model_list = ["cllm", ...models].map((model_name) => ({
    model_name,
    litellm_params: {
      model: "openai/" + model_name,
      api_base: cfg.base + "/v1",
      api_key: "dummy",
      timeout: 1800,
      stream_timeout: 1800,
    },
  }));

  const file = home.file("litellm", "config.yaml");
  yield* atomicWrite(
    file,
    stringify({
      model_list,
      litellm_settings: {
        drop_params: true,
        request_timeout: 1800,
        num_retries: 0,
        telemetry: false,
      },
      general_settings: {
        master_key: cfg.gateway_api_key ? Redacted.value(cfg.gateway_api_key) : "sk-cllm-local",
      },
    }),
  );
  yield* Console.log(file);
});
