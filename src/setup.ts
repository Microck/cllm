import {
  Config,
  Path,
  Console,
  Effect,
  FileSystem,
  Option,
  Redacted,
  Schema as S,
  Stdio,
  Terminal,
} from "effect";
import {
  HttpClient,
  HttpClientRequest as Request,
  HttpClientResponse as Response,
} from "effect/http";
import {
  Account,
  defaultColabGpu,
  defaults,
  gpuNames,
  Home,
  normalize,
  problem,
} from "./config.js";
import type { Settings } from "./config.js";
import { readKaggleJson, kaggleUser } from "./providers.js";

const createGist = Effect.fn("config.gist")(function* (token: Redacted.Redacted<string>) {
  const req = Request.post("https://api.github.com/gists").pipe(
    Request.bearerToken(token),
    Request.bodyJsonUnsafe({
      public: false,
      description: "cllm rendezvous",
      files: { "README.txt": { content: "Private cllm status and control messages." } },
    }),
  );

  const res = yield* HttpClient.execute(req);

  if (res.status !== 201) {
    return yield* problem(`Could not create private gist (HTTP ${res.status})`);
  }

  const gist = yield* Response.schemaBodyJson(
    S.Struct({ id: S.String, owner: S.Struct({ login: S.String }) }),
  )(res);

  return { gist_id: gist.id, gist_user: gist.owner.login };
});

const accountFromFile = Effect.fn("accounts.fromFile")(function* ({
  spec,
  index,
  offline,
}: {
  spec: string;
  index: number;
  offline: boolean;
}) {
  const home = yield* Home;
  const named = spec.match(/^([\w-]+)=(.+)$/);
  const file = home.expand(named?.[2] ?? spec);
  const name = named?.[1] ?? `kg${index + 1}`;

  if ((yield* Path.Path).basename(file) === "access_token") {
    if (offline) {
      return yield* problem(
        "Use kaggle.json for offline setup. A token requires a username lookup.",
      );
    }

    const account = yield* S.decodeEffect(Account)({ name, access_token: file });

    return {
      ...account,
      user: yield* kaggleUser({ config: normalize({ accounts: [account] }), account }),
    };
  }

  const { username } = yield* readKaggleJson(file);

  return yield* S.decodeEffect(Account)({
    name,
    user: username,
    kaggle_json: file,
  });
});

interface Setup {
  provider?: Settings["runtime"];
  gpu?: (typeof gpuNames)[number];
  auth: "adc" | "oauth2";
  accounts: ReadonlyArray<string>;
  force: boolean;
  nonInteractive: boolean;
  noNetwork: boolean;
  apiKey?: Redacted.Redacted<string>;
  hfToken?: Redacted.Redacted<string>;
  githubToken?: Redacted.Redacted<string>;
  gistId?: string;
  gistUser?: string;
  noGist: boolean;
}

const selectAccounts = Effect.fn("config.selectAccounts")(function* (opts: Setup) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const interactive = !opts.nonInteractive && (yield* (yield* Stdio.Stdio).stdinIsTerminal);
  const terminal = yield* Terminal.Terminal;
  let provider = opts.provider;

  if (!provider && interactive) {
    yield* terminal.display("Runtime, 1 for Colab or 2 for Kaggle [1] ");
    const answer = (yield* terminal.readLine).trim().toLowerCase();

    if (!["", "1", "2", "colab", "kaggle"].includes(answer)) {
      return yield* problem("Choose Colab or Kaggle.");
    }

    provider = ["2", "kaggle"].includes(answer) ? "kaggle" : "colab";
  }

  provider ??= "colab";
  const specs = [...opts.accounts];

  if (provider === "kaggle" && !specs.length) {
    const path = yield* Path.Path;

    const dir = home.expand(
      yield* Config.String("KAGGLE_CONFIG_DIR").pipe(Config.withDefault("~/.kaggle")),
    );

    const file = path.join(dir, "kaggle.json");
    const token = path.join(dir, "access_token");

    if (yield* fs.exists(file)) {
      specs.push(file);
    } else if (yield* fs.exists(token)) {
      specs.push(token);
    } else if (interactive) {
      yield* terminal.display("Path to kaggle.json ");
      specs.push((yield* terminal.readLine).trim());
    } else {
      return yield* problem("Supply --account [NAME=]PATH to your kaggle.json");
    }
  }

  const accounts = yield* Effect.forEach(
    specs,
    (spec, index) => accountFromFile({ spec, index, offline: opts.noNetwork }),
    { concurrency: 1 },
  );

  if (provider === "colab") {
    let gpu = opts.gpu;

    if (!gpu && interactive && !opts.provider) {
      yield* terminal.display("GPU (T4, L4, A100, H100, G4) [L4] ");
      gpu = yield* S.decodeUnknownEffect(S.Literals(gpuNames))(
        (yield* terminal.readLine).trim().toUpperCase() || "L4",
      );
    }

    accounts.unshift({
      name: "colab",
      provider: "colab",
      auth: opts.auth,
      gpu: gpu ?? defaultColabGpu,
    });
  }

  if (new Set(accounts.map((a) => a.name)).size !== accounts.length) {
    return yield* problem("Duplicate account name");
  }

  return { provider, accounts };
});

export const setup = Effect.fn("config.setup")(function* (opts: Setup) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  yield* home.prepare(false);
  const old = (yield* fs.exists(home.config)) ? yield* home.load() : undefined;

  if (old?.accounts.length && !opts.force) {
    return yield* problem("Config already exists. Use --force to replace it and keep a backup.");
  }

  const { provider, accounts } = yield* selectAccounts(opts);
  const key = opts.apiKey ?? old?.gateway_api_key;
  const hfToken = opts.hfToken ?? old?.hf_token;

  const settings: Partial<typeof Settings.Encoded> = {
    runtime: provider,
    accounts,
    default_model: defaults[provider],
  };

  if (key) {
    Object.assign(settings, { gateway_api_key: Redacted.value(key) });
  }

  if (hfToken) {
    Object.assign(settings, { hf_token: Redacted.value(hfToken) });
  }

  if (old?.rendezvous_secret) {
    Object.assign(settings, { rendezvous_secret: Redacted.value(old.rendezvous_secret) });
  }

  if (opts.githubToken && !opts.noGist) {
    if (opts.noNetwork && !opts.gistId) {
      return yield* problem("--no-network needs --gist-id for gist setup");
    }

    const gist = opts.gistId
      ? { gist_id: opts.gistId, gist_user: opts.gistUser }
      : yield* createGist(opts.githubToken);

    Object.assign(settings, gist, {
      rendezvous: "gist",
      gist_token: Redacted.value(opts.githubToken),
    });
  }

  yield* home.initialize(settings, !!old);
  yield* Console.log(`Configured ${provider} in ${home.config}. Run cllm serve.`);
});

export const configureHfToken = Effect.fn("config.hfTokenCommand")(function* (
  cfg: Settings,
  opts: { token?: Redacted.Redacted<string>; fromCache: boolean; clear: boolean },
) {
  const home = yield* Home;

  if (opts.clear) {
    yield* home.edit([[["hf_token"], undefined]]);

    return yield* Console.log(`Cleared hf_token in ${home.config}.`);
  }

  let value = opts.token ? Redacted.value(opts.token).trim() : "";

  if (!value && opts.fromCache) {
    const fs = yield* FileSystem.FileSystem;
    const path = yield* Path.Path;

    const dir = home.expand(
      yield* Config.String("HF_HOME").pipe(Config.withDefault("~/.cache/huggingface")),
    );

    const tokenFile = path.join(dir, "token");

    if (yield* fs.exists(tokenFile)) {
      value = (yield* fs.readFileString(tokenFile)).trim();
    }

    if (!value) {
      const env = yield* Config.Redacted("HF_TOKEN").pipe(Config.option);

      if (Option.isSome(env)) {
        value = Redacted.value(env.value).trim();
      }
    }

    if (!value) {
      return yield* problem(`No Hugging Face token found in ${tokenFile} or HF_TOKEN.`);
    }
  }

  if (!value) {
    return yield* Console.log(cfg.hf_token ? "hf_token: configured" : "hf_token: not set");
  }

  yield* home.edit([[["hf_token"], value]]);
  yield* Console.log(`Saved hf_token in ${home.config}.`);
});
