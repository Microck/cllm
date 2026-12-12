import { Console, Effect, FileSystem, Path, Redacted, Schedule, Schema as S } from "effect";
import { Account, atomicWrite, gpu, Home, problem, randomKey } from "./config.js";
import type { Settings } from "./config.js";
import {
  Credentials,
  kaggle,
  kaggleUser,
  kernelStatus,
  pushKernel,
  renderKernel,
} from "./providers.js";
import { allowed, nowSeconds } from "./scheduler.js";
import { checked } from "./process.js";
import { latest } from "./rendezvous.js";

export const accounts = Effect.fn("accounts.manage")(function* (
  c: Settings,
  o: { action: "add" | "list"; token?: Redacted.Redacted<string>; name?: string },
) {
  if (o.action === "list") {
    if (!c.accounts.length) {
      yield* Console.log("No accounts. Run cllm init.");
    }

    for (const a of c.accounts) {
      yield* Console.log(
        `${a.name}  ${a.provider}  ${gpu(a)}  ${a.user ?? ""}${allowed(c, a) ? "" : " (disabled)"}`,
      );
    }

    return;
  }

  if (!o.token) {
    return yield* problem("Provide a Kaggle API token or kaggle.json contents.");
  }

  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;
  let index = 1;

  while (c.accounts.some((a) => a.name === `kg${index}`)) {
    index++;
  }

  const name = o.name ?? `kg${index}`;

  if (!S.is(Account.fields.name)(name) || c.accounts.some((a) => a.name === name)) {
    return yield* problem("Choose a valid, unused account name.");
  }

  const token = Redacted.value(o.token).trim();
  const classic = token.startsWith("{");

  if (classic) {
    yield* S.decodeEffect(Credentials)(token).pipe(
      Effect.mapError(() => problem("Expected kaggle.json with username and key.")),
    );
  } else if (!/^KGAT_\S+$/.test(token)) {
    return yield* problem("Expected a KGAT_ token or kaggle.json contents.");
  }

  const file = home.file("kaggle_accounts", name, classic ? "kaggle.json" : "access_token");

  if (yield* fs.exists(file)) {
    return yield* problem("This credential file already exists.");
  }

  const probe = yield* fs.makeTempDirectoryScoped({ directory: home.file("state") });
  const temporary = path.join(probe, "credential");
  yield* fs.writeFileString(temporary, token, { mode: 0o600 });
  const field = classic ? "kaggle_json" : "access_token";
  const account = yield* S.decodeEffect(Account)({ name, [field]: temporary });

  if (!allowed(c, account)) {
    return yield* problem("Account is outside account_allow_prefixes.");
  }

  const user = yield* kaggleUser({ config: c, account });
  yield* kaggle({ config: c, account, args: ["kernels", "list", "-m", "--page-size", "1"] });
  yield* atomicWrite(file, token);
  yield* home
    .edit([[["accounts"], [...c.accounts, { name, user, [field]: file }]]])
    .pipe(Effect.onError(() => fs.remove(file).pipe(Effect.orDie)));
  yield* Console.log(`Added ${name} (${user})`);
}, Effect.scoped);

const ref = (c: Settings, a: Account) =>
  `${a.user}/${a.kernel_slug ?? c.kernel_slug ?? "cllm-server"}`;

export const kstatus = Effect.fn("accounts.status")(function* (c: Settings, name?: string) {
  const selected = c.accounts.filter((a) => allowed(c, a) && (!name || name === a.name));

  if (!selected.length) {
    return yield* problem("No matching enabled accounts.");
  }

  yield* Effect.forEach(
    selected,
    (a) =>
      Effect.gen(function* () {
        if (a.provider === "colab") {
          const output = yield* checked({
            bin: a.colab_bin ?? "colab",
            args: ["--auth", a.auth ?? "oauth2", "sessions"],
          });

          const running = output.split("\n").some((l) => l.startsWith("[cllm-" + a.name + "-"));

          return yield* Console.log(a.name, running ? "RUNNING" : "IDLE");
        }

        yield* Console.log(a.name, yield* kernelStatus({ config: c, account: a, ref: ref(c, a) }));
      }),
    { concurrency: 3 },
  );
});

const buildCache = Effect.fn("accounts.buildCache")(function* (config: Settings, account: Account) {
  const home = yield* Home;
  const model = (yield* home.catalog()).get(config.default_model);

  if (!model || model.runtime !== "llama.cpp") {
    return yield* problem("Choose a llama.cpp default model first.");
  }

  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;
  const slug = "cllm-llamacpp-t4";

  const kernel = yield* renderKernel(
    { config, account, model, seconds: 3600, build: true },
    Redacted.make(yield* randomKey()),
  );

  const since = nowSeconds();
  const call = (...args: Array<string>) => kaggle({ config, account, args });
  yield* pushKernel({ config, account, kernel });

  const poll = Effect.gen(function* () {
    const event = yield* latest({
      cfg: config,
      account: account.name,
      since,
      channel: kernel.secret,
    });

    if (event?.event === "error") {
      return yield* problem("GPU build failed.");
    }

    const status = yield* kernelStatus({ config, account, ref: kernel.ref });

    if (["ERROR", "CANCELED", "CANCELLED"].includes(status)) {
      return yield* problem("GPU build failed.");
    }

    return event?.event === "built" && status === "COMPLETE";
  });

  yield* poll.pipe(
    Effect.repeat({ until: Boolean, schedule: Schedule.spaced("15 seconds") }),
    Effect.timeout("50 minutes"),
  );
  const dir = yield* fs.makeTempDirectoryScoped();
  yield* call(
    "kernels",
    "output",
    kernel.ref,
    "-p",
    dir,
    "-q",
    "-o",
    "--file-pattern",
    "^llamacpp-bin/.*",
  );

  if (
    !(yield* fs.readDirectory(dir, { recursive: true })).some(
      (f) => path.basename(f) === "llama-server",
    )
  ) {
    return yield* problem("Build output did not include llama-server.");
  }

  const id = `${account.user}/${slug}`;
  yield* fs.writeFileString(
    path.join(dir, "dataset-metadata.json"),
    JSON.stringify({ id, title: "cllm llama.cpp CUDA (T4/sm_75)", licenses: [{ name: "other" }] }),
  );
  const marker = home.file("state", account.name + ".cache");

  if (yield* fs.exists(marker)) {
    yield* call("datasets", "version", "-p", dir, "-m", "rebuild", "-r", "zip");
  } else {
    yield* call("datasets", "create", "-p", dir, "-r", "zip");
  }

  yield* atomicWrite(marker, id);
  yield* Console.log(`Registered ${id}`);
}, Effect.scoped);

export const cache = Effect.fn("accounts.cache")(function* (
  cfg: Settings,
  account: string | undefined,
  all: boolean,
) {
  const selected = cfg.accounts.filter(
    (a) => a.provider === "kaggle" && allowed(cfg, a) && (!account || a.name === account),
  );

  if (!selected.length) {
    return yield* problem("Choose a configured Kaggle account.");
  }

  yield* Effect.forEach(all ? selected : selected.slice(0, 1), (a) => buildCache(cfg, a), {
    concurrency: 1,
    discard: true,
  });
});
