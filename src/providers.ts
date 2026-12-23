import { Clock, Effect, FileSystem, Path, Redacted, Schedule, Schema as S, Stream } from "effect";
import { HttpClient, HttpClientRequest as Request } from "effect/http";
import { gzipSync } from "node:zlib";
import type { Job } from "./model.js";
import { channelKey } from "./worker/channel.js";
import { Home, gpu as accountGpu, problem, randomKey, resolveHfToken } from "./config.js";
import type { Account, Model, Settings } from "./config.js";
import { checked, run, start } from "./process.js";
import { latest } from "./rendezvous.js";

export interface Launch {
  readonly account: Account;
  readonly model: Model;
  readonly config: Settings;
  readonly seconds: number;
  readonly stage?: number;
  readonly build?: boolean;
}

function workerSettings(plan: Launch) {
  const { config: c, model: m } = plan;

  return {
    extra_server_args: c.extra_server_args ?? [],
    ntfy_server: c.ntfy_server,
    hub_key:
      m.runtime === "swarm" && c.swarm?.hub_key ? Redacted.value(c.swarm.hub_key) : undefined,
    hub_url: c.swarm?.hub_url,
    session_seconds: plan.seconds,
    build_only: plan.build ?? false,
    llamacpp_build: m.llamacpp_build ?? c.llamacpp_build ?? "b11425",
    llamacpp_ref: m.llamacpp_ref ?? c.llamacpp_ref ?? "master",
    llamacpp_repo: m.llamacpp_repo ?? c.llamacpp_repo ?? "https://github.com/ggml-org/llama.cpp",
    stage_idx: plan.stage ?? 0,
    spec_k: m.spec_k ?? c.swarm?.spec_k ?? 6,
  };
}

const writeMetadata = Effect.fn("kaggle.metadata")(function* (plan: Launch, dir: string) {
  const { config: c, account: a, model: m } = plan;
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;
  const home = yield* Home;
  const slug = plan.build ? "cllm-build-cache" : (a.kernel_slug ?? c.kernel_slug ?? "cllm-server");
  const ref = `${a.user}/${slug}`;

  if (!a.user) {
    return yield* problem(`Set the Kaggle username for ${a.name}`);
  }

  const cache = home.file("state", a.name + ".cache");
  const datasets = m.dataset ? [m.dataset] : [];

  if (!plan.build && (yield* fs.exists(cache))) {
    datasets.push((yield* fs.readFileString(cache)).trim());
  }

  yield* fs.writeFileString(
    path.join(dir, "kernel-metadata.json"),
    JSON.stringify({
      id: ref,
      title: plan.build ? slug : (a.kernel_title ?? slug),
      code_file: "server_kernel.py",
      language: "python",
      kernel_type: "script",
      is_private: true,
      enable_gpu: true,
      enable_internet: true,
      dataset_sources: datasets,
      competition_sources: [],
      kernel_sources: [],
    }),
  );

  return ref;
});

export const renderKernel = Effect.fn("kernel.render")(function* (
  plan: Launch,
  key: Redacted.Redacted<string>,
) {
  const { config: c, account: a, model: m } = plan;
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const path = yield* Path.Path;
  const workdir = a.provider === "colab" ? "/content/cllm" : "/kaggle/working";
  const gist = c.rendezvous === "gist";

  if (gist ? !c.gist_token || !c.gist_id : !c.rendezvous_secret) {
    return yield* problem("Configure rendezvous before launching. Run cllm init.");
  }

  const chatTemplate = m.template
    ? yield* fs.readFileString(
        (yield* fs.exists(home.file(m.template))) ? home.file(m.template) : home.asset(m.template),
      )
    : null;

  const secret = channelKey(
    c.rendezvous_secret ? Redacted.value(c.rendezvous_secret) : yield* randomKey(),
    Redacted.value(key),
  );

  const hfToken = yield* resolveHfToken(c);

  const job: Job = {
    ...m,
    ...workerSettings(plan),
    account: a.name,
    api_key: Redacted.value(key),
    chat_template: chatTemplate,
    rendezvous_secret: secret,
    gist_id: gist ? c.gist_id : undefined,
    gist_token: gist && c.gist_token ? Redacted.value(c.gist_token) : "",
    workdir,
    hf_token: hfToken ? Redacted.value(hfToken) : "",
    model_hf: m.hf,
    model_key: m.key,
  };

  const files: Record<string, string> = {};
  files["package.json"] = '{"type":"module"}';
  files["main.js"] = yield* fs.readFileString(home.asset("dist", "worker", "main.js"));

  if (["swarm", "comfyui", "fastvideo", "diffusers"].includes(m.runtime)) {
    files["gpu.py"] = yield* fs.readFileString(
      home.asset("kernel", m.runtime === "swarm" ? "shard.py" : "media.py"),
    );
  }

  if (m.runtime === "comfyui") {
    for (const name of ["comfy_video.py", "comfy_cllm_nodes.py"]) {
      files[name] = yield* fs.readFileString(home.asset("kernel", name));
    }
  }

  const template = yield* fs.readFileString(home.asset("kernel", "bootstrap.py"));

  const source = template.replace(
    "__CLLM_BUNDLE__",
    gzipSync(JSON.stringify({ job, files })).toString("base64"),
  );

  const dir = yield* fs.makeTempDirectoryScoped({
    directory: home.file("state"),
    prefix: "kernel-",
  });

  yield* fs.writeFileString(path.join(dir, "server_kernel.py"), source, { mode: 0o600 });
  const ref = a.provider === "kaggle" ? yield* writeMetadata(plan, dir) : "";

  return { dir, ref, source, secret: Redacted.make(secret) };
});

export const Credentials = S.fromJsonString(
  S.Struct({ username: S.NonEmptyString, key: S.RedactedFromValue(S.NonEmptyString) }),
);

export const credentialText = Effect.fn("kaggle.credentialText")(function* ({
  file,
}: {
  file: string;
}) {
  const fs = yield* FileSystem.FileSystem;
  const bytes = yield* fs.readFile(file);

  const encoding =
    bytes[0] === 0xff && bytes[1] === 0xfe
      ? "utf-16le"
      : bytes[0] === 0xfe && bytes[1] === 0xff
        ? "utf-16be"
        : "utf8";

  return new TextDecoder(encoding).decode(bytes).trim();
});

export const readKaggleJson = Effect.fn("kaggle.credentials")(function* (file: string) {
  return yield* S.decodeEffect(Credentials)(yield* credentialText({ file })).pipe(
    Effect.mapError(() => problem("Expected kaggle.json with username and key")),
  );
});

export const kaggleEnv = Effect.fn("kaggle.environment")(function* ({
  account: a,
}: {
  account: Account;
}) {
  const home = yield* Home;
  const env: Record<string, string | Redacted.Redacted<string> | undefined> = {};
  Object.assign(env, {
    KAGGLE_USERNAME: undefined,
    KAGGLE_KEY: undefined,
    KAGGLE_API_TOKEN: undefined,
    KAGGLE_CONFIG_DIR: home.file("state", "kaggle", a.name),
  });

  if (a.kaggle_json || a.kaggle_config_dir) {
    const path = yield* Path.Path;

    const creds = yield* readKaggleJson(
      home.expand(a.kaggle_json ?? path.join(a.kaggle_config_dir ?? "", "kaggle.json")),
    );

    if (a.user && creds.username !== a.user) {
      return yield* problem(`The Kaggle credentials do not match ${a.name}.`);
    }

    env.KAGGLE_USERNAME = creds.username;
    env.KAGGLE_KEY = creds.key;
  } else if (a.access_token || a.kaggle_home) {
    const path = yield* Path.Path;

    const file = home.expand(
      a.access_token ?? path.join(a.kaggle_home ?? "", ".kaggle", "access_token"),
    );

    const token = yield* credentialText({ file });

    if (!/^KGAT_\S+$/.test(token)) {
      return yield* problem(`Invalid Kaggle token for ${a.name}.`);
    }

    env.KAGGLE_API_TOKEN = Redacted.make(token);
  } else {
    return yield* problem(`Missing Kaggle credentials for ${a.name}`);
  }

  return env;
});

export const kaggle = Effect.fn("kaggle.execute")(function* ({
  config: c,
  account: a,
  args,
}: {
  config: Settings;
  account: Account;
  args: Array<string>;
}) {
  const env = yield* kaggleEnv({ account: a });

  const output = yield* run({ bin: c.kaggle_bin ?? "kaggle", args, options: { env } }).pipe(
    Effect.timeout("5 minutes"),
  );

  if (output.code === 0) {
    return output.stdout.trim();
  }

  if (
    /gpu.{0,50}(?:quota|limit).{0,30}(?:reached|exceed|exhaust)|(?:exceed|exhaust).{0,50}gpu.{0,20}quota/i.test(
      output.stderr + output.stdout,
    )
  ) {
    return yield* problem("Kaggle GPU quota exhausted.", 503, "quota_exhausted");
  }

  return yield* problem(
    `Kaggle ${args.slice(0, 2).join(" ")} failed. Check cllm kstatus.`,
    502,
    "command_failed",
  );
});

export const kaggleUser = Effect.fn("kaggle.user")(function* ({
  config,
  account,
}: {
  config: Settings;
  account: Account;
}) {
  const info = yield* kaggle({ config, account, args: ["config", "view"] });
  const user = info.match(/username:\s*([\w.-]+)/i)?.[1];

  if (!user || user === "None") {
    return yield* problem("Kaggle did not accept these credentials.");
  }

  return user;
});

export const kernelStatus = Effect.fn("kaggle.status")(function* ({
  config: c,
  account: a,
  ref,
}: {
  config: Settings;
  account: Account;
  ref: string;
}) {
  const output = yield* kaggle({ config: c, account: a, args: ["kernels", "status", ref] });

  return output.match(/has status "(?:\w+\.)?(\w+)"/i)?.[1]?.toUpperCase() ?? "UNKNOWN";
});

const release = Effect.fn("provider.release")(function* ({
  config,
  account,
  ref,
  file,
}: {
  config: Settings;
  account: Account;
  ref: string;
  file: string;
}) {
  const fs = yield* FileSystem.FileSystem;

  if (account.provider === "colab") {
    if (!ref.startsWith(`cllm-${account.name}-`) || !/^cllm-[\w-]+-[a-f0-9]{8}$/.test(ref)) {
      return yield* problem("Session does not match the Colab account.");
    }

    const bin = account.colab_bin ?? "colab";
    const auth = ["--auth", account.auth ?? "oauth2"];

    const stop = yield* run({ bin, args: [...auth, "stop", "-s", ref] }).pipe(
      Effect.timeout("30 seconds"),
    );

    if (stop.code !== 0) {
      if (!stop.stderr.includes(`Session '${ref}' not found`)) {
        return yield* problem(`colab stop exited with status ${stop.code}`, 502, "command_failed");
      }

      // Colab also reports "not found" when `colab new` was cut off after Google assigned the GPU
      // but before the CLI saved its name. That GPU still bills and is listed as [?], so forget
      // the session only when every running one has a name.
      const running = yield* checked({ bin, args: [...auth, "sessions"] }).pipe(
        Effect.timeout("30 seconds"),
      );

      if (running.includes("[?]")) {
        return yield* problem(
          `Colab has a running session without a name, which may be ${ref}. Check colab sessions and stop it with colab stop -s <endpoint>.`,
          409,
          "unnamed_session",
        );
      }
    }
  } else {
    const slug = account.kernel_slug ?? config.kernel_slug ?? "cllm-server";

    if (ref !== `${account.user}/${slug}` && ref !== `${account.user}/cllm-build-cache`) {
      return yield* problem("Session does not match the Kaggle account.");
    }

    yield* kaggle({ config, account, args: ["kernels", "delete", ref, "-y"] });
  }

  yield* fs.remove(file);
});

// Keep the exact provider ID until cleanup succeeds, including across a relay crash.
const track = Effect.fn("provider.track")(function* ({
  config,
  account,
  ref,
  dir,
}: {
  config: Settings;
  account: Account;
  ref: string;
  dir?: string;
}) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const file = home.file("state", account.name + ".session");
  yield* Effect.acquireRelease(
    Effect.gen(function* () {
      yield* fs
        .writeFileString(file, ref, { flag: "wx", mode: 0o600 })
        .pipe(
          Effect.mapError(() =>
            problem(`Cannot reserve ${account.name}. Check ${file} and run cllm down if needed.`),
          ),
        );

      if (dir) {
        yield* kaggle({ config, account, args: ["kernels", "push", "-p", dir] }).pipe(
          Effect.onError(() => fs.remove(file).pipe(Effect.orDie)),
        );
      }
    }),
    () =>
      release({ config, account, ref, file }).pipe(
        Effect.catch(() => Effect.logError(`Check ${ref} and run cllm down to retry cleanup.`)),
      ),
  );
});

export const pushKernel = ({
  config,
  account,
  kernel,
}: {
  config: Settings;
  account: Account;
  kernel: { dir: string; ref: string };
}) => track({ config, account, dir: kernel.dir, ref: kernel.ref });

export const recover = Effect.fn("provider.recover")(function* ({
  config,
  name,
}: {
  config: Settings;
  name?: string;
}) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const stopped: Array<string> = [];

  for (const account of config.accounts) {
    if (name && name !== account.name) {
      continue;
    }

    const file = home.file("state", account.name + ".session");

    if (!(yield* fs.exists(file))) {
      continue;
    }

    const ref = yield* fs.readFileString(file);
    yield* release({ config, account, ref, file });
    stopped.push(account.name);
  }

  return stopped;
});

const colabSession = Effect.fn("colab.session")(function* (
  plan: Launch,
  kernel: Effect.Success<ReturnType<typeof renderKernel>>,
) {
  const { account: a } = plan;
  const path = yield* Path.Path;
  const key = path.join(kernel.dir, "key");
  const name = `cllm-${a.name}-${yield* randomKey(4)}`;
  const auth = ["--auth", a.auth ?? "oauth2"];
  const gpu = accountGpu(a);
  const bin = a.colab_bin ?? "colab";
  yield* checked({ bin: "ssh-keygen", args: ["-q", "-t", "ed25519", "-N", "", "-f", key] });

  const allocate = Effect.gen(function* () {
    const allocation = yield* run({ bin, args: [...auth, "new", "-s", name, "--gpu", gpu] }).pipe(
      Effect.timeout("6 minutes"),
    );

    if (allocation.code === 0) {
      return;
    }

    if (
      /while allocating|allocation refused|service unavailable|timed out/i.test(
        allocation.stderr + allocation.stdout,
      )
    ) {
      return yield* problem(`Waiting for a Colab ${gpu}`, 503, "capacity");
    }

    return yield* problem(
      "Colab refused allocation. Check colab usage and your selected GPU.",
      503,
      "allocation",
    );
  });

  // A timed-out allocation may still have created the named session.
  yield* track({ config: plan.config, account: a, ref: name });
  yield* allocate.pipe(
    Effect.retry({
      while: (e) => "code" in e && e.code === "capacity",
      schedule: Schedule.spaced("30 seconds"),
    }),
  );

  const ssh = yield* start({
    bin,
    args: [...auth, "ssh", "-s", name, "-i", key, "--", "python3", "-u", "-"],
    options: {
      stdin: Stream.make(new TextEncoder().encode(kernel.source)),
      stdout: "ignore",
      stderr: "ignore",
    },
  });

  return {
    disconnected: ssh.exitCode.pipe(
      Effect.andThen(problem(`Colab session ${name} ended`, 503, "session_ended")),
    ),
  };
});

export const healthy = Effect.fn("backend.health")(
  function* ({ url, key }: { url: string; key?: Redacted.Redacted<string> }) {
    const req = Request.get(url + "/health");
    const response = yield* HttpClient.execute(key ? Request.bearerToken(req, key) : req);
    yield* response.text;

    return response.status >= 200 && response.status < 300;
  },
  Effect.timeout("10 seconds"),
  Effect.orElseSucceed(() => false),
);

export const hostKernel = Effect.fn("kernel.host")(function* (
  plan: Launch,
  onBoot: () => void,
  onReady: (url: string, key: Redacted.Redacted<string>) => void,
) {
  const { config, account } = plan;
  const key = Redacted.make("cllm-" + (yield* randomKey(16)));
  const kernel = yield* renderKernel(plan, key);
  const since = Math.floor((yield* Clock.currentTimeMillis) / 1000) - 5;
  let disconnected: Effect.Success<ReturnType<typeof colabSession>>["disconnected"] = Effect.never;

  if (account.provider === "colab") {
    ({ disconnected } = yield* colabSession(plan, kernel));
  } else {
    yield* pushKernel({ config, account, kernel });
  }

  let nextStatus = since + 60;

  const poll = Effect.gen(function* () {
    const event = yield* latest({
      cfg: config,
      account: account.name,
      since,
      channel: kernel.secret,
    }).pipe(
      Effect.catch((error) =>
        Effect.as(
          Effect.logWarning("Worker announcement unavailable", account.name, error._tag),
          undefined,
        ),
      ),
    );

    const now = Math.floor((yield* Clock.currentTimeMillis) / 1000);

    if (account.provider === "kaggle" && now >= nextStatus) {
      nextStatus = now + 60;

      const status = yield* kernelStatus({ config, account, ref: kernel.ref }).pipe(
        Effect.catchTag("Problem", (e) =>
          e.code === "command_failed" ? Effect.succeed("UNKNOWN") : Effect.fail(e),
        ),
      );

      if (["COMPLETE", "ERROR", "CANCELED", "CANCELLED"].includes(status)) {
        return yield* problem(`Kaggle kernel ${kernel.ref} ended before startup (${status}).`, 503);
      }

      if (status === "RUNNING") {
        onBoot();
      }
    }

    if (!event) {
      return false;
    }

    onBoot();

    if (["error", "crash", "stopped"].includes(event.event)) {
      return yield* problem(`${account.name} failed at ${event.stage ?? event.event}`, 503);
    }

    if (!event.url || !["alive", "ready"].includes(event.event)) {
      return false;
    }

    if (!(yield* healthy({ url: event.url, key }))) {
      return false;
    }

    onReady(event.url, key);

    return true;
  });

  const monitor = poll.pipe(
    Effect.repeat({ until: (ready) => ready, schedule: Schedule.spaced("10 seconds") }),
    Effect.andThen(Effect.never),
  );

  return yield* Effect.raceFirst(monitor, disconnected);
}, Effect.scoped);
