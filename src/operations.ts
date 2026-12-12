import { allowed } from "./scheduler.js";
import { recover, kaggleEnv } from "./providers.js";
import {
  Config,
  Clock,
  Console,
  Effect,
  FileSystem,
  Path,
  Redacted,
  Schedule,
  Stdio,
  Stream,
  Terminal,
} from "effect";
import { HttpClient, HttpClientRequest as Request } from "effect/http";
import { outputBudget, restrictedKeys, atomicWrite, Home, problem } from "./config.js";
import type { Settings } from "./config.js";
import { checked, run, start } from "./process.js";
import { array, object, string } from "./protocol.js";
import type { Json } from "./protocol.js";
import { online, request, version } from "./runtime.js";
import { platform, arch } from "node:os";

const xml = (value: string) =>
  value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

const label = "com.cllm.serve";
const serviceQuote = (s: string) => JSON.stringify(s.replaceAll("%", "%%"));

export function serviceFile(
  os: "linux" | "darwin",
  root: string,
  node: string,
  script: string,
  path: string,
) {
  if (os === "linux") {
    return `[Unit]
Description=cllm model gateway
After=network-online.target

[Service]
Type=simple
Environment=${serviceQuote("CLLM_ROOT=" + root)}
Environment=${serviceQuote("PATH=" + path)}
ExecStart=${serviceQuote(node)} ${serviceQuote(script)} serve
Restart=on-failure
TimeoutStopSec=90

[Install]
WantedBy=default.target
`;
  }

  return `<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>Label</key><string>${label}</string>
<key>ProgramArguments</key><array><string>${xml(node)}</string><string>${xml(script)}</string><string>serve</string></array>
<key>EnvironmentVariables</key><dict><key>CLLM_ROOT</key><string>${xml(root)}</string><key>PATH</key><string>${xml(path)}</string></dict>
<key>RunAtLoad</key><true/><key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
<key>StandardOutPath</key><string>${xml(root)}/logs/serve.log</string>
<key>StandardErrorPath</key><string>${xml(root)}/logs/serve.log</string>
</dict></plist>`;
}

function windowsTask(root: string, node: string, script: string) {
  return `<?xml version="1.0" encoding="UTF-8"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
<Triggers><LogonTrigger><Enabled>true</Enabled></LogonTrigger></Triggers>
<Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><ExecutionTimeLimit>PT0S</ExecutionTimeLimit></Settings>
<Actions Context="Author"><Exec><Command>${xml(node)}</Command><Arguments>"${xml(script)}" serve --root "${xml(root)}"</Arguments><WorkingDirectory>${xml(root)}</WorkingDirectory></Exec></Actions>
</Task>`;
}

interface Install {
  print: boolean;
  uninstall: boolean;
  noStart: boolean;
}

export const service = Effect.fn("service.install")(function* (opts: Install) {
  const home = yield* Home;
  const path = yield* Path.Path;
  const fs = yield* FileSystem.FileSystem;
  const os = platform();

  if (os !== "linux" && os !== "darwin" && os !== "win32") {
    return yield* problem("Unsupported service manager. Run cllm serve.");
  }

  const file =
    os === "linux"
      ? path.join(home.home, ".config", "systemd", "user", "cllm.service")
      : os === "darwin"
        ? path.join(home.home, "Library", "LaunchAgents", label + ".plist")
        : home.file("state", "cllm-task.xml");

  if (opts.uninstall && !opts.print) {
    if (!(yield* fs.exists(file))) {
      return;
    }

    const installed = yield* fs.readFileString(file);
    const expected = os === "linux" ? serviceQuote("CLLM_ROOT=" + home.root) : xml(home.root);

    if (!installed.includes(expected)) {
      return yield* problem(`The login service belongs to another configuration. Check ${file}.`);
    }
  } else {
    const script = home.asset("dist", "cli.js");

    const content =
      os === "win32"
        ? windowsTask(home.root, process.execPath, script)
        : serviceFile(os, home.root, process.execPath, script, yield* Config.String("PATH"));

    if (opts.print) {
      return yield* Console.log(content);
    }

    yield* home.prepare();
    yield* atomicWrite(file, content);
  }

  const register = Effect.fn("service.register")(function* () {
    if (os === "win32") {
      const task = ["/TN", "cllm serve"];

      if (opts.uninstall) {
        yield* checked({ bin: "schtasks", args: ["/Delete", ...task, "/F"] });
      } else {
        yield* checked({ bin: "schtasks", args: ["/Create", ...task, "/XML", file, "/F"] });

        if (!opts.noStart) {
          yield* checked({ bin: "schtasks", args: ["/Run", ...task] });
        }
      }
    } else if (os === "darwin") {
      const domain = `gui/${process.getuid?.()}`;
      const loaded = yield* run({ bin: "launchctl", args: ["print", domain + "/" + label] });

      if (loaded.code === 0) {
        yield* checked({ bin: "launchctl", args: ["bootout", domain, file] });
      }

      if (!opts.uninstall && !opts.noStart) {
        yield* checked({ bin: "launchctl", args: ["bootstrap", domain, file] });
      }
    } else {
      if (!opts.uninstall) {
        yield* checked({ bin: "systemctl", args: ["--user", "daemon-reload"] });
      }

      yield* checked({
        bin: "systemctl",
        args: [
          "--user",
          opts.uninstall ? "disable" : "enable",
          ...(!opts.noStart || opts.uninstall ? ["--now"] : []),
          "cllm.service",
        ],
      });
    }
  });

  yield* register();

  if (opts.uninstall) {
    yield* fs.remove(file);
  }

  yield* Console.log(opts.uninstall ? "Removed cllm service" : `Installed ${file}`);
});

const cloudflared = Effect.fn("tunnel.binary")(function* (cfg: Settings) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;

  if (cfg.cloudflared_bin) {
    return home.expand(cfg.cloudflared_bin);
  }

  const os = platform();
  const bin = home.file("bin", os === "win32" ? "cloudflared.exe" : "cloudflared");

  if (yield* fs.exists(bin)) {
    return bin;
  }

  const installed = yield* run({ bin: "cloudflared", args: ["--version"] }).pipe(
    Effect.map((r) => r.code === 0),
    Effect.catchTag("Problem", () => Effect.succeed(false)),
  );

  if (installed) {
    return "cloudflared";
  }

  const cpu = arch() === "x64" ? "amd64" : arch();

  const asset =
    os === "win32"
      ? `cloudflared-windows-${cpu}.exe`
      : `cloudflared-${os}-${cpu}${os === "darwin" ? ".tgz" : ""}`;

  const res = yield* HttpClient.get(
    "https://github.com/cloudflare/cloudflared/releases/latest/download/" + asset,
  );

  if (res.status !== 200) {
    return yield* problem("Install cloudflared or set cloudflared_bin.");
  }

  yield* fs.makeDirectory(home.file("bin"), { recursive: true });
  const tmp = yield* fs.makeTempDirectoryScoped({ directory: home.file("bin") });
  const path = yield* Path.Path;
  const src = path.join(tmp, asset);
  yield* Stream.run(res.stream, fs.sink(src));

  if (os === "darwin") {
    yield* checked({ bin: "tar", args: ["-xzf", src, "-C", tmp, "cloudflared"] });
  }

  yield* fs.rename(os === "darwin" ? path.join(tmp, "cloudflared") : src, bin);
  yield* fs.chmod(bin, 0o700);

  return bin;
}, Effect.scoped);

export const tunnel = Effect.fn("tunnel.run")(function* (cfg: Settings, port?: number) {
  const key = cfg.gateway_api_key && Redacted.value(cfg.gateway_api_key).trim();

  if (restrictedKeys.has(key ?? "")) {
    return yield* problem("Set gateway_api_key before opening a tunnel.");
  }

  const binary = yield* cloudflared(cfg);
  const target = port ?? (cfg.litellm_enabled ? (cfg.litellm_port ?? 4000) : cfg.relay_port);

  const session = Effect.gen(function* () {
    const child = yield* start({
      bin: binary,
      args: [
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        "http2",
        "--url",
        `http://127.0.0.1:${target}`,
      ],
    });

    const lines = Stream.merge(child.stdout, child.stderr).pipe(
      Stream.decodeText(),
      Stream.splitLines,
    );

    yield* Stream.runForEach(lines, (line) => {
      const url = line.match(/https:\/\/[\w-]+\.trycloudflare\.com/)?.[0];

      return url ? Console.log("cllm tunnel", url) : Effect.void;
    });

    return yield* problem("Tunnel closed.", 502, "tunnel_closed");
  }).pipe(Effect.scoped);

  return yield* session.pipe(
    Effect.retry({ times: 4, schedule: Schedule.exponential("2 seconds") }),
  );
});

const checkConfiguration = Effect.fn("diagnostics.configuration")(function* (cfg: Settings) {
  const home = yield* Home;
  const models = yield* home.catalog();

  if (!models.has(cfg.default_model)) {
    return yield* problem("Unknown default model. Run cllm model <key>.");
  }

  yield* Console.log(
    `OK  ${models.size} models, ${cfg.accounts.length} accounts, ${cfg.runtime} selected`,
  );

  const model = models.get(cfg.default_model);

  const accounts = cfg.accounts.filter(
    (a) => allowed(cfg, a) && a.provider === (model?.provider ?? cfg.runtime),
  );

  if (!accounts.length && !cfg.local_fallback?.enabled) {
    return yield* problem("No enabled account for the default model. Run cllm init.");
  }

  for (const a of accounts) {
    if (a.provider === "kaggle") {
      if (!a.user) {
        return yield* problem(`Set the username for ${a.name}.`);
      }

      yield* kaggleEnv({ account: a });
    }

    yield* Console.log(`OK  ${a.name} configured for ${a.provider}`);
  }

  if (accounts.length) {
    if (cfg.rendezvous === "gist" ? !cfg.gist_token || !cfg.gist_id : !cfg.rendezvous_secret) {
      return yield* problem("Rendezvous is incomplete. Run cllm init.");
    }

    yield* checkRendezvous(cfg);
  }
});

const checkRendezvous = Effect.fn("diagnostics.rendezvous")(function* (cfg: Settings) {
  const req =
    cfg.rendezvous === "gist" && cfg.gist_token
      ? Request.get(`https://api.github.com/gists/${cfg.gist_id}`).pipe(
          Request.bearerToken(cfg.gist_token),
        )
      : Request.get(cfg.ntfy_server + "/v1/health");

  const reachable = yield* HttpClient.execute(req).pipe(
    Effect.flatMap((res) => Effect.as(res.text, res.status === 200)),
    Effect.timeout("8 seconds"),
    Effect.orElseSucceed(() => false),
  );

  if (!reachable) {
    return yield* problem("Cannot reach rendezvous. Check the service and your settings.");
  }

  yield* Console.log(`OK  ${cfg.rendezvous ?? "ntfy"} rendezvous reachable`);
});

export const doctor = Effect.fn("diagnostics.probe")(function* (cfg: Settings) {
  yield* checkConfiguration(cfg);

  if (!(yield* online(cfg))) {
    return yield* problem("Relay offline. Run cllm serve.");
  }

  yield* Console.log("OK  Relay", cfg.base);
  const state = yield* request({ cfg, path: "/admin/api/state" });
  const pool = array(state.pool);

  if (!pool.length && !cfg.local_fallback?.enabled) {
    return yield* problem("No running backend. Run cllm up.");
  }

  for (const entry of pool) {
    const b = object(entry);

    if (!b.healthy) {
      return yield* problem(`${b.account} is unhealthy. Run cllm rotate.`);
    }

    const context = Number(b.ctx);
    const usable = context - outputBudget(context) - 13_000;

    if (usable < 40_000) {
      yield* Console.warn(
        `${b.model_key} has limited context for Claude Code. Choose a larger window for long sessions.`,
      );
    } else {
      yield* Console.log(`OK  About ${usable} tokens available before compaction.`);
    }

    yield* Console.log(`OK  ${b.model_key}, ${b.ctx} tokens, ${b.mins_left} minutes left`);
  }

  yield* checkTools(cfg);

  const generated = yield* request({
    cfg,
    path: "/v1/chat/completions",
    body: {
      model: "cllm",
      messages: [{ role: "user", content: "Write a haiku about GPUs." }],
      max_tokens: 300,
    },
    timeout: 180,
    probe: "doctor",
  });

  const tps = Number(object(generated.timings).predicted_per_second);

  if (tps > 20) {
    yield* Console.log(`OK  Generation speed ${tps.toFixed(1)} tok/s`);
  } else {
    yield* Console.warn(
      tps > 0
        ? `Slow generation at ${tps.toFixed(1)} tok/s`
        : "Backend did not report generation speed.",
    );
  }

  if (cfg.litellm_enabled) {
    const req = Request.get(`http://127.0.0.1:${cfg.litellm_port ?? 4000}/v1/models`);

    const response = yield* HttpClient.execute(
      cfg.gateway_api_key ? Request.bearerToken(req, cfg.gateway_api_key) : req,
    );

    if (response.status !== 200) {
      return yield* problem("Check LiteLLM and run cllm litellm-config.");
    }

    yield* Console.log("OK  LiteLLM");
  }
});

const checkTools = Effect.fn("diagnostics.tools")(function* (cfg: Settings) {
  const parameters = { type: "object", properties: {}, required: [] };

  for (const path of ["/v1/chat/completions", "/v1/messages"]) {
    const anthropic = path.endsWith("messages");

    const tool: Json = anthropic
      ? { name: "ping", input_schema: parameters }
      : { type: "function", function: { name: "ping", parameters } };

    const body = {
      model: "cllm",
      messages: [{ role: "user", content: "Call the ping tool once." }],
      tools: [tool],
      max_tokens: 200,
    };

    const start = yield* Clock.currentTimeMillis;
    const reply = yield* request({ cfg, path, body, timeout: 180, probe: "doctor" });

    const calls = anthropic
      ? array(reply.content).some((b) => object(b).type === "tool_use" && object(b).name === "ping")
      : array(object(object(array(reply.choices)[0]).message).tool_calls).some(
          (call) => object(object(call).function).name === "ping",
        );

    if (!calls) {
      return yield* problem(`${path} did not return a tool call. Check the model template.`);
    }

    yield* Console.log(`OK  ${path} tool call in ${(yield* Clock.currentTimeMillis) - start} ms`);
  }
});

const npm = (args: ReadonlyArray<string>) =>
  platform() === "win32"
    ? checked({ bin: "cmd.exe", args: ["/d", "/c", "npm.cmd", ...args] })
    : checked({ bin: "npm", args });

export const update = Effect.fn("package.update")(function* (check: boolean) {
  const response = yield* HttpClient.get("https://registry.npmjs.org/@microck%2fcllm/latest").pipe(
    Effect.timeout("15 seconds"),
  );

  const latest = string(object(yield* response.json).version);

  if (!latest) {
    return yield* problem("Unable to read the npm release.");
  }

  yield* Console.log(`Installed ${version}, latest ${latest}`);

  if (!check && latest.localeCompare(version, undefined, { numeric: true }) > 0) {
    yield* npm(["install", "-g", "@microck/cllm@latest"]);
  }
});

const managedFiles = Effect.fn("package.files")(function* (cfg?: Settings) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const files: Array<string> = [];
  files.push(
    home.config,
    home.config + ".bak",
    home.file("state", "quota.json"),
    home.file("logs", "requests.jsonl"),
    home.file("logs", "serve.log"),
    home.file("bin", "cloudflared"),
    home.file("bin", "cloudflared.exe"),
    home.file("litellm", "config.yaml"),
  );

  if (home.models !== home.asset("models.yaml")) {
    files.push(home.models);
  }

  for (const a of cfg?.accounts ?? []) {
    files.push(home.file("state", a.name + ".cache"));

    for (const name of ["kaggle.json", "access_token"]) {
      files.push(home.file("kaggle_accounts", a.name, name));
    }
  }

  const dir = home.file("state", "subagents");

  if (yield* fs.exists(dir)) {
    for (const file of yield* fs.readDirectory(dir)) {
      if (/^[a-f0-9]{16}\.json$/.test(file)) {
        files.push(home.file("state", "subagents", file));
      }
    }
  }

  return files;
});

export const uninstall = Effect.fn("package.uninstall")(function* (opts: {
  dryRun: boolean;
  keepConfig: boolean;
  yes: boolean;
}) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;

  const cfg = (yield* fs.exists(home.config)) ? yield* home.load() : undefined;
  const files = opts.keepConfig ? [] : yield* managedFiles(cfg);
  yield* Console.log(
    [
      "Stop managed GPUs and relay",
      "Remove the login service",
      ...(opts.keepConfig ? [] : ["Restore client settings where backups still match"]),
      ...files.map((file) => "Remove " + file),
      "Uninstall @microck/cllm",
    ].join("\n"),
  );

  if (opts.dryRun) {
    return;
  }

  if (!opts.yes) {
    if (!(yield* (yield* Stdio.Stdio).stdinIsTerminal)) {
      return yield* problem("Use --yes to confirm uninstall.");
    }

    const term = yield* Terminal.Terminal;
    yield* term.display("Uninstall cllm? [y/N] ");

    if (!/^y(es)?$/i.test((yield* term.readLine).trim())) {
      return;
    }
  }

  if (cfg && (yield* online(cfg))) {
    yield* request({ cfg, path: "/__relay/control", body: { action: "down" }, timeout: 360 });
    yield* request({ cfg, path: "/__relay/shutdown", body: {} });
  } else if (cfg) {
    yield* recover({ config: cfg });
  }

  if (!opts.keepConfig) {
    const { restoreClients } = yield* Effect.promise(() => import("./connect.js"));
    yield* restoreClients();
  }

  yield* service({ print: false, uninstall: true, noStart: true });

  for (const file of files) {
    yield* fs.remove(file, { force: true });
  }

  yield* npm(["uninstall", "-g", "@microck/cllm"]);
});
