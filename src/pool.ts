import {
  Config,
  Context,
  Effect,
  FiberMap,
  FileSystem,
  Layer,
  Option,
  Semaphore,
  Schedule,
  Schema as S,
} from "effect";
import type { Redacted } from "effect";
import { HttpClient, HttpClientRequest as Request } from "effect/http";
import { Home, atomicWrite, compactAt, gpu, problem, resolveHfToken } from "./config.js";
import type { Model, Settings } from "./config.js";
import {
  Demand,
  allowed,
  expiring,
  nowSeconds,
  plan,
  quota,
  rankAccounts,
  remaining,
  week,
  usageAfter,
} from "./scheduler.js";
import type { Json } from "./protocol.js";
import type { Backend, Endpoint, History } from "./scheduler.js";
import { healthy, hostKernel, recover } from "./providers.js";

export const HistoryFile = S.fromJsonString(
  S.Record(
    S.String,
    S.Struct({
      week: S.Finite,
      spent: S.Finite,
      failures: S.Finite,
      startup: S.Finite,
      cooldown: S.Finite,
    }),
  ),
);

export const Control = S.Struct({
  action: S.Literals(["up", "down", "rotate", "scale", "watch", "reset"]),
  account: S.optionalKey(S.String),
  model: S.optionalKey(S.String),
  session: S.optionalKey(S.Int.check(S.isGreaterThan(0))),
  count: S.optionalKey(S.Int.check(S.isGreaterThanOrEqualTo(0))),
});

const repoPattern = /^[\w.-]+\/[\w.-]+$/;

function hfRepos(model: Model) {
  const repos = new Set<string>();

  for (const repo of [model.hf, model.draft_hf, model.mmproj_repo]) {
    if (repo && repoPattern.test(repo)) {
      repos.add(repo);
    }
  }

  return [...repos];
}

const checkRepoAccess = Effect.fn("pool.checkRepoAccess")(function* (
  repo: string,
  modelKey: string,
  endpoint: string,
  token: Redacted.Redacted<string> | undefined,
) {
  let req = Request.get(`${endpoint}/api/models/${repo}/auth-check`);

  if (token) {
    req = Request.bearerToken(req, token);
  }

  const check = Effect.gen(function* () {
    const res = yield* HttpClient.execute(req).pipe(Effect.orElseSucceed(() => undefined));

    if (!res) {
      return;
    }

    yield* res.text.pipe(Effect.orElseSucceed(() => ""));

    if (res.status === 401 || res.status === 403) {
      return yield* problem(
        token
          ? `Hugging Face rejected hf_token for ${modelKey} (${repo}, HTTP ${res.status}). Check your token permissions or repo access.`
          : `Model ${modelKey} (${repo}) is private or gated on Hugging Face (HTTP ${res.status}). Run 'cllm hf-token <token>' or 'cllm hf-token --from-cache'.`,
        res.status === 403 ? 403 : 401,
        "hf_auth_required",
      );
    }
  });

  yield* check.pipe(Effect.timeoutOption("10 seconds"));
});

const verifyModelAccess = Effect.fn("pool.verifyModelAccess")(function* (
  model: Model,
  cfg: Settings,
) {
  const repos = hfRepos(model);

  if (!repos.length) {
    return;
  }

  const endpoint = (
    yield* Config.String("HF_ENDPOINT").pipe(Config.withDefault("https://huggingface.co"))
  ).replace(/\/+$/, "");

  const token = yield* resolveHfToken(cfg);

  yield* Effect.forEach(repos, (repo) => checkRepoAccess(repo, model.key, endpoint, token), {
    concurrency: 2,
    discard: true,
  });
});

function cooldownSummary(
  cfg: Settings,
  model: Model,
  history: ReadonlyMap<string, History>,
  now: number,
  account?: string,
) {
  const provider = model.provider ?? cfg.runtime;
  const parts: Array<string> = [];

  for (const a of cfg.accounts) {
    if (a.provider !== provider || !allowed(cfg, a) || (account && a.name !== account)) {
      continue;
    }

    const left = (history.get(a.name)?.cooldown ?? 0) - now;

    if (left > 0) {
      parts.push(`${a.name} in cooldown for ${Math.ceil(left / 60)}m`);
    }
  }

  return parts.join(", ");
}

export const clearSavedCooldown = Effect.fn("pool.clearSavedCooldown")(function* (account?: string) {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const historyPath = home.file("state", "quota.json");

  if (!(yield* fs.exists(historyPath))) {
    return [];
  }

  const saved = yield* S.decodeEffect(HistoryFile)(yield* fs.readFileString(historyPath));
  const updated: Record<string, History> = {};
  const cleared: Array<string> = [];

  for (const [name, entry] of Object.entries(saved)) {
    if ((!account || name === account) && (entry.cooldown > 0 || entry.failures > 0)) {
      updated[name] = { ...entry, failures: 0, cooldown: 0 };
      cleared.push(name);
    } else {
      updated[name] = entry;
    }
  }

  if (cleared.length) {
    yield* atomicWrite(historyPath, JSON.stringify(updated));
  }

  return cleared;
});

function contextFields(m: Model) {
  return {
    ctx: m.ctx,
    target: m.target,
    compact_at: compactAt(m.target, m.ctx, m.compact_reserve),
  };
}

function catalogRows(models: Map<string, Model>) {
  return Array.from(models.values(), (m) => ({
    key: m.key,
    hf: m.hf,
    kind: m.kind,
    runtime: m.runtime,
    ...contextFields(m),
  }));
}

export const makePool = Effect.gen(function* () {
  const home = yield* Home;
  const fs = yield* FileSystem.FileSystem;
  const jobs = yield* FiberMap.make<string>();
  const pool = new Map<string, Backend>();
  const demand = new Demand();
  const historyPath = home.file("state", "quota.json");
  const history = new Map<string, History>();

  if (yield* fs.exists(historyPath)) {
    const saved = yield* S.decodeEffect(HistoryFile)(yield* fs.readFileString(historyPath));

    for (const [name, h] of Object.entries(saved)) {
      history.set(name, h);
    }
  }

  const revision = Effect.gen(function* () {
    const stats = yield* Effect.forEach([home.config, home.models], (file) => fs.stat(file), {
      concurrency: 1,
    });

    return stats.map((s) => Option.getOrUndefined(s.mtime)?.getTime() + "/" + s.size).join(",");
  });

  let lastRead = yield* revision;
  let config = yield* home.load();
  let models = yield* home.catalog();
  let rows = catalogRows(models);

  const running = () =>
    [...pool.values()].filter(
      (b): b is Backend & { endpoint: Endpoint } => !!b.endpoint && !b.stopping,
    );

  let local: Endpoint | undefined;
  let autoscale = false;
  const saveHistory = Semaphore.makeUnsafe(1);

  function fallback(c: Settings) {
    const lf = c.local_fallback;

    if (!lf?.enabled || !lf.url) {
      return;
    }

    if (!local || local.url !== lf.url.replace(/\/$/, "") || local.key !== lf.api_key) {
      local = {
        url: lf.url.replace(/\/$/, ""),
        label: "local",
        gpu: "local",
        key: lf.api_key,
        inflight: 0,
        lastUsed: 0,
        unavailableUntil: 0,
      };
    }

    return local;
  }

  const available = (m: Model) =>
    config.accounts.some(
      (a) => a.provider === (m.provider ?? config.runtime) && allowed(config, a),
    );

  function candidates(m: Model) {
    if (
      m.runtime === "swarm" &&
      running().filter((b) => b.model.key === m.key).length !== m.stages
    ) {
      return [];
    }

    return running().filter((b) => b.model.target === m.target && (b.stage ?? 0) === 0);
  }

  const discard = Effect.fn("pool.release")(function* (b: Backend) {
    if (pool.get(b.account.name) !== b) {
      return;
    }

    const group =
      b.stage === undefined ? [b] : [...pool.values()].filter((p) => p.model.key === b.model.key);

    for (const member of group) {
      member.stopping = true;
    }

    yield* Effect.forEach(group, (p) => FiberMap.remove(jobs, p.account.name), { concurrency: 3 });
  });

  const writeHistory = (snapshot: ReadonlyMap<string, History>) =>
    saveHistory.withPermits(1)(
      Effect.suspend(() => atomicWrite(historyPath, JSON.stringify(Object.fromEntries(snapshot)))),
    );

  const persistHistory = writeHistory(history).pipe(
    Effect.catch(() => Effect.logError("Could not save GPU usage")),
  );

  const clearCooldown = Effect.fn("pool.clearCooldown")(function* (
    account?: string,
    strict = false,
  ) {
    const next = new Map(history);
    const cleared: Array<string> = [];

    for (const [name, entry] of next) {
      if ((!account || name === account) && (entry.cooldown > 0 || entry.failures > 0)) {
        next.set(name, { ...entry, failures: 0, cooldown: 0 });
        cleared.push(name);
      }
    }

    if (!cleared.length) {
      return cleared;
    }

    if (strict) {
      yield* writeHistory(next);
    }

    for (const name of cleared) {
      const updated = next.get(name);

      if (updated) {
        history.set(name, updated);
      }
    }

    if (!strict) {
      yield* persistHistory;
    }

    return cleared;
  });

  const record = Effect.fn("pool.accountUsage")(function* (
    b: Backend,
    outcome: "failed" | "exhausted" | "stopped",
  ) {
    const failed = outcome === "failed";
    const now = nowSeconds();
    const previous = history.get(b.account.name);
    const failures = failed ? (previous?.failures ?? 0) + 1 : 0;
    const delayed = !b.booted && now - b.started >= config.autoscale.queue_timeout_seconds;
    history.set(b.account.name, {
      week: week(now),
      failures,
      cooldown: failed
        ? now + 60 * config.autoscale.fail_cooldown_minutes * 2 ** Math.min(4, failures - 1)
        : delayed
          ? now + 60 * config.autoscale.queue_cooldown_minutes
          : 0,
      spent: usageAfter(previous, b.booted, now, outcome === "exhausted"),
      startup: b.ready ? b.ready - b.started : (previous?.startup ?? 0),
    });
    pool.delete(b.account.name);
    yield* persistHistory;
  });

  const launch = Effect.fn("pool.launch")(function* (
    model: Model,
    options: { account?: string; session?: number; replace?: string; manual: boolean },
  ) {
    const count = model.runtime === "swarm" ? (model.stages ?? 1) : 1;

    if (model.runtime === "swarm" && (!config.swarm?.hub_url || !config.swarm.hub_key)) {
      return yield* problem(
        "Set swarm.hub_url and swarm.hub_key before launching a distributed model.",
      );
    }

    if (!available(model)) {
      return yield* problem(
        `No enabled ${model.provider ?? config.runtime} account. Run cllm init.`,
        503,
        "no_account",
      );
    }

    yield* verifyModelAccess(model, config);

    if (count > 1 && [...pool.values()].some((p) => p.stage !== undefined)) {
      return yield* problem("A swarm is already running.", 409);
    }

    const now = nowSeconds();

    const accounts = rankAccounts(config, model, pool, history, now)
      .filter((a) => !options.account || a.name === options.account)
      .slice(0, count);

    if (accounts.length !== count || pool.size + count > config.autoscale.max_backends) {
      const cooling = cooldownSummary(config, model, history, now, options.account);

      return yield* problem(
        cooling
          ? `No free ${model.provider ?? config.runtime} capacity for ${model.key} (${cooling}; run cllm reset to clear).`
          : `No free ${model.provider ?? config.runtime} capacity for ${model.key}. Check accounts, quota and autoscale limits.`,
        503,
        "capacity",
      );
    }

    // Reserve all stages before the first yield so concurrent requests cannot start duplicate jobs.
    const group = accounts.map((account, index) => {
      const seconds = Math.min(
        options.session ?? config.session_seconds,
        account.provider === "kaggle" ? quota(history.get(account.name), now) : Infinity,
      );

      const b: Backend = {
        account,
        config,
        model,
        seconds,
        started: now,
        manual: options.manual,
        failures: 0,
        replace: options.replace,
        stage: count > 1 ? index : undefined,
      };

      pool.set(account.name, b);

      return b;
    });

    for (const b of group) {
      let outcome: "failed" | "exhausted" | "stopped" = "stopped";

      const worker = hostKernel(
        b,
        () => {
          b.booted ??= nowSeconds();
        },
        (url, key) => {
          b.ready = nowSeconds();
          b.endpoint = {
            label: `${b.account.provider}:${b.account.name}`,
            url,
            key,
            gpu: gpu(b.account),
            lastUsed: b.ready,
            inflight: 0,
            unavailableUntil: 0,
          };
        },
      ).pipe(
        Effect.catch((error) => {
          outcome = "code" in error && error.code === "quota_exhausted" ? "exhausted" : "failed";

          return Effect.logError(
            "GPU launch failed",
            b.account.name,
            "message" in error && "code" in error
              ? error.message
              : "Check the provider CLI and kernel logs.",
          );
        }),
        Effect.ensuring(Effect.suspend(() => record(b, outcome))),
      );

      yield* FiberMap.run(jobs, b.account.name, Effect.interruptible(worker));
    }

    return group.map((b) => b.account.name);
  }, Effect.uninterruptible);

  const control = Effect.fn("pool.control")(function* (input: typeof Control.Type) {
    if (input.action === "watch") {
      autoscale = true;

      return { supervising: true };
    }

    if (input.action === "reset") {
      return { cleared: yield* clearCooldown(input.account, true) };
    }

    const targets = [...pool.values()].filter(
      (b) => !input.account || b.account.name === input.account,
    );

    if (input.action === "down") {
      yield* Effect.forEach(targets, discard, { concurrency: 3 });

      const recovered = yield* recover({
        config: { ...config, accounts: config.accounts.filter((a) => !pool.has(a.name)) },
        name: input.account,
      });

      return { stopped: [...new Set([...targets.map((b) => b.account.name), ...recovered])] };
    }

    const original = input.action === "rotate" ? targets.find((b) => b.endpoint) : undefined;

    if (input.action === "rotate" && !original) {
      return yield* problem("No running backend to rotate.");
    }

    const model = models.get(input.model ?? original?.model.key ?? config.default_model);

    if (!model) {
      return yield* problem("Unknown model. Run cllm models.");
    }

    const size = input.action === "scale" ? (input.count ?? 0) : 1;

    if (size > config.autoscale.max_backends) {
      return yield* problem("Scale exceeds autoscale.max_backends");
    }

    const existing = input.action === "scale" ? pool.size : 0;
    const launched = [];

    for (let i = existing; i < size; i++) {
      launched.push(
        ...(yield* launch(model, {
          manual: true,
          account: original ? undefined : input.account,
          session: input.session,
          replace: original?.account.name,
        })),
      );
    }

    return { launched };
  });

  // Keep the conversation lock and backend lease until the HTTP response finishes or is cancelled.
  const gates = new Map<string, { gate: Semaphore.Semaphore; users: number }>();

  const lock = Effect.fn("pool.conversation")(function* (key: string) {
    const entry = gates.get(key) ?? { gate: Semaphore.makeUnsafe(1), users: 0 };
    gates.set(key, entry);
    entry.users++;
    demand.active.add(key);
    yield* Effect.addFinalizer(() =>
      Effect.sync(() => {
        if (--entry.users === 0) {
          gates.delete(key);
          demand.active.delete(key);
        }
      }),
    );
    yield* Effect.acquireRelease(entry.gate.take(1), () => entry.gate.release(1), {
      interruptible: true,
    });
  });

  const admit = Effect.fn("pool.admit")(function* (input: {
    model: Model;
    key: string;
    big: boolean;
    pin?: string;
  }) {
    const { model, key, big, pin } = input;
    const policy = config.autoscale;
    const session = demand.record(key, model.key, big, nowSeconds());

    const reserve = (endpoint: Endpoint) =>
      Effect.acquireRelease(
        Effect.sync(() => {
          endpoint.inflight++;

          if (session) {
            session.backend = endpoint.label;
          }

          return endpoint;
        }),
        () =>
          Effect.sync(() => {
            endpoint.inflight--;
            endpoint.lastUsed = nowSeconds();
          }),
      );

    const pick = Effect.gen(function* () {
      const now = nowSeconds();

      const eligible = candidates(model).filter(
        (b) => b.endpoint && (!pin || [b.account.name, b.endpoint.label].includes(pin)),
      );

      const chosen = demand.choose(eligible, session, now, config);

      if (chosen) {
        return yield* reserve(chosen);
      }

      const backup =
        model.kind === "chat" && (!pin || pin === "local") ? fallback(config) : undefined;

      if (!eligible.length && backup) {
        return yield* reserve(backup);
      }

      if (eligible.length) {
        return undefined;
      }

      const pending = [...pool.values()].some(
        (b) => !b.stopping && b.model.target === model.target && (!pin || b.account.name === pin),
      );

      if (pending) {
        return undefined;
      }

      if (pin || !policy.enabled || !autoscale) {
        return yield* problem("No backend available. Run cllm up.", 503, "no_account");
      }

      yield* launch(model, { manual: false });

      return undefined;
    });

    demand.updateWaiting(model.key, 1);

    const endpoint = yield* pick.pipe(
      Effect.repeat({ until: (v) => v !== undefined, schedule: Schedule.spaced("250 millis") }),
      Effect.timeoutOrElse({
        duration: `${policy.max_wait_seconds} seconds`,
        orElse: () =>
          Effect.fail(
            problem("Timed out waiting for a GPU. Check cllm status.", 503, "overloaded_error"),
          ),
      }),
      Effect.ensuring(Effect.sync(() => demand.updateWaiting(model.key, -1))),
    );

    if (!endpoint) {
      return yield* problem("No available backend", 503);
    }

    return endpoint;
  });

  const handoff = Effect.fn("pool.handoff")(function* (b: Backend, target: Endpoint) {
    const sessions = demand.current(config.autoscale.session_active_seconds, nowSeconds());

    for (const session of sessions) {
      if (session.backend !== b.endpoint?.label || !session.replay) {
        continue;
      }

      const { path, body } = session.replay;
      let req = Request.post(target.url + path).pipe(Request.bodyText(body, "application/json"));

      if (target.key) {
        req = Request.bearerToken(req, target.key);
      }

      const ok = yield* HttpClient.execute(req).pipe(
        Effect.flatMap((res) => Effect.as(res.text, res.status === 200)),
        Effect.timeout("90 seconds"),
        Effect.orElseSucceed(() => false),
      );

      if (ok) {
        session.backend = target.label;
      }
    }
  });

  let lastCheck = 0;

  const tick = Effect.fn("pool.supervise")(function* () {
    const now = nowSeconds();

    if (now - lastCheck >= (config.health_interval_seconds ?? 30)) {
      lastCheck = now;
      yield* Effect.forEach(
        running(),
        (b) =>
          Effect.gen(function* () {
            if (!b.endpoint) {
              return;
            }

            const ok = yield* healthy({ url: b.endpoint.url, key: b.endpoint.key });
            b.failures = ok ? 0 : b.failures + 1;

            if (!ok) {
              b.endpoint.unavailableUntil = now + 10;
            }
          }),
        { concurrency: 4 },
      );
    }

    const policy = autoscale
      ? config
      : { ...config, autoscale: { ...config.autoscale, enabled: false } };

    const actions = plan(policy, [...pool.values()], demand, models, now);

    for (const b of pool.values()) {
      if (
        b.stage !== undefined &&
        [...pool.values()].filter((p) => p.model.key === b.model.key).length !== b.model.stages
      ) {
        actions.stop.add(b);
      }
    }

    for (const b of actions.stop) {
      yield* discard(b);
    }

    if (autoscale) {
      for (const model of actions.launch) {
        yield* launch(model, { manual: false }).pipe(
          Effect.catchTag("Problem", (e) =>
            e.code === "capacity" ? Effect.void : Effect.logWarning(e.message),
          ),
        );
      }
    }

    for (const b of running()) {
      if (!b.endpoint || b.endpoint.inflight) {
        continue;
      }

      const next = running().find(
        (t) =>
          t.replace === b.account.name ||
          (t !== b && t.model.key === b.model.key && expiring(b, now) && !expiring(t, now)),
      );

      if (!next?.endpoint) {
        continue;
      }

      if (next.model.target === b.model.target) {
        yield* handoff(b, next.endpoint);
      }

      if (b.endpoint.inflight) {
        continue;
      }

      if (next.replace) {
        next.replace = undefined;
        yield* discard(b);
      }
    }
  });

  const refresh = Effect.fn("pool.refresh")(function* () {
    const current = yield* revision;

    if (current === lastRead) {
      return;
    }

    [config, models] = yield* Effect.all([home.load(), home.catalog()], { concurrency: 2 });
    rows = catalogRows(models);
    lastRead = current;
    // Config or catalog edits often fix the cause of prior launch failures (for example adding hf_token).
    yield* clearCooldown();
  });

  function snapshot() {
    const now = nowSeconds();

    return {
      supervising: autoscale,
      default_model: config.default_model,
      pool: running().map((b) => ({
        account: b.account.name,
        model_key: b.model.key,
        ...contextFields(b.model),
        healthy: !b.failures,
        mins_left: Math.floor(remaining(b, now) / 60),
      })),
      pending: [...pool.values()].flatMap((b) =>
        b.endpoint
          ? []
          : {
              account: b.account.name,
              model_key: b.model.key,
              status: b.booted ? "RUNNING" : "QUEUED",
            },
      ),
      models: rows,
    };
  }

  function sessions() {
    const now = nowSeconds();

    return {
      queued: [...gates.values()].reduce((n, g) => n + g.users - 1, 0),
      sessions: demand.current(config.autoscale.session_active_seconds, now).map((s) => ({
        backend: s.backend,
        model: s.model,
        requests: s.requests,
        idle_s: now - s.last,
      })),
      waiting: Object.fromEntries(demand.waiting),
      backends: Object.fromEntries(
        running().map(
          (b) =>
            [
              b.endpoint.label,
              { inflight: b.endpoint.inflight, last_used: b.endpoint.lastUsed },
            ] as const,
        ),
      ),
    };
  }

  const status = Effect.fn("pool.status")(function* () {
    const now = nowSeconds(),
      lf = fallback(config);

    return {
      backends: running().map((b) => ({
        account: b.account.name,
        model: b.model.key,
        healthy: !b.failures,
        uptime_s: now - (b.ready ?? b.started),
        left_s: remaining(b, now),
      })),
      pending: snapshot().pending.map((p) => ({
        account: p.account,
        model: p.model_key,
        status: p.status,
      })),
      cooldowns: [...history.entries()].flatMap(([account, h]) =>
        h.cooldown > now ? [{ account, left_s: h.cooldown - now, failures: h.failures }] : [],
      ),
      local_fallback: {
        enabled: !!lf,
        url: lf?.url ?? null,
        up: lf ? yield* healthy({ url: lf.url, key: lf.key }) : null,
      },
    };
  });

  return {
    control,
    tick,
    admit,
    lock,
    refresh,
    snapshot,
    sessions,
    status,
    waiting: (key: string) => demand.waiting.has(key),
    remember(key: string, path: string, payload: Json) {
      const session = demand.sessions.get(key);

      if (session) {
        session.replay = {
          path,
          body: JSON.stringify({ ...payload, stream: false, max_tokens: 1 }),
        };
      }
    },
    running,
    get settings() {
      return config;
    },
    get models() {
      return models;
    },
    canServe: (m: Model) =>
      available(m) || candidates(m).length > 0 || (m.kind === "chat" && !!fallback(config)),
  };
});

export class Pool extends Context.Service<Pool, Effect.Success<typeof makePool>>()("cllm/Pool") {
  static readonly layer = Layer.effect(Pool, makePool);
}
