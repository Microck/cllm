import type { Redacted } from "effect";
import type { Account, Catalog, Model, Settings } from "./config.js";
import type { Launch } from "./providers.js";

export interface Endpoint {
  readonly label: string;
  readonly url: string;
  readonly key?: Redacted.Redacted<string>;
  readonly gpu: string;
  inflight: number;
  lastUsed: number;
  unavailableUntil: number;
}

export interface Backend extends Launch {
  started: number;
  booted?: number;
  ready?: number;
  endpoint?: Endpoint;
  failures: number;
  manual: boolean;
  replace?: string;
  stopping?: boolean;
}

export interface History {
  failures: number;
  cooldown: number;
  spent: number;
  week: number;
  startup: number;
}

export interface Conversation {
  model: string;
  first: number;
  last: number;
  requests: number;
  big: boolean;
  backend?: string;
  replay?: { path: string; body: string };
}

export const nowSeconds = () => Math.floor(Date.now() / 1000);
export const week = (now: number) => Math.floor((now + 3 * 86_400) / 604_800);

const weeklySeconds = 30 * 3600;
const used = (h: History | undefined, now: number) => (h?.week === week(now) ? h.spent : 0);
export const quota = (h: History | undefined, now: number) => weeklySeconds - used(h, now);

export function usageAfter(
  h: History | undefined,
  booted: number | undefined,
  now: number,
  exhausted: boolean,
) {
  if (exhausted) {
    return weeklySeconds;
  }

  const monday = week(now) * 604_800 - 3 * 86_400;

  return used(h, now) + Math.max(0, now - Math.max(monday, booted ?? now));
}

export function allowed(c: Settings, a: Account) {
  return (
    !a.disabled &&
    (!c.account_allow_prefixes?.length ||
      c.account_allow_prefixes.some((prefix) => a.name.startsWith(prefix)))
  );
}

export function rankAccounts(
  c: Settings,
  m: Model,
  busy: ReadonlyMap<string, Backend>,
  history: ReadonlyMap<string, History>,
  now: number,
) {
  const eligible = c.accounts.filter((a) => {
    const h = history.get(a.name);

    return (
      a.provider === (m.provider ?? c.runtime) &&
      allowed(c, a) &&
      !busy.has(a.name) &&
      (h?.cooldown ?? 0) <= now &&
      (a.provider === "colab" || quota(h, now) >= Math.max(1, 3600 * c.autoscale.min_quota_hours))
    );
  });

  function score(a: Account) {
    const h = history.get(a.name);

    return (
      (a.provider === "kaggle" ? quota(h, now) : 0) -
      (h?.startup ?? 0) -
      ((h?.failures ?? 0) > 1 ? 1e6 : 0)
    );
  }

  return eligible.sort((a, b) => score(b) - score(a));
}

const aliases = new Map([
  ["vision", "qwen3.8-27b-vision"],
  ["long", "qwen3.8-27b-256k"],
  ["256k", "qwen3.8-27b-256k"],
  ["abliterated", "qwen3.8-27b-abliterated"],
  ["coder", "qwen3.8-27b"],
  ["qwen", "qwen3.8-27b"],
  ["qwen3.8", "qwen3.8-27b"],
]);

export function resolveRequest(
  key: string,
  kind: Model["kind"],
  c: Settings,
  models: Catalog,
  running: ReadonlyArray<string>,
) {
  if (models.has(key)) {
    return models.get(key)?.target;
  }

  if (kind !== "chat") {
    if (key && key !== "cllm") {
      return;
    }

    return (
      (kind === "image" ? c.default_image_model : c.default_video_model) ??
      [...models.values()].find((m) => m.kind === kind)?.key
    );
  }

  const alias =
    aliases.get(key) ??
    (/opus|fable|nanbeige/i.test(key)
      ? "nanbeige4.3-33b-128k"
      : /haiku|sonnet/i.test(key)
        ? "qwen3.8-27b"
        : "");

  if (models.has(alias)) {
    return alias;
  }

  const chat = running.filter((k) => models.get(k)?.kind === "chat");
  const counts = new Map<string, number>();

  for (const name of chat) {
    counts.set(name, (counts.get(name) ?? 0) + 1);
  }

  return chat.includes(c.default_model)
    ? c.default_model
    : ([...counts].sort((a, b) => b[1] - a[1])[0]?.[0] ??
        models.get(c.default_model)?.target ??
        c.default_model);
}

export function remaining(b: Backend, now: number) {
  return b.seconds - (now - (b.booted ?? b.started));
}

export function expiring(b: Backend, now: number) {
  return remaining(b, now) <= Math.min(b.seconds / 2, b.config.prelaunch_lead_seconds);
}

export class Demand {
  readonly sessions = new Map<string, Conversation>();
  readonly waiting = new Map<string, number>();
  readonly active = new Set<string>();
  updateWaiting(key: string, change: number) {
    const count = (this.waiting.get(key) ?? 0) + change;

    if (count) {
      this.waiting.set(key, count);
    } else {
      this.waiting.delete(key);
    }
  }
  record(key: string, model: string, big: boolean, now: number) {
    if (!key) {
      return;
    }

    const session = this.sessions.get(key) ?? { model, first: now, last: now, requests: 0, big };
    session.last = now;
    session.requests++;
    session.big ||= big;
    this.sessions.set(key, session);

    return session;
  }
  current(window: number, now: number) {
    const current = [];

    for (const [key, s] of this.sessions) {
      if (now - s.last > window && !this.active.has(key)) {
        this.sessions.delete(key);
      } else if (s.big || s.requests >= 3) {
        current.push(s);
      }
    }

    return current;
  }
  choose(
    backends: ReadonlyArray<Backend>,
    session: Conversation | undefined,
    now: number,
    c: Settings,
  ) {
    const ranked = backends.filter(
      (b) =>
        b.endpoint &&
        !b.stopping &&
        b.endpoint.unavailableUntil <= now &&
        b.endpoint.inflight < (b.model.kind === "chat" ? c.autoscale.slots_per_backend : 1),
    );

    if (!ranked.length) {
      return;
    }

    const participants = new Map<string, Array<Conversation>>();

    for (const s of this.current(c.autoscale.session_active_seconds, now)) {
      if (!s.backend) {
        continue;
      }

      const group = participants.get(s.backend);

      if (group) {
        group.push(s);
      } else {
        participants.set(s.backend, [s]);
      }
    }

    const members = (b: Backend) => participants.get(b.endpoint?.label ?? "") ?? [];
    const load = (b: Backend) => members(b).length + (b.endpoint?.inflight ?? 0);
    ranked.sort((a, b) => Number(expiring(a, now)) - Number(expiring(b, now)) || load(a) - load(b));
    const first = ranked[0];

    if (!first || !session?.backend) {
      return first?.endpoint;
    }

    const mine = ranked.find((b) => b.endpoint?.label === session.backend);

    if (!mine) {
      return first.endpoint;
    }

    const own = members(mine);

    if (
      own.length > c.autoscale.sessions_per_backend &&
      members(first).length < c.autoscale.sessions_per_backend &&
      own.every((s) => s.first <= session.first)
    ) {
      return first.endpoint;
    }

    return mine.endpoint;
  }
}

function unhealthy(b: Backend, group: ReadonlyArray<Backend>, now: number, c: Settings) {
  const p = c.autoscale;

  if (b.failures >= (c.health_fail_limit ?? 3)) {
    return true;
  }

  if (b.booted !== undefined) {
    return remaining(b, now) <= 0 || (!b.ready && now - b.booted > p.load_timeout_minutes * 60);
  }

  const age = now - b.started;

  if (age > p.manual_queue_timeout_minutes * 60) {
    return true;
  }

  if (b.manual) {
    return false;
  }

  return age > p.queue_timeout_seconds && group.some((other) => other !== b && other.booted);
}

function retire(
  c: Settings,
  group: Array<Backend>,
  sessions: Array<Conversation>,
  waiting: number,
  floor: number,
  now: number,
  stop: Set<Backend>,
) {
  const ready = group.filter((b) => b.endpoint);
  let serving = ready.length;

  for (const b of group) {
    const p = c.autoscale;

    if (unhealthy(b, group, now, c)) {
      stop.add(b);

      if (b.endpoint) {
        serving--;
      }

      continue;
    }

    if (
      !p.enabled ||
      !b.endpoint ||
      b.endpoint.inflight ||
      waiting ||
      serving <= floor ||
      b.stage
    ) {
      continue;
    }

    const idle = p.idle_stop_minutes > 0 && now - b.endpoint.lastUsed >= p.idle_stop_minutes * 60;

    const replaced =
      expiring(b, now) &&
      ready.some((other) => !expiring(other, now)) &&
      !sessions.some((s) => s.backend === b.endpoint?.label);

    if (idle || replaced) {
      stop.add(b);
      serving--;
    }
  }

  return ready.filter((b) => !stop.has(b));
}

function desired(
  model: Model,
  ready: Array<Backend>,
  sessions: Array<Conversation>,
  waiting: number,
  policy: Settings["autoscale"],
  now: number,
) {
  const busy = waiting + ready.reduce((n, b) => n + (b.endpoint?.inflight ?? 0), 0);
  const capacity = model.kind === "chat" ? policy.sessions_per_backend : 1;
  const hot = sessions.some((s) => now - s.first >= 600) ? policy.spare_backends : 0;

  if (busy) {
    return Math.ceil(Math.max(busy, sessions.length) / capacity) + hot;
  }

  return ready.some(
    (b) => expiring(b, now) && sessions.some((s) => s.backend === b.endpoint?.label),
  )
    ? 1
    : 0;
}

export function plan(
  c: Settings,
  backends: ReadonlyArray<Backend>,
  demand: Demand,
  models: Catalog,
  now: number,
) {
  const policy = c.autoscale;
  const stop = new Set<Backend>();
  const launch: Array<Model> = [];
  const active = demand.current(policy.session_active_seconds, now);

  const keys = new Set([
    c.default_model,
    ...demand.waiting.keys(),
    ...backends.map((b) => b.model.key),
  ]);

  for (const key of keys) {
    const group = backends.filter((b) => b.model.key === key && !b.stopping);
    const model = models.get(key);
    const waiting = demand.waiting.get(key) ?? 0;
    const sessions = active.filter((s) => s.model === key);
    const floor = key === c.default_model ? policy.min_backends : 0;
    const ready = retire(c, group, sessions, waiting, floor, now, stop);

    if (!policy.enabled || !model || model.runtime === "swarm") {
      continue;
    }

    const target = Math.max(floor, desired(model, ready, sessions, waiting, policy, now));
    const viable = ready.filter((b) => !expiring(b, now)).length;
    const pending = group.filter((b) => !b.endpoint && !stop.has(b));

    if (viable >= target) {
      for (const b of pending) {
        if (!b.manual && !b.replace) {
          stop.add(b);
        }
      }

      continue;
    }

    const starting = pending.filter(
      (b) => b.booted || now - b.started < policy.queue_timeout_seconds,
    );

    const missing = Math.min(
      target - viable - starting.length,
      policy.max_queued_per_model - pending.length,
      viable ? policy.max_backends : 1,
    );

    for (
      let i = 0;
      i < missing && launch.length + backends.length - stop.size < policy.max_backends;
      i++
    ) {
      launch.push(model);
    }
  }

  return { stop, launch };
}
