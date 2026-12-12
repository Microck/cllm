import { Clock, Console, Effect, FileSystem, Option, Schema as S, Stream } from "effect";
import { HttpClient, HttpClientRequest as Request } from "effect/http";
import { selectedGpu, gpuNames, gpuMemory, Home, problem } from "./config.js";
import type { Model, Settings } from "./config.js";
import { events, Reply } from "./protocol.js";
import { Pool } from "./pool.js";

type Gpu = keyof typeof gpuMemory;

const bandwidth = { T4: 320, L4: 300, A100: 1555, H100: 3350, G4: 1597, "2xT4": 320 };
const efficiency = { T4: 0.55, L4: 0.7, A100: 0.38, H100: 0.32, G4: 0.67, "2xT4": 0.5 };

const bpw = new Map(
  Object.entries({
    IQ2_XXS: 2.06,
    IQ2_XS: 2.31,
    IQ2_S: 2.5,
    IQ2_M: 2.7,
    Q2_K: 2.96,
    Q2_K_L: 3.2,
    IQ3_XXS: 3.06,
    IQ3_XS: 3.3,
    IQ3_S: 3.44,
    IQ3_M: 3.66,
    Q3_K_S: 3.5,
    Q3_K_M: 3.91,
    Q3_K_L: 4.27,
    IQ4_XS: 4.25,
    IQ4_NL: 4.5,
    Q4_0: 4.55,
    Q4_1: 5,
    Q4_K_S: 4.58,
    Q4_K_M: 4.89,
    Q4_K_L: 5.1,
    Q4_K_XL: 5,
    MXFP4: 4.25,
    MXFP4_MOE: 4.25,
    Q5_K_S: 5.54,
    Q5_K_M: 5.69,
    Q6_K: 6.56,
    Q8_0: 8.5,
    F16: 16,
    BF16: 16,
  }),
);

const devices = [...gpuNames, "2xT4"] as const;

const sample = S.decodeUnknownOption(
  S.fromJsonString(
    S.Struct({
      status: S.Finite,
      gpu: S.Literals(devices),
      model: S.String,
      gen_tps: S.Finite,
      out: S.Finite,
      prompt_n: S.optionalKey(S.Finite),
      prompt_tps: S.optionalKey(S.NullOr(S.Finite)),
    }),
  ),
);

function median(values: Array<number>) {
  const sorted = values.toSorted((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);

  return ((sorted[middle] ?? 0) + (sorted[Math.floor((sorted.length - 1) / 2)] ?? 0)) / 2;
}

const weights = (m: Model) => m.hf + ":" + (m.file ?? m.quant ?? "");

function factor(m: Model, device: Gpu) {
  const tensor =
    device === "2xT4" &&
    m.args?.some(
      (arg, i) => ["-sm", "--split-mode"].includes(String(arg)) && m.args?.[i + 1] === "tensor",
    );

  return bandwidth[device] * efficiency[device] * (tensor ? 1.3 : 1);
}

export function size(m: Model) {
  const name = [m.hf, m.file, m.key].join("-").replaceAll("_", "-");
  const active = m.active_b ?? Number(name.match(/\d+(?:\.\d+)?B-A(\d+(?:\.\d+)?)B/i)?.[1]);

  const params =
    active ||
    Math.max(
      0,
      ...Array.from(name.matchAll(/(?<![\w.])(\d+(?:\.\d+)?)B(?!\w)/gi), (s) => Number(s[1])),
    );

  const bits = bpw.get(
    m.quant
      ?.toUpperCase()
      .replace(/^(I1|UD)-/, "")
      .split("-")[0] ?? "",
  );

  return { gb: params && bits ? (params * bits) / 8 : 0, moe: !!active };
}

export const speed = Effect.fn("catalog.speed")(function* (c: Settings, key: string) {
  const home = yield* Home;
  const models = yield* home.catalog();
  const model = models.get(key);

  if (!model || model.kind !== "chat") {
    return yield* problem("Choose a chat model from cllm models.");
  }

  const fs = yield* FileSystem.FileSystem;
  const file = home.file("logs", "requests.jsonl");

  const readings = new Map<
    string,
    { model: Model; gpu: Gpu; decode: Array<number>; prefill: Array<number> }
  >();

  if (yield* fs.exists(file)) {
    yield* fs.stream(file).pipe(
      Stream.decodeText(),
      Stream.splitLines,
      Stream.runForEach((line) =>
        Effect.sync(() => {
          const row = Option.getOrUndefined(sample(line));

          if (!row || row.status !== 200 || row.out < 64 || row.gen_tps <= 0) {
            return;
          }

          const saved = models.get(row.model);

          if (!saved) {
            return;
          }

          const id = weights(saved) + "/" + row.gpu;

          const group = readings.get(id) ?? {
            model: saved,
            gpu: row.gpu,
            decode: Array<number>(),
            prefill: Array<number>(),
          };

          group.decode.push(row.gen_tps);

          if (row.prompt_tps && (row.prompt_n ?? 0) >= 1024) {
            group.prefill.push(row.prompt_tps);
          }

          readings.set(id, group);
        }),
      ),
    );
  }

  const profile = size(model);
  const calibration = new Map<string, number>();
  const own = new Map<Gpu, { tps: number; prefill: number; n: number }>();

  for (const sample of readings.values()) {
    const { gpu, model: m } = sample;
    const tps = median(sample.decode);
    const s = size(m);

    if (s.moe === profile.moe && s.gb) {
      calibration.set(weights(m), (tps * s.gb) / factor(m, gpu));
    }

    if (weights(m) === weights(model)) {
      own.set(gpu, { tps, prefill: median(sample.prefill), n: sample.decode.length });
    }
  }

  const k = calibration.size >= 2 ? median([...calibration.values()]) : profile.moe ? 0.6 : 1;
  const reference = [...own.entries()].sort((a, b) => b[1].n - a[1].n)[0];
  const current = selectedGpu(c, model.provider);

  const rows = devices
    .map((gpu) => {
      const measured = own.get(gpu);

      const tps =
        measured?.tps ??
        (reference
          ? (reference[1].tps * factor(model, gpu)) / factor(model, reference[0])
          : profile.gb
            ? (factor(model, gpu) * k) / profile.gb
            : 0);

      const source = measured
        ? `measured, ${measured.n} requests`
        : reference
          ? `scaled from ${reference[0]}`
          : profile.gb
            ? "estimate"
            : "size unknown";

      return {
        gpu,
        tps,
        source,
        fits: (model.vram_gb ?? 0) <= gpuMemory[gpu] - 1,
        prefill: measured?.prefill,
      };
    })
    .sort((a, b) => Number(b.fits) - Number(a.fits) || b.tps - a.tps);

  yield* Console.log(
    `${key} (~${model.vram_gb ?? "?"} GB)\n  GPU     VRAM   tok/s   prefill  source`,
  );

  for (const r of rows) {
    yield* Console.log(
      `${r.gpu === current ? "*" : " "} ${r.gpu.padEnd(6)} ${String(gpuMemory[r.gpu]).padStart(5)} ${(r.tps ? r.tps.toFixed(1) : "?").padStart(7)} ${String(Math.round(r.prefill ?? 0) || "-").padStart(9)}  ${r.source}${r.fits ? "" : ", does not fit"}`,
    );
  }
});

function benchBody(model: string) {
  const words =
    "harbor lantern granite orbit velvet signal copper meadow thunder ledger saffron canyon pixel quarry ember willow cobalt anchor tundra glacier falcon prism bramble walnut".split(
      " ",
    );

  let seed = 7;

  const notes = Array.from({ length: 1600 }, () => {
    seed = (seed * 16_807) % 2_147_483_647;

    return words[seed % words.length];
  }).join(" ");

  return {
    model,
    stream: true,
    stream_options: { include_usage: true },
    max_tokens: 256,
    temperature: 0,
    cache_prompt: false,
    messages: [
      {
        role: "user",
        content: `Notes: ${notes}\n\nWrite a long, original essay about the history of lighthouses. Do not quote the notes.`,
      },
    ],
  };
}

const measure = Effect.fn("benchmark.measure")(function* (c: Settings, key: string) {
  const req = Request.post(c.base + "/v1/chat/completions").pipe(
    Request.setHeader("User-Agent", "cllm-bench"),
    Request.bodyJsonUnsafe(benchBody(key)),
  );

  const response = yield* HttpClient.execute(req);

  if (response.status >= 400) {
    return yield* problem(
      `Benchmark failed. HTTP ${response.status} ${(yield* response.text).slice(0, 400)}`,
    );
  }

  const reply = new Reply();
  yield* events(response.stream).pipe(
    Stream.runForEach((chunk) =>
      Effect.gen(function* () {
        if (!chunk) {
          return;
        }

        if (chunk.error) {
          return yield* problem("Benchmark failed. " + JSON.stringify(chunk.error).slice(0, 300));
        }

        reply.observe(chunk, yield* Clock.currentTimeMillis, false);
      }),
    ),
  );
  const elapsed = ((yield* Clock.currentTimeMillis) - reply.first) / 1000;

  const tps = Number(
    reply.timings.predicted_per_second ??
      (reply.first && elapsed > 0 ? (reply.output - 1) / elapsed : 0),
  );

  if (tps <= 0) {
    return yield* problem("No token timings returned by model.");
  }

  yield* Console.log(
    `${key}  ${tps.toFixed(1)} tok/s decode, ${reply.timings.prompt_per_second ?? "-"} tok/s prefill`,
  );
}, Effect.timeout("60 minutes"));

export const bench = Effect.fn("benchmark.run")(function* (
  c: Settings,
  key: string | undefined,
  next: boolean,
) {
  const fs = yield* FileSystem.FileSystem;
  const home = yield* Home;
  const dir = home.file("state", "bench");
  yield* fs.makeDirectory(dir, { recursive: true });

  if (!key) {
    return yield* Console.log(
      "queued benches: " +
        ((yield* fs.readDirectory(dir)).map(decodeURIComponent).join(", ") || "none"),
    );
  }

  if ((yield* home.catalog()).get(key)?.kind !== "chat") {
    return yield* problem("Choose a chat model.");
  }

  if (!next) {
    return yield* measure(c, key);
  }

  const name = encodeURIComponent(key);
  yield* fs.writeFileString(home.file("state", "bench", name), "");
  yield* Console.log(`Queued ${key} for its next idle period.`);
});

export const benchIdle = Effect.fn("benchmark.idle")(function* () {
  const pool = yield* Pool;
  const fs = yield* FileSystem.FileSystem;
  const home = yield* Home;

  for (const b of pool.running()) {
    if (b.endpoint?.inflight || pool.waiting(b.model.key)) {
      continue;
    }

    const file = home.file("state", "bench", encodeURIComponent(b.model.key));

    if (!(yield* fs.exists(file))) {
      continue;
    }

    yield* fs.remove(file);
    yield* measure(pool.settings, b.model.key);
  }
});
