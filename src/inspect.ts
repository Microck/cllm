import type { Redacted } from "effect";
import { Config, Console, Effect, Option, Schema as S } from "effect";
import { HttpClient, HttpClientRequest as Request } from "effect/http";
import { stringify } from "yaml";
import { selectedGpu, gpuMemory, Home, problem } from "./config.js";
import type { Entry, Settings } from "./config.js";
import { array, object, string } from "./protocol.js";
import type { Json } from "./protocol.js";

const preference: Array<string> = [
  "Q4_K_M",
  "Q4_K_S",
  "IQ4_XS",
  "Q4_K_L",
  "MXFP4_MOE",
  "MXFP4",
  "Q4_1",
  "Q4_0",
  "IQ4_NL",
  "Q5_K_S",
  "Q5_K_M",
  "Q3_K_L",
  "IQ3_M",
  "Q3_K_M",
  "IQ3_S",
  "Q3_K_S",
  "IQ3_XS",
  "IQ3_XXS",
  "Q2_K_L",
  "Q2_K",
  "IQ2_M",
  "IQ2_S",
  "IQ2_XS",
  "IQ2_XXS",
  "Q6_K",
  "Q8_0",
];

const mediaDefaults: ReadonlyArray<[string, Json]> = [
  [
    "^Wan",
    {
      size: "832x480",
      num_frames: 81,
      fps: 15,
      steps: 30,
      guidance_scale: 5,
      size_multiple: 16,
      fp32: ["vae"],
      warmup: false,
    },
  ],
  [
    "LTX",
    {
      size: "704x480",
      num_frames: 97,
      fps: 24,
      steps: 30,
      guidance_scale: 3,
      size_multiple: 32,
      warmup: false,
    },
  ],
  [
    "CogVideoX",
    {
      size: "720x480",
      num_frames: 49,
      fps: 8,
      steps: 50,
      guidance_scale: 6,
      size_multiple: 16,
      warmup: false,
    },
  ],
  [
    "HunyuanVideo",
    {
      size: "512x320",
      num_frames: 61,
      fps: 15,
      steps: 30,
      guidance_scale: 6,
      size_multiple: 16,
      warmup: false,
    },
  ],
  [
    "Mochi",
    {
      size: "848x480",
      num_frames: 49,
      fps: 30,
      steps: 50,
      guidance_scale: 4.5,
      size_multiple: 16,
      warmup: false,
    },
  ],
  [
    "Video|Allegro|AnimateDiff",
    {
      size: "512x512",
      num_frames: 49,
      fps: 16,
      steps: 30,
      guidance_scale: 6,
      size_multiple: 16,
      warmup: false,
    },
  ],
  ["StableDiffusionXL", { size: "1024x1024", steps: 30, guidance_scale: 7 }],
  ["StableDiffusion3", { size: "1024x1024", steps: 28, guidance_scale: 7 }],
  ["Flux", { size: "1024x1024", steps: 28, guidance_scale: 3.5 }],
  [
    "^StableDiffusionPipeline|^StableDiffusion$",
    { size: "512x512", steps: 30, guidance_scale: 7.5 },
  ],
  [
    "PixArt|Sana|Lumina|AuraFlow|Kolors|HiDream",
    { size: "1024x1024", steps: 25, guidance_scale: 4.5 },
  ],
];

const parsers: ReadonlyArray<[string, string, string | null]> = [
  ["qwen4", "qwen4", "qwen4"],
  ["qwen3", "hermes", "qwen3"],
  ["qwen2", "hermes", null],
  ["llama4", "llama4_pythonic", null],
  ["llama", "llama3_json", null],
  ["mistral", "mistral", null],
  ["gpt_oss", "openai", "openai_gptoss"],
  ["deepseek_v3", "deepseek_v3", "deepseek_r1"],
  ["glm4_moe", "glm45", "glm45"],
  ["gemma4", "gemma4", "gemma4"],
];

const contexts = [
  4096, 8192, 16_384, 24_576, 32_768, 49_152, 65_536, 98_304, 131_072, 196_608, 262_144,
];

const FileInfo = S.Struct({
  path: S.String,
  size: S.Finite,
  type: S.String,
  lfs: S.optionalKey(S.Struct({ size: S.Finite })),
});

type FileInfo = typeof FileInfo.Type;

type Token = Redacted.Redacted<string> | undefined;

export function parseSource(value: string) {
  const source = decodeURI(value.trim())
    .replace(
      /^(?:(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/(?:models\/)?|hf:\/\/)/i,
      "",
    )
    .replace(/[?#].*$/, "")
    .replace(/\/$/, "");

  const match = source.match(
    /^([\w.-]+\/[\w.-]+)(?::(.+)|\/(?:resolve|blob)\/[^/]+\/(.+)|\/tree\/[^/]+)?$/,
  );

  if (!match?.[1] || match[1].split("/").some((part) => /^\.+$/.test(part))) {
    return;
  }

  return { repo: match[1], wanted: match[2] ?? match[3] };
}

const fetchFile = Effect.fn("hub.fetch")(function* (url: string, token: Token, range = false) {
  if (new URL(url).origin !== "https://huggingface.co") {
    return yield* problem("Unexpected registry URL");
  }

  let req = Request.get(url);

  if (token) {
    req = Request.bearerToken(req, token);
  }

  if (range) {
    req = Request.setHeader(req, "Range", "bytes=0-524287");
  }

  const res = yield* HttpClient.execute(req).pipe(
    Effect.timeout("25 seconds"),
    Effect.mapError(() => problem("Could not reach Hugging Face.")),
  );

  if (res.status >= 400) {
    return yield* problem(
      `Hugging Face HTTP ${res.status}. Check the repo name and hf_token for gated models.`,
    );
  }

  if (range && res.status !== 206 && !(Number(res.headers["content-length"]) <= 524_288)) {
    return yield* problem("Hugging Face did not return a bounded file header.");
  }

  return res;
});

const tree = Effect.fn("hub.files")(function* (repo: string, token: Token) {
  const files: Array<FileInfo> = [];
  let url = `https://huggingface.co/api/models/${repo}/tree/main?recursive=true&expand=false`;

  for (let page = 0; page < 20; page++) {
    const res = yield* fetchFile(url, token);
    const entries = yield* S.decodeUnknownEffect(S.Array(FileInfo))(yield* res.json);

    for (const f of entries) {
      if (f.type === "file") {
        files.push({ ...f, size: f.lfs?.size ?? f.size });
      }
    }

    const next = res.headers.link?.match(/<([^>]+)>;\s*rel="next"/)?.[1];

    if (!next) {
      return files;
    }

    url = next;
  }

  return yield* problem("Registry listing exceeded 20 pages.");
});

export function candidates(files: ReadonlyArray<{ path: string; size: number }>) {
  const groups = new Map<string, { file: string; size: number; parts: number; count: number }>();

  for (const { path, size } of files) {
    if (!/\.gguf$/i.test(path) || /mmproj|imatrix|(?:^|[-_./])lora[-_.]/i.test(path)) {
      continue;
    }

    const split = path.match(/^(.+)-(\d{5})-of-(\d{5})\.gguf$/i);
    const key = split?.[1] ?? path;

    const group = groups.get(key) ?? {
      file: "",
      size: 0,
      parts: 0,
      count: Number(split?.[3] ?? 1),
    };

    group.size += size / 1e9;
    group.parts++;

    if (!split || Number(split[2]) === 1) {
      group.file = path;
    }

    groups.set(key, group);
  }

  return [...groups.values()]
    .flatMap((g) => {
      if (!g.file || g.count !== g.parts) {
        return [];
      }

      const base = g.file.split("/").at(-1) ?? "";

      const quant =
        base
          .match(
            /(?<![a-z0-9])(?:i1-)?(?:i?q\d(?:_[a-z0-9]+)*|mxfp4(?:_moe)?|bf16|f16|f32)(?![a-z0-9])/gi,
          )
          ?.at(-1)
          ?.toUpperCase()
          .replace(/^I1-/, "i1-") ?? "";

      const rank = preference.indexOf(quant.replace(/^i1-/, ""));

      return {
        ...g,
        quant,
        rank: (rank < 0 ? preference.length : rank) * 2 + Number(!quant.startsWith("i1-")),
      };
    })
    .sort((a, b) => a.rank - b.rank || a.size - b.size);
}

export function pick(files: ReturnType<typeof candidates>, memory: number, wanted?: string) {
  if (wanted) {
    return (
      files.find((f) => f.file === wanted || f.file.split("/").at(-1) === wanted) ??
      files.find((f) => f.quant.toLowerCase().replace(/^i1-/, "") === wanted.toLowerCase()) ??
      files.find((f) => f.file.toLowerCase().includes(wanted.toLowerCase()))
    );
  }

  return (
    files.find((f) => f.quant.endsWith("Q5_K_M") && f.size <= memory * 0.4) ??
    files.find((f) => f.size <= memory * 0.73) ??
    [...files].sort((a, b) => a.size - b.size)[0]
  );
}

// GGUF metadata precedes the tensors. Stop at tokenizer tables, which can exceed the range request.
export function geometry(buffer: ArrayBuffer) {
  const view = new DataView(buffer);
  const values = new Map<string, number | string>();
  let offset = 0;

  const read = (n: number) => {
    const at = offset;
    offset += n;

    return at;
  };

  const u32 = () => view.getUint32(read(4), true);
  const u64 = () => Number(view.getBigUint64(read(8), true));

  const utf8 = () => {
    const length = u64();

    return new TextDecoder().decode(new Uint8Array(buffer, read(length), length));
  };

  function scalar(type: number) {
    switch (type) {
      case 0:
      case 1:
      case 7:
        return view.getUint8(read(1));
      case 2:
      case 3:
        return view.getUint16(read(2), true);
      case 4:
      case 5:
        return u32();
      case 6:
        return view.getFloat32(read(4), true);
      case 8:
        return utf8();
      case 10:
      case 11:
        return u64();
      case 12:
        return view.getFloat64(read(8), true);
      default:
        throw new RangeError("Invalid metadata type");
    }
  }

  try {
    if (u32() !== 0x46_55_47_47 || ![2, 3].includes(u32())) {
      return {};
    }

    u64();
    const count = u64();

    for (let i = 0; i < count; i++) {
      const name = utf8();

      if (name.startsWith("tokenizer.")) {
        break;
      }

      const type = u32();

      if (type !== 9) {
        values.set(name, scalar(type));
      } else {
        const element = u32(),
          len = u64();

        let max = 0;

        for (let j = 0; j < len; j++) {
          max = Math.max(max, Number(scalar(element)));
        }

        values.set(name, max);
      }
    }
  } catch {
    /* A bounded header can end partway through a metadata value. */
  }

  const get = (key: string) =>
    Number(values.get(values.get("general.architecture") + "." + key) ?? 0);

  const heads = get("attention.head_count");
  const key = get("attention.key_length") || Math.floor(get("embedding_length") / heads);
  const layers = get("block_count") / (get("full_attention_interval") || 1);

  const kv =
    layers *
    (get("attention.head_count_kv") || heads) *
    (key + (get("attention.value_length") || key)) *
    2;

  return { native: get("context_length") || undefined, kv: kv || undefined };
}

function sampling(repo: string) {
  if (/gpt-oss/i.test(repo)) {
    return ["--temp", "1.0", "--top-p", "1.0"];
  }

  if (/code(?!x)|devstral/i.test(repo)) {
    return ["--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0"];
  }

  if (
    /thinking|reason|qwq|r1|magistral|glm-z1/i.test(repo) ||
    (/qwen3/i.test(repo) && !/instruct/i.test(repo))
  ) {
    return [
      "--temp",
      "0.6",
      "--top-p",
      "0.95",
      "--top-k",
      "20",
      "--min-p",
      "0",
      "--reasoning-format",
      "deepseek",
      "--reasoning-budget",
      "16384",
    ];
  }

  return ["--temp", "0.7", "--top-p", "0.9"];
}

const inspectGguf = Effect.fn("hub.gguf")(function* (
  repo: string,
  files: Array<FileInfo>,
  token: Token,
  mem: number,
  wanted?: string,
  ctx?: number,
) {
  const chosen = pick(candidates(files), mem, wanted);

  if (!chosen) {
    return yield* problem(
      `No complete GGUF matching ${wanted ?? "this model"}. Check --file or try --engine vllm for safetensors.`,
    );
  }

  const url = `https://huggingface.co/${repo}/resolve/main/${chosen.file.split("/").map(encodeURIComponent).join("/")}`;

  const profile = yield* fetchFile(url, token, true).pipe(
    Effect.flatMap((r) => r.arrayBuffer),
    Effect.map(geometry),
    Effect.option,
  );

  const { native, kv } = Option.getOrUndefined(profile) ?? {};

  const cap = kv
    ? Math.min(native ?? 262_144, ((mem - 3 - chosen.size) * 1e9) / kv)
    : Math.min(native ?? 32_768, 32_768);

  const context = ctx ?? (kv ? (contexts.findLast((n) => n <= cap) ?? 4096) : cap);
  const vram = kv ? chosen.size + (kv * context) / 1e9 + 1.5 : chosen.size * 1.1 + 2.5;

  if (!kv) {
    yield* Console.warn("Could not read attention metadata. Context and memory are estimates.");
  }

  if (native && context > native) {
    yield* Console.warn(`Requested context exceeds the native ${native} tokens.`);
  }

  const args = [
    ...sampling(repo),
    "-b",
    "2048",
    "-ub",
    "1024",
    "--cache-type-k",
    "f16",
    "--cache-type-v",
    "f16",
  ];

  if (mem === 30) {
    args.push("-sm", "tensor");
  }

  const entry: Entry = {
    hf: repo,
    file: chosen.file,
    quant: chosen.quant || "Q4_K_M",
    ctx: context,
    args,
    vram_gb: Math.ceil(vram),
    tags: ["unverified"],
  };

  return { entry, fits: vram <= mem - 1 && chosen.size <= mem - 2 };
});

export function vllm(
  repo: string,
  files: ReadonlyArray<{ path: string; size: number }>,
  info: Json,
  mem: number,
  ctx?: number,
) {
  const total =
    files.filter((f) => /^[^/]+\.safetensors$/.test(f.path)).reduce((n, f) => n + f.size, 0) / 1e9;

  if (!total) {
    return;
  }

  const config = object(info.text_config ?? info);
  const type = string(config.model_type ?? info.model_type).toLowerCase();
  const parser = parsers.find(([prefix]) => type.startsWith(prefix));
  const args: Array<string> = [];

  if (parser) {
    args.push(
      "--tool-call-parser",
      parser[0] === "qwen3" && /coder/i.test(repo) ? "qwen3_coder" : parser[1],
    );

    if (parser[2]) {
      args.push("--reasoning-parser", parser[2]);
    }
  }

  const vram = Math.ceil(total * 1.1 + 2);

  const entry: Entry = {
    hf: repo,
    runtime: "vllm",
    ctx: ctx ?? Math.min(32_768, Number(config.max_position_embeddings ?? 32_768)),
    vram_gb: vram,
    args,
    tags: ["vllm", "unverified"],
  };

  return { entry, fits: vram <= mem * 0.9 };
}

interface MediaOptions {
  size?: string;
  variant?: string | null;
}

function mediaOptions(pipeline: string): MediaOptions & Json {
  return { ...mediaDefaults.find(([rx]) => new RegExp(rx).test(pipeline))?.[1] };
}

const diffusers = Effect.fn("hub.diffusers")(function* (
  repo: string,
  files: Array<FileInfo>,
  token: Token,
  index: Json,
) {
  const pipeline = string(index._class_name);

  if (
    /imagetovideo|i2v|stablevideodiffusion|img2vid|video2video|videotovideo|inpaint|img2img|imagetoimage/i.test(
      pipeline,
    )
  ) {
    return yield* problem(`${pipeline} needs an input image or video.`);
  }

  const kind = /video|wan|ltx|mochi|allegro|animatediff/i.test(pipeline) ? "video" : "image";

  let size = 0,
    largest = 0,
    variant = false;

  for (const [name, value] of Object.entries(index)) {
    if (name.startsWith("_") || !array(value)[0]) {
      continue;
    }

    const component = files.filter((f) => f.path.startsWith(name + "/"));
    let weights = component.filter((f) => f.path.endsWith(".safetensors"));

    if (!weights.length) {
      weights = component.filter((f) => /\.(bin|ckpt|pt|pth)$/.test(f.path));
    }

    const half = weights.filter((f) => /\.fp16[.-]/.test(f.path));
    const plain = weights.filter((f) => !/\.(fp32|bf16|non_ema|ema)[.-]/.test(f.path));
    const use = half.length ? half : plain.length ? plain : weights;
    let gb = use.reduce((sum, f) => sum + f.size, 0) / 1e9;
    const sample = use[0]?.path;

    if (half.length) {
      variant = true;
    } else if (sample?.endsWith(".safetensors")) {
      const header = yield* fetchFile(
        `https://huggingface.co/${repo}/resolve/main/${sample}`,
        token,
        true,
      ).pipe(
        Effect.flatMap((r) => r.text),
        Effect.option,
      );

      if (/"dtype"\s*:\s*"(?:F32|FLOAT32)"/.test(Option.getOrElse(header, () => ""))) {
        gb /= 2;
      }
    }

    size += gb;
    largest = Math.max(largest, gb);
  }

  if (!size) {
    return yield* problem("No pipeline weights found.");
  }

  const opts = mediaOptions(pipeline);

  if (!variant) {
    opts.variant = null;
  }

  if (/turbo|lightning|lcm|schnell|hyper/i.test(repo)) {
    Object.assign(opts, { steps: 4, guidance_scale: 0 });
  }

  if (/turbo/i.test(repo)) {
    opts.size = "512x512";
  }

  const vram = size <= 11.5 ? size * 1.15 + 1 : largest <= 13.5 ? Math.min(15, largest + 3) : 4;

  const entry: Entry = {
    hf: repo,
    runtime: "diffusers",
    kind,
    opts,
    vram_gb: Math.ceil(vram),
    tags: [kind, "diffusers", "unverified"],
  };

  return { entry, fits: size <= 28 };
});

export interface AddOptions {
  source: string;
  name?: string;
  file?: string;
  ctx?: number;
  engine?: string;
  dryRun: boolean;
  force: boolean;
  default: boolean;
}

export const addModel = Effect.fn("catalog.add")(function* (c: Settings, o: AddOptions) {
  const source = yield* Effect.try({
    try: () => parseSource(o.source),
    catch: () => problem("Malformed URL"),
  });

  if (!source) {
    return yield* problem("Expected a Hugging Face org/name or model URL.");
  }

  const { repo, wanted } = source;
  const home = yield* Home;
  const models = yield* home.catalog();

  const base = repo
    .slice(repo.indexOf("/") + 1)
    .replace(/[-_.]?(i1[-_.])?gguf$/i, "")
    .toLowerCase()
    .replaceAll(/[^a-z0-9.]+/g, "-");

  let key = o.name ?? base;

  if (!o.name) {
    for (let i = 2; models.has(key); i++) {
      key = base + "-" + i;
    }
  }

  if (!/^[a-zA-Z0-9][\w.-]*$/.test(key) || models.has(key)) {
    return yield* problem("Choose a valid, unused model name.");
  }

  const token =
    c.hf_token ?? Option.getOrUndefined(yield* Config.Redacted("HF_TOKEN").pipe(Config.option));

  const gpu = selectedGpu(c);
  const mem = gpuMemory[gpu];
  const files = yield* tree(repo, token);

  const info = (filename: string) =>
    fetchFile(`https://huggingface.co/${repo}/resolve/main/${filename}`, token).pipe(
      Effect.flatMap((r) => r.json),
      Effect.map(object),
    );

  const result =
    o.engine === "vllm"
      ? vllm(repo, files, yield* info("config.json"), mem, o.ctx)
      : !o.engine && files.some((f) => f.path === "model_index.json")
        ? yield* diffusers(repo, files, token, yield* info("model_index.json"))
        : yield* inspectGguf(repo, files, token, mem, o.file ?? wanted, o.ctx);

  if (!result) {
    return yield* problem("vLLM needs top-level safetensors weights.");
  }

  yield* Console.log(`${gpu} (${mem} GB)\n${stringify({ [key]: result.entry })}`);

  if (!result.fits) {
    yield* Console.warn(`This model does not fit ${gpu}. Choose a smaller model or context.`);
  }

  if (o.dryRun) {
    return;
  }

  if (!result.fits && !o.force) {
    return yield* problem("Use --force only if the estimate is wrong.");
  }

  if (o.default && result.entry.kind) {
    return yield* problem("Only chat models can be the default.");
  }

  yield* home.edit([[["models", key], result.entry]], home.models);

  if (o.default) {
    yield* home.edit([[["default_model"], key]]);
  }
});
