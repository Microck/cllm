import { spawn, type ChildProcess } from "node:child_process";
import { cp, glob, mkdir, writeFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import { once } from "node:events";
import type { Model } from "../config.js";

export interface Job extends Model {
  account: string;
  api_key: string;
  session_seconds: number;
  workdir: string;
  build_only: boolean;
  llamacpp_build: string;
  llamacpp_repo: string;
  llamacpp_ref: string;
  extra_server_args: readonly string[];
  chat_template: string | null;
  ntfy_server: string;
  rendezvous_secret: string;
  gist_id?: string;
  gist_token: string;
  hf_token: string;
  model_hf: string;
  model_key: string;
  hub_url?: string;
  hub_key?: string;
  stage_idx: number;
}

export function llamaArgs(
  m: Model,
  key: string,
  extra: readonly string[],
  template: string | null,
  draft?: string,
) {
  const source = m.file ? ["-hfr", m.hf, "-hff", m.file] : ["-hf", `${m.hf}:${m.quant}`];

  const args = [
    ...source,
    "--host",
    "127.0.0.1",
    "--port",
    "8001",
    "-ngl",
    "99",
    "-c",
    String(m.ctx),
    "-fa",
    "on",
    "--api-key",
    key,
    "--jinja",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "-np",
    "2",
    "--kv-unified",
    "--cache-reuse",
    "256",
    "--cache-ram",
    "16384",
    "-b",
    "2048",
    "-ub",
    "512",
    "--threads-http",
    "4",
    "--no-webui",
    "--metrics",
    ...(m.args ?? []).map(String),
    ...extra,
  ];

  if (m.mmproj)
    args.push(
      "--mmproj-url",
      `https://huggingface.co/${m.mmproj_repo ?? m.hf}/resolve/main/${m.mmproj}`,
      "--image-max-tokens",
      String(m.image_max_tokens ?? 1024),
    );

  if (template) args.push("--chat-template-file", template);

  if (draft && !args.includes("-md") && !args.includes("--model-draft")) args.push("-md", draft);

  if (
    draft &&
    m.draft_ngld !== undefined &&
    !args.some((a) => ["-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"].includes(a))
  )
    args.push("-ngld", String(m.draft_ngld));

  return args.concat((m.draft_args ?? []).map(String));
}

export function vllmArgs(m: Model, key: string, caps: number[]) {
  const args = [
    "serve",
    m.hf,
    "--served-model-name",
    m.key,
    "--host",
    "127.0.0.1",
    "--port",
    "8001",
    "--api-key",
    key,
    "--max-model-len",
    String(m.ctx),
    "--tensor-parallel-size",
    String(caps.length),
    "--gpu-memory-utilization",
    "0.90",
    "--enable-prefix-caching",
    "--enable-force-include-usage",
  ];

  if (Math.min(...caps) < 8) args.push("--dtype", "half");
  args.push(...(m.args ?? []).map(String));

  if (args.includes("--tool-call-parser")) args.push("--enable-auto-tool-choice");

  return args;
}

// The worker runs in a private temporary directory. Only an explicit cache build writes provider outputs.
export async function run(bin: string, ...args: string[]) {
  const child = spawn(bin, args, { stdio: ["ignore", "pipe", "inherit"] });
  let output = "";
  child.stdout.on("data", (chunk) => {
    output = (output + chunk).slice(-4096);
  });
  const [code] = await once(child, "close");

  if (code !== 0) throw new Error(`${bin} exited ${code}`);

  return output.trim();
}

export const download = (url: string, file: string, ...args: string[]) =>
  run("curl", "-fsSL", "--retry", "3", "-o", file, ...args, url);

async function cached(name: string) {
  for await (const file of glob(`/kaggle/input/**/${basename(name)}`)) return file;
}

async function draftModel(m: Model) {
  if (!m.draft_file) return m.draft_model;
  const path = await cached(m.draft_file);

  if (path) return path;

  if (!m.draft_hf) throw new Error("Missing draft_hf");
  const dst = basename(m.draft_file);
  await download(
    `https://huggingface.co/${m.draft_hf}/resolve/main/${m.draft_file}`,
    dst,
    ...(process.env.HF_TOKEN ? ["-H", `Authorization: Bearer ${process.env.HF_TOKEN}`] : []),
  );

  return dst;
}

async function compile(m: Job, caps: number[]) {
  await run(
    "git",
    "clone",
    "--depth",
    "1",
    "--branch",
    m.llamacpp_ref,
    m.llamacpp_repo,
    "llama.cpp",
  );
  const arches = [...new Set(caps.map((n) => Math.round(n * 10)))].join(";");
  await run(
    "cmake",
    "-S",
    "llama.cpp",
    "-B",
    "build",
    "-DGGML_CUDA=ON",
    `-DCMAKE_CUDA_ARCHITECTURES=${arches}`,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_SERVER=ON",
  );
  await run("cmake", "--build", "build", "--target", "llama-server", "-j", "3");

  if (m.build_only)
    await cp("build/bin", join(m.workdir, "llamacpp-bin"), { recursive: true, dereference: true });

  return "build/bin/llama-server";
}

async function binary(m: Job, caps: number[]) {
  if (m.build_only) return compile(m, caps);
  const tag = m.llamacpp_build;

  const source =
    ["source", "custom", "cache"].includes(tag) ||
    m.llamacpp_repo !== "https://github.com/ggml-org/llama.cpp";

  const attached = (m.prefer_cached_binary ?? source) ? await cached("llama-server") : undefined;

  if (attached) {
    await cp(dirname(attached), "cached", { recursive: true });
    await run("chmod", "+x", "cached/llama-server");

    return "cached/llama-server";
  }

  if (source) return compile(m, caps);

  for (const prefix of ["cudart-llama", "llama"]) {
    const archive = `${prefix}-${tag}-bin-ubuntu-cuda-12.8-x64.tar.gz`;
    await download(
      `https://github.com/ggml-org/llama.cpp/releases/download/${tag}/${archive}`,
      archive,
    );
    await run("tar", "xzf", archive);
  }

  const server = await run("find", ".", "-name", "llama-server", "-print", "-quit");

  if (!server) throw new Error("No llama-server in CUDA archive");

  return server;
}

export async function startEngine(m: Job, caps: number[]): Promise<ChildProcess | undefined> {
  const env = process.env;

  if (m.hf_token) env.HF_TOKEN = m.hf_token;
  // Do not write argument lists to the notebook output. They can include the backend key.
  const stdio = "ignore";

  switch (m.runtime) {
    case "llama.cpp": {
      const bin = await binary(m, caps);

      if (m.build_only) return;
      // CUDA runtime and llama.cpp ship in separate archives. Colab SSH also omits the driver path.
      const libraries = new Set([dirname(bin), "/usr/local/nvidia/lib64", "/usr/lib64-nvidia"]);

      for await (const lib of glob("**/*.so*")) libraries.add(dirname(lib));
      env.LD_LIBRARY_PATH = [...libraries, env.LD_LIBRARY_PATH].filter(Boolean).join(":");
      const template = m.chat_template ? "chat_template.jinja" : null;

      if (template && m.chat_template) await writeFile(template, m.chat_template);

      return spawn(
        bin,
        llamaArgs(m, m.api_key, m.extra_server_args, template, await draftModel(m)),
        { stdio },
      );
    }

    case "custom": {
      if (!m.start) throw new Error("Missing engine command");
      Object.assign(env, {
        CLLM_PORT: "8001",
        CLLM_API_KEY: m.api_key,
        CLLM_MODEL_HF: m.hf,
        CLLM_CTX: String(m.ctx),
        CLLM_GPUS: String(caps.length),
      });
      await mkdir("engine");

      if (m.setup) await run("bash", "-c", "cd engine && (" + m.setup + "\n)");

      return spawn("bash", ["-c", m.start], { cwd: "engine", stdio });
    }

    case "vllm":
      await run("python3", "-m", "pip", "install", "--no-input", "-q", "vllm");

      return spawn("vllm", vllmArgs(m, m.api_key, caps), { stdio });
    default: {
      const proc = spawn("python3", ["-u", "gpu.py"], { stdio: ["pipe", "ignore", "inherit"] });
      const { gist_token: _gist, rendezvous_secret: _channel, ...native } = m;
      proc.stdin.end(JSON.stringify(native));

      return proc;
    }
  }
}
