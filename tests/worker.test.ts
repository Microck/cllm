import { it } from "@effect/vitest";
import { expect } from "vitest";
import { Job } from "../src/model.js";
import { Layer, Effect, FileSystem, Redacted, Schema as S } from "effect";
import { gunzipSync } from "node:zlib";
import sharp from "sharp";
import { Home, normalize } from "../src/config.js";
import { runtime } from "../src/runtime.js";
import { renderKernel } from "../src/providers.js";
import { llamaArgs, vllmArgs } from "../src/worker/engine.js";
import { adaptImages } from "../src/vision.js";
import golden from "./golden/llama_argv.json" with { type: "json" };

it.effect("matches the Python llama-server argument fixtures exactly", () =>
  Effect.gen(function* () {
    const home = yield* Home;
    const models = yield* home.catalog();

    for (const [name, argv] of Object.entries(golden)) {
      const model = models.get(name);

      if (!model) {
        throw Error(name);
      }

      const template = model.template ? "/tmp/chat_template.jinja" : null;
      expect(["/bin/llama-server", ...llamaArgs(model, "cllm-testkey", [], template)]).toEqual(
        argv,
      );
    }

    const base = models.get("validate-3b");

    if (!base) {
      throw Error("Missing test model");
    }

    const draft = { ...base, draft_ngld: 99, mmproj: "projector.gguf" };
    expect(llamaArgs(draft, "test", [], null, "draft.gguf")).toContain("--mmproj-url");
    expect(llamaArgs(draft, "test", [], null, "draft.gguf").slice(-4)).toEqual([
      "-md",
      "draft.gguf",
      "-ngld",
      "99",
    ]);
    const args = vllmArgs({ ...base, args: ["--tool-call-parser", "hermes"] }, "test", [7.5, 7.5]);
    expect(args).toContain("--enable-auto-tool-choice");
    expect(args).toContain("half");
  }).pipe(Effect.provide(Home.at(process.cwd()).pipe(Layer.provide(runtime)))),
);

it.effect("packages only the selected remote engine and removes scoped launch material", () =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem;
    const root = yield* fs.makeTempDirectoryScoped();
    const decodeBundle = S.decodeEffect(S.fromJsonString(S.Struct({ job: Job })));

    const check = Effect.gen(function* () {
      const home = yield* Home;
      expect(home.root.replaceAll("\\", "/")).toBe(root.replaceAll("\\", "/"));
      yield* home.prepare();
      const models = yield* home.catalog();
      const account = { name: "kg1", provider: "kaggle", user: "test" } as const;

      const config = normalize({
        accounts: [account],
        rendezvous_secret: Redacted.make("never-copy-master"),
      });

      for (const runtime of ["llama.cpp", "swarm", "diffusers", "comfyui"]) {
        const model = [...models.values()].find((m) => m.runtime === runtime);

        if (!model) {
          throw Error("Missing " + runtime);
        }

        const kernel = yield* renderKernel(
          { config, account, model, seconds: 3600 },
          Redacted.make("test-key"),
        );

        const encoded = kernel.source.match(/b64decode\("([a-zA-Z0-9+/=]+)"\)\)\)/)?.[1];

        if (!encoded) {
          throw Error("Missing bundle");
        }

        const bundle = gunzipSync(Buffer.from(encoded, "base64")).toString();
        const { job } = yield* decodeBundle(bundle);
        expect(job.key).toBe(model.key);
        expect(job.runtime).toBe(runtime);
        expect(bundle).not.toContain("never-copy-master");
        expect(bundle).toContain("main.js");
        expect(bundle.includes('"gpu.py":')).toBe(runtime !== "llama.cpp");
        expect(bundle.includes('"comfy_video.py":')).toBe(runtime === "comfyui");
        expect(
          JSON.parse(yield* fs.readFileString(kernel.dir + "/kernel-metadata.json")),
        ).toMatchObject({ is_private: true, enable_gpu: true });
      }
    });

    yield* check.pipe(Effect.scoped, Effect.provide(Home.at(root)));
    expect(yield* fs.readDirectory(root + "/state")).toEqual([]);
  }).pipe(Effect.scoped, Effect.provide(runtime)),
);

it("describes embedded pixels for text engines without dropping adjacent tool calls", async () => {
  const image = await sharp({ create: { width: 8, height: 5, channels: 3, background: "red" } })
    .png()
    .toBuffer();

  const tool = { role: "tool", tool_call_id: "a", content: "done" };

  const messages = [
    { role: "user", content: [{ type: "image", source: { data: image.toString("base64") } }] },
    tool,
  ];

  const payload = await Effect.runPromise(adaptImages({ messages }));
  expect(payload).toMatchObject({
    messages: [{ content: [{ type: "text", text: expect.stringContaining("8×5") }] }, tool],
  });
});
