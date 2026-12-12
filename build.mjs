import { copyFile, writeFile } from "node:fs/promises";
import { build } from "rolldown";

await build({
  input: { commands: "src/cli.ts", launcher: "src/claude.ts" },
  platform: "node",
  external: ["sharp", "jsonc-parser", "smol-toml"],
  output: { dir: "dist", cleanDir: true, minify: true, format: "esm", comments: { legal: true } },
});

// Node can cache only modules loaded after enableCompileCache runs.
for (const [bin, entry] of [
  ["cli", "commands"],
  ["claude", "launcher"],
]) {
  await writeFile(
    `dist/${bin}.js`,
    `#!/usr/bin/env node
import { enableCompileCache } from "node:module";
enableCompileCache();
await import("./${entry}.js");
`,
    { mode: 0o755 },
  );
}

for (const name of ["effect", "ws", "yaml"]) {
  await copyFile(`node_modules/${name}/LICENSE`, `dist/LICENSE-${name}`);
}

// Notebooks receive just this file and run without a node_modules directory.
await build({
  input: "src/worker/main.ts",
  platform: "node",
  output: { file: "dist/worker/main.js", format: "esm", minify: true },
});
