import { copyFile } from "node:fs/promises";
import { build } from "rolldown";

await build({
  input: { cli: "src/cli.ts", claude: "src/claude.ts" },
  platform: "node",
  external: ["sharp", "jsonc-parser", "smol-toml", "yaml"],
  output: { dir: "dist", cleanDir: true, format: "esm", comments: { legal: true } },
});

for (const name of ["effect", "ws"])
  await copyFile(`node_modules/${name}/LICENSE`, `dist/LICENSE-${name}`);

// Notebooks receive just this file and run without a node_modules directory.
await build({
  input: "src/worker/main.ts",
  platform: "node",
  output: { file: "dist/worker/main.js", format: "esm" },
});
