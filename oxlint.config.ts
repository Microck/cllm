import cloudflare from "@cloudflare/oxlint-config";
import { defineConfig } from "oxlint";

export default defineConfig({
  extends: [cloudflare],
  env: cloudflare.env,
  ignorePatterns: cloudflare.ignorePatterns,
  rules: {
    "anti-slop/require-readable-spacing": "error",
    "anti-slop/no-module-mocking": "error",
    "anti-slop/no-shape-in-symbol-names": "error",
    "oxc/no-accumulating-spread": "error",
    "anti-slop/no-unknown-parameters": "error",
    "anti-slop/require-safety-comment-for-type-assertion": "error",
    "eslint/complexity": "error",
    "anti-slop/no-runtime-typeof": "error",
    "quality/no-object-parameters": "error",
    "quality/no-known-value-widening": "error",
  },
  jsPlugins: [
    {
      name: "anti-slop",
      specifier: "./node_modules/.cache/anti-slop.mjs",
    },
  ],
});
