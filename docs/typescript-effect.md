# TypeScript port acceptance contract

The reference is cllm 0.7.2 (eae5ba65). The npm package owns both cllm and claude-cllm. Installation and gateway startup must work without uv, pip, or a Python gateway. The selected provider CLI and the remote model's own dependencies are separate.

- Preserve the command surface, CLLM_ROOT isolation, first-run setup, YAML edits and backups, and credential-free status output. Keep models.yaml and templates as the model catalog. Resolve named engines, aliases, provider pins and GPU sizing once.
- Preserve model inspection, measured and estimated speed, immediate and deferred benchmarks, tool configuration and undo, service management, diagnostics, subagents and MCP.
- Answer OpenAI and Anthropic requests in streaming and JSON modes. Preserve tools, usage, context errors, cancellation, output loop cutoff, request metrics, image and video routing. Fail promptly without a backend or account. Restrict remote callers to authenticated model routes.
- Provision only the selected runtime, track each launch, release on failure, stop and idle, and enforce capacity, affinity, health, queue, quota and expiry policy. Keep kernel announcements authenticated and secrets out of public state.
- Exercise the installed commands in disposable directories, use real loopback requests for the relay, and compare engine arguments with the checked-in Python reference fixtures. Never require a live account for the default tests.
- Compare installed CLI launch time, gateway readiness and resident memory on the same host. Keep the notebook worker self-contained and load native image processing only for image requests.
- Expose a credential-free catalog through `models --json`. Continue setup must preserve existing YAML comments and models, reject legacy JSON and support exact undo.
- Report `compact_at` on live and catalog rows. Use the selected backend's context, keep the dense-model thresholds by default, and support per-model `compact_reserve` and an explicit `CLLM_AUTO_COMPACT_CTX`.
- Keep help and local model selection independent of the HTTP server and client integration parsers. Check fresh processes with and without a populated compile cache, and compare gateway RSS at readiness and after traffic.

## Measuring startup

Run the packed CLI in a disposable home. Measure a fresh Node compile cache by setting a new temporary directory for each command, then repeat with the same directory. Leave `NODE_COMPILE_CACHE` unset so the installed launcher controls caching. Use `NODE_DISABLE_COMPILE_CACHE=1` to check behavior with caching disabled. Report peak RSS for each short command separately from gateway RSS after repeated requests.

Node remains the default. To reproduce the lower-memory experiment on Linux with Bun 1.4.2, run this from a project with the package installed locally and an initialized configuration.

```sh
BUN_JSC_useJIT=false bun node_modules/@microck/cllm/dist/cli.js serve --no-supervisor
```

This disables JIT compilation for that process. Compare readiness, RSS and request latency together. A smaller idle gateway can still take longer to serve requests. The experiment covers the local gateway without a GPU workload.

## Static checks

Run `npm run check` locally and in CI. Use Cloudflare's type-aware Oxlint preset with the additional project rules. Treat applicable Effect diagnostics as errors, including those disabled by default. Review the installed `@effect/tsgo` schema when upgrading.

The CLI depends on Effect's unstable platform APIs for commands, files and HTTP. Keep `unstableApiUsage` off while those APIs are required and pin the Effect versions. This application does not publish a library API. Leave library-author conventions, blanket bans on native JavaScript and Node APIs, and optional style preferences at their disabled defaults. Keep the deprecated `preferSchemaOverJson` out of the rule list. The gateway uses native JSON serialization for protocol output and schemas to validate inputs.
