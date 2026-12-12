# TypeScript port acceptance contract

The reference is cllm 0.7.2 (eae5ba65). The npm package owns both cllm and claude-cllm. Installation and gateway startup must work without uv, pip, or a Python gateway. The selected provider CLI and the remote model's own dependencies are separate.

- Preserve the command surface, CLLM_ROOT isolation, first-run setup, YAML edits and backups, and credential-free status output. Keep models.yaml and templates as the model catalog. Resolve named engines, aliases, provider pins and GPU sizing once.
- Preserve model inspection, measured and estimated speed, immediate and deferred benchmarks, tool configuration and undo, service management, diagnostics, subagents and MCP.
- Answer OpenAI and Anthropic requests in streaming and JSON modes. Preserve tools, usage, context errors, cancellation, output loop cutoff, request metrics, image and video routing. Fail promptly without a backend or account. Restrict remote callers to authenticated model routes.
- Provision only the selected runtime, track each launch, release on failure, stop and idle, and enforce capacity, affinity, health, queue, quota and expiry policy. Keep kernel announcements authenticated and secrets out of public state.
- Exercise the installed commands in disposable directories, use real loopback requests for the relay, and compare engine arguments with the checked-in Python reference fixtures. Never require a live account for the default tests.
