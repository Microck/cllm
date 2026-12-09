#!/usr/bin/env bash
# Legacy helper. Prefer `cllm remote` (downloads cloudflared on demand) or `remote_enabled: true`
# in config.yaml with `cllm serve`. Exposes the relay (or LiteLLM) on a public https URL.
exec "${CLLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}/cllm" remote "$@"
