# Request and job lifetimes

The Node process owns the HTTP server, the GPU pool and its local tools. Effect layers supply the filesystem, HTTP client, subprocesses and shared pool. The gateway reloads changed settings and catalog entries. Restart it to change the listening address.

1. The relay selects a model and checks access before contacting a provider. The local fallback, if enabled, serves chat when no eligible GPU is online.
2. The pool reserves an account before starting a job. Requests for the same conversation share a lock. A lease holds a slot until the response ends or the client disconnects.
3. The provider receives a private script containing a temporary Node worker and only the selected engine's adapters. Colab streams it over SSH. Kaggle runs a private script kernel. Model setup and the worker proxy run on the provider.
4. The worker publishes authenticated status using a key derived for this launch. The gateway checks the announced endpoint before admitting traffic. Prompts go directly to the worker through its tunnel.
5. The relay parses streamed model events for both streaming and JSON clients. It records timing and token counts in `logs/requests.jsonl`. It retains recent conversation prefixes in memory for handoff.
6. The supervisor checks queue and startup deadlines, health, idleness and expiry. It can start a replacement before retiring a busy backend. The local weekly usage estimate is stored in `state/quota.json`.

`cllm down` stops a job or the whole pool. `cllm stop` also exits the gateway. A graceful exit runs provider cleanup. The gateway keeps each provider session ID under `state` until cleanup succeeds. After a crash, run `cllm down` with the same configuration to stop those sessions. Check the provider if cleanup fails. The remote worker also enforces its session deadline.
