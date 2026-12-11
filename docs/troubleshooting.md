# Troubleshooting

Common errors you may see while setting up or using `cllm`, why they happen, and how to fix them. Run `cllm doctor` first when something is unclear. Every failing check prints the exact command to fix it.

## `cllm: remote access is disabled until gateway_api_key is set in config.yaml`

- **Why:** Requests from another machine or a Docker container are treated as non-local, and `gateway/auth.py` returns HTTP 403 unless a real `gateway_api_key` is configured.
- **Fix:** Run `cllm init --force` to generate a key, or set `gateway_api_key` in `config.yaml`, then restart the relay.

## `cllm: missing or invalid API key`

- **Why:** `gateway/auth.py` returns HTTP 401 when a non-local caller omits the bearer token or sends a key that does not match `gateway_api_key`.
- **Fix:** Send `Authorization: Bearer <gateway_api_key>` with the exact value from `config.yaml`.

## First request takes several minutes

- **Why:** On a cold start the GPU has to start and download the model weights before the server can answer: about 7 minutes on Colab, 8 to 20 on Kaggle (longer when Kaggle queues).
- **Fix:** Wait for the first request to finish; it stays open and resumes once the GPU is ready. Subsequent requests and warmer launches are much faster.

## `relay` or `pool` failures in `cllm doctor`

- **Why:** `cllm doctor` checks the local relay (`/__relay/health`) and active GPU backends before sending probe requests.
- **Fix:** Copy the `->` fix line `cllm doctor` prints:
  - `relay` failed: run `cllm serve` (or `cllm install-service`).
  - `pool` failed (`no backend`): run `cllm up` (or `cllm autoscale on`).
  - `backend <account>` unhealthy: run `cllm rotate`.
  - `rendezvous ntfy` / `rendezvous gist` failed: run `cllm init --force` (for `rendezvous_secret`) or `cllm init --github-token <token>` (for `gist_id`), or check `ntfy_server` / `gist_token`.

## Kaggle token rejected

- **Why:** `gateway/accounts.py` and `gateway/kaggle.py` expect either a Kaggle API token formatted as `KGAT_<32 hex>` or the contents of `kaggle.json`, and Kaggle only grants GPUs to accounts with a verified phone number.
- **Fix:** Open `kaggle.com` → **Settings** → **API** (API Tokens), create a `KGAT_` token (or download `kaggle.json`), verify your phone number if prompted, and add it again with `cllm account add <token>` or save it to `~/.kaggle/access_token`.

## `colab CLI not found`

- **Why:** The Colab runtime drives sessions through Google's `colab` CLI, and cllm could not find it on `PATH`.
- **Fix:** Run `uv tool install google-colab-cli`, then `colab usage` once to sign in. If it lives elsewhere, set `colab_bin:` on the Colab account in `config.yaml`.

## A Colab launch stays queued

- **Why:** The selected GPU pool is full. The runner retries every 30 seconds, and `cllm status` shows the launch as pending.
- **Fix:** Wait, or pick another GPU with the colab account's `gpu:` in `config.yaml`. Bigger GPUs spend compute units faster.
