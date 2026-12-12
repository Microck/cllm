# Configuration

`cllm init` prints the location of `config.yaml`. The default directory is `$XDG_CONFIG_HOME/cllm` or `~/.config/cllm` on Linux and macOS, and `%APPDATA%\cllm` on Windows. Set `CLLM_ROOT` to an absolute directory to isolate an installation. Give each running installation its own port.

The directory contains your private configuration, a writable `models.yaml`, logs and state. Use [the example](../config.example.yaml) as a reference. Keep the generated secrets. `cllm init --force` replaces the configuration and leaves a `config.yaml.bak`. It preserves the gateway key and rendezvous secret unless you supply a replacement.

## Accounts

- For Colab, use `cllm init --provider colab --colab-gpu L4`. The default authentication method is `oauth2`. Use `--colab-auth adc` for application default credentials.
- For Kaggle, pass `--account NAME=/absolute/path/to/kaggle.json` once per account. With no path, Kaggle setup looks in `KAGGLE_CONFIG_DIR` or `~/.kaggle` for `kaggle.json` or `access_token`. Token files require an online username lookup. `cllm account add` also accepts a KGAT token or the contents of a classic credentials file. Avoid recording credentials in shell history.
- `cllm account list` shows configured accounts. `cllm kstatus` queries the provider. Set `disabled: true` to exclude an account from new launches.
- Select one `runtime` for launches. A model's `provider` overrides it. A Kaggle account never provides automatic overflow for Colab.

Use only accounts and workloads allowed by the provider. Set `autoscale.max_backends` to limit simultaneous allocations. This limits jobs, not spending. Check provider usage and use `cllm autoscale off` for manual launches.

## Access

The gateway listens on loopback by default. Local clients can supply `sk-cllm-local` when a client insists on a key. For other devices use `cllm serve --remote` or configure a reachable `relay_host`. Remote model requests need the generated `gateway_api_key` as a bearer token or `x-api-key`. Keep the admin and tool interfaces local. Treat local users and programs that can access the gateway as trusted.

The worker publishes encrypted status through ntfy. Set `ntfy_server` to use your own instance. Alternatively, `cllm init --github-token TOKEN` configures a private gist. This mode copies a gist credential into each private notebook. A configured `hf_token` can also reach the notebook to fetch gated models. Keep notebooks private and restrict tokens to the access they need.

## Clients and services

`cllm connect opencode` configures the OpenAI endpoint. Pass `--mcp` for tool integration where supported. Repeat the command with `--undo` to restore its backup. Undo refuses to overwrite a file edited since setup. `cllm uninstall` restores matching backups and keeps client files you edited. Use `--dry-run` to inspect the removal plan or `--keep-config` to keep settings and state.

`cllm install-service` uses systemd user services, a macOS LaunchAgent, or a Windows logon task. Inspect it with `--print` or remove it with `--uninstall`. `cllm litellm-config` writes a configuration for a separately managed LiteLLM process. The relay can serve both supported chat APIs directly.
