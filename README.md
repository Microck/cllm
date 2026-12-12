<div align="center">
  <img src=".github/assets/logo.png" width="128" height="128" alt="cllm logo">
  <h1>cllm</h1>
</div>

cllm serves open-weight models on Colab or Kaggle behind a local OpenAI and Anthropic API. Your client connects to the same address as GPUs start, rotate and stop. The first request can take several minutes while the provider allocates a GPU and loads the model.

## Install

Use Node.js 22.19 or newer and npm.

```sh
npm install -g @microck/cllm
```

If you're upgrading from the Python gateway, stop the GPUs and gateway first. Remove any old login service before upgrading and reinstall it afterwards with `cllm install-service`.

To build from this checkout, run these commands instead.

```sh
npm ci
npm pack
npm install -g ./microck-cllm-0.9.0.tgz
```

## Choose a provider

For Colab, install the [Colab CLI](https://pypi.org/project/google-colab-cli/) and OpenSSH. Use a CLI version that supports `colab ssh -s NAME -- COMMAND`. Sign in with `colab usage`, then run the following command. The default GPU is an L4. Running a GPU spends compute units.

```sh
cllm init --provider colab
```

For Kaggle, install the [Kaggle CLI](https://pypi.org/project/kaggle/) and use a GPU-enabled account. Point cllm at your credential file. Keep the kernel slug dedicated to cllm because the gateway deletes its private serving kernel when it stops the job.

```sh
cllm init --provider kaggle --account ~/.kaggle/kaggle.json
```

## Start the gateway

```sh
cllm serve
```

In a second terminal, try a small model and send a prompt. Fresh configurations stop an idle GPU after 25 minutes. `cllm down` releases the current GPUs. `cllm stop` shuts down the gateway and releases its jobs.

```sh
cllm model validate-3b
cllm test "What is 7 times 6?"
cllm status
cllm down
```

OpenAI clients use `http://127.0.0.1:8080/v1`. Anthropic clients use `http://127.0.0.1:8080`. Choose `cllm` to follow the current chat model or pass a catalog key. `claude-cllm` launches an installed Claude Code client. `cllm connect` lists other clients and their setup modes.

| Task | Command |
| --- | --- |
| List models or change the default | `cllm models`, `cllm models --json`, `cllm model KEY` |
| Add or remove the Continue provider | `cllm connect continue`, `cllm connect continue --undo` |
| Inspect weights and memory before adding a model | `cllm add ORG/REPO --dry-run` |
| Prewarm or rotate a GPU | `cllm up --model KEY`, `cllm rotate` |
| Compare estimates and actual throughput | `cllm speed KEY`, `cllm bench KEY` |
| Manage background startup | `cllm install-service --print` |
| Inspect a command's options | `cllm COMMAND --help` |

## Streaming examples

With the gateway running, run `npm ci` in this checkout and try either SDK. Each example sends a real prompt and can start a GPU.

```sh
node examples/openai-chat.ts
node examples/anthropic-messages.ts
```

Both use the local gateway and the current model. Set `CLLM_URL` to the gateway origin without `/v1`, `CLLM_MODEL` to a catalog key and `CLLM_API_KEY` to your gateway key when connecting remotely.

## Guides

- [Configuration, credentials and remote access](docs/configuration.md)
- [Models, engines and media](docs/models.md)
- [How the gateway manages requests and GPU jobs](docs/how-it-works.md)
- [Subagents and MCP](docs/cross_harness_subagent_spawning.md)
- [Open WebUI](docs/open-webui.md)
- [Troubleshooting](docs/troubleshooting.md)

## Development

Run `npm ci`, `npm run check`, `npm run build` and `npm test` in that order. The integration tests use the compiled CLI, isolated homes and loopback servers. `npm run test:install` installs a fresh tarball into a temporary directory. Neither workflow needs a cloud account.

The TypeScript worker runs inside a small Python notebook entry point. The optional PyTorch and ComfyUI adapters have a separate Python test job in [CI](.github/workflows/tests.yml). The local package never installs a Python environment.
