# Troubleshooting

| Symptom | What to check |
| --- | --- |
| Relay offline | Run `cllm serve` in the foreground. Check the configured port and `logs/serve.log` if it was started in the background. |
| No account | Run `cllm account list` and check the runtime and any provider pin. Configure a provider with `cllm init`. |
| Waiting for a GPU | Compare `cllm status --json` with `cllm kstatus`. Check provider capacity, remaining quota and account cooldowns. |
| Colab cannot connect | Verify `colab usage`, OpenSSH and your CLI's support for `colab ssh -s NAME -- COMMAND`. Resolve any local settings or sign-in errors in the CLI first. |
| Cannot reserve a Colab account | Run `cllm down`. If it reports a running session without a name, find it with `colab sessions`, stop it with `colab stop -s <endpoint>` and run `cllm down` again. |
| Worker never becomes ready | Inspect private notebook logs, model access, GPU memory, tunnel availability and the configured rendezvous service. |
| Prompt too long | Reduce the conversation or select a model with a larger context. Confirm that the new model fits. |
| Connection refused after editing YAML | Check the file syntax and account names. Restart after changing the relay address. |
| Client undo refused | Compare the current file with its adjacent `.cllm-*.bak` backup before making further edits. |

`cllm doctor` sends real model requests when a backend is available. `cllm uninstall --dry-run` lists planned removals. Use `--keep-config` to retain configuration and local state. Stop provider jobs before removing a broken installation.
