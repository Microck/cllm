# Subagents and MCP

Use the local worker interface only with trusted tools. Workers run on your computer with your account's permissions. They may execute commands, edit files and send prompts to the configured model.

```sh
cllm spawn "Explain the parser" --harness claude-code --cwd . --async
cllm subagents --status RUNNING
cllm subagents --id ID
cllm subagents --cancel ID
```

Use `--scope PATH` to identify permitted files and `--verify COMMAND` for a verification command. Scope checks report detected Git changes after execution. They do not sandbox a process. Shell tasks interpret the instructions as a Bash command. Results and captured output can contain private information and are stored under `state/subagents`.

`cllm mcp` speaks newline-delimited JSON-RPC over stdio. `cllm mcp --config` prints a client configuration. The running gateway also accepts local JSON-RPC POST requests at `/mcp`. The tools are `spawn_harness_subagent`, `list_subagents`, `get_subagent_status` and `cancel_subagent`. Use `cllm connect TOOL --mcp` for supported clients.
