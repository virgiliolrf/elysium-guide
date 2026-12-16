# Connect an MCP client

These commands require the [workspace client](connect.md#link-your-workspace). Run `elysium whoami` first. Keep keys and passwords out of the MCP configuration.

## Claude Code

Run these commands in the project directory with the client environment active.

```bash
claude mcp add --scope local --transport stdio elysium -- "$(command -v elysium-mcp)"
claude mcp add --scope local --transport stdio elysium-nemo -- "$(command -v elysium-nemo-mcp)"
claude mcp list
```

Check that both servers show **Connected**.

## Codex

```bash
codex mcp add elysium -- "$(command -v elysium-mcp)"
codex mcp add elysium-nemo -- "$(command -v elysium-nemo-mcp)"
codex mcp list
```

Start a new session after you add the servers.

## Check your workspace

Ask each server to call `whoami`, `list_nodes`, and `list_runs`. Confirm the workspace before you make changes.

To preview a CPU registration, call `connect_node` with `{"name":"desk"}`. For SSH, include `"ssh_alias":"lab-worker"`. Confirm with `"confirm":true` after checking the label and device.

Start training in your [terminal](runs.md). Use `get_run` with the printed `run_id`. Call `get_run_metrics` with the same ID and `"key":"loss"`. To stop a run, preview `stop_run` with its ID and repeat with `"confirm":true`.

Both servers support inventory and reports. They cannot launch recipes. ChatGPT needs a compatible [MCP connection](https://help.openai.com/en/articles/12584461). These local commands do not create one. Keep local ports private.
