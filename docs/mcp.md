# Train from an MCP client

The wheel's `mcp` extra installs two local servers. In your activated environment, run the following command.

```bash
command -v elysium-mcp elysium-nemo-mcp
```

Expect two executable paths. In a client that supports **stdio**, add the one you need as a local command, without arguments. Use the absolute path from the terminal. For WSL, run the client in the same Linux environment. If your client accepts an `mcpServers` object, replace the sample paths here.

```json
{
  "mcpServers": {
    "elysium": {"command": "/home/me/lab/.guide/bin/elysium-mcp"},
    "nemo": {"command": "/home/me/lab/.guide/bin/elysium-nemo-mcp"}
  }
}
```

For a hosted workspace, [connect first](connect.md). Restart the client and ask each server to call `whoami` and `list_nodes`. Check that both point to your intended workspace. Stop if either shows a different account. Keep your credentials out of the configuration.

## Submit the byte predictor

Use the Elysium server. Replace the script path and node ID with the absolute path to your copy of `train.py` and the validated ID from `list_nodes`. On a local workspace, call `preview_plan` with these arguments.

```json
{
  "script": "/home/me/lab/first-run/train.py",
  "argv": ["--device", "cuda", "--steps", "8"],
  "node_ids": ["desk"]
}
```

For a CPU, change `cuda` to `cpu`. Check the placement and any refusals. If the hosted API declines local script inspection, run the [CLI plan](../README.md#2-pick-a-machine) in a matching local fleet and check the hosted node selection separately.

When ready, call `submit_run` with the same arguments plus `"total_steps": 8` and a fresh `"idempotency_key"`. This starts training. Reuse that key only to retry the identical request if you lost its response. For LoRA, append `"--base", "base.pt"` to `argv` after placing the checkpoint beside your script.

Save the returned `run_id`. Ask the client to call `get_run`, `get_run_metrics` with `key="loss"` and `list_run_artifacts` for that ID. Compare the last step with **Training Runs** in Live mode. See [metrics and cancellation](runs.md) or [check a NeMo recipe](rl.md).
