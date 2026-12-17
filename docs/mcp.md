# Connect an MCP client

[Install the workspace client](connect.md#link-your-workspace). For MCP access, you can skip the terminal login. Keep keys and passwords out of your MCP configuration.

Call `whoami` in either client. The first call opens a browser if you need to sign in. Check the workspace and approve only a request you started. Both clients share one local Bridge in the same profile. If the browser cannot open, run `elysium connect` in your terminal.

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

For [SSH training](ssh-training.md), preview your script or recipe before confirming a run. ChatGPT needs a compatible [MCP connection](https://help.openai.com/en/articles/12584461). These local commands do not create one. Keep local ports private.

## Train a workspace program

Use the [current client](connect.md#link-your-workspace) and a workspace with managed training enabled.
Call `controller_programs` in the server you plan to use. Choose a listed name.
If the tool is unavailable, check the workspace and client version.

| Server | Preview | Confirm |
| --- | --- | --- |
| Either server | `preview_plan` with `script` | `submit_run` |
| Elysium NeMo | `nemo_plan` with `recipe` | `nemo_launch` |

The alias `plan_run` still works for PyTorch. On the NeMo server, use `controller_programs` with `{"kind":"torch"}` to list PyTorch programs. To find AutoModel recipes, call `nemo_suggest` with `{"task":"lora"}`. Check the installed catalog before launching a suggestion.

Leave `node_ids` out for automatic placement or pass device IDs from the catalog in stage order.
Check the selected devices. A recipe marked `requires_cuda` needs at least one CUDA device.
For your own SSH workers, see [automatic placement, manual pipelines and native DDP](ssh-training.md).

Repeat the preview arguments with the returned `plan_id` and `"confirm":true`.
Use the same trial to retry a request. Change `trial` to start a separate run.

Check `get_run` for both training status and `checkpointCopy.state`. Wait for
`verified` before releasing the source. The default destination is under
`~/Elysium/`. For S3, set `checkpoint_destination` to `s3://bucket/prefix` at
preview and confirmation. Keep AWS credentials on your computer. To retry
an interrupted copy, call `download_checkpoint` with the run ID.

## Check the plan and the actual run

Use `optimization_options` to see available settings. On workspaces with planning enabled, `preview_placement` uses your selected devices. `plan_parallelism` estimates costs from the topology measurements you supply. Neither reserves hardware.

After the first step, use `get_run_optimization` to check `observed.placement`. If it is missing, the workers have not confirmed the layout. An estimated tensor parallel layout does not enable tensor parallel training.

## Inspect a long run

`get_run_metrics` reports MFU and idle time (`bubble`) as fractions by default. Pass `"units":"percent"` to compare them with the API and CSV. For example, 0.42 is 42%.

For raw values, set `offset` to 0 in `get_run_metrics`. Pass each `nextOffset` back as `offset` until it is null. For custom observations, call `get_training_events`. While `hasMore` is true, pass `next` as `after`. Check `dropped` for gaps. Set `include_data` to true only when you need to review shared examples or media.

Call `preview_offline` with the training run ID to check GPU availability. To compare [offline results](offline.md), call `compare_evaluations` with both evaluation run IDs, both checkpoint hashes, the dataset, version, and split.
