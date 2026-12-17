# Train over SSH

This page covers Elysium Client 0.2.0rc9. Your workspace must offer the matching SSH runtime. Use dedicated Linux accounts on a trusted private network. Only run programs and checkpoints you trust. The examples train a small byte predictor or NeMo AutoModel GPT-2.

## Prepare each worker

Use a trusted private network. SSH protects the control channel and checkpoint copies. PyTorch collectives use separate ports. Keep them off public networks.

Place the same guide revision in `~/elysium-guide` on both workers. Review the training script and recipe before you run them. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands in a fresh guide directory.

```bash
cd ~/elysium-guide
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
uv pip install "cryptography>=47" zstandard nvidia-ml-py numpy
uv pip install nemo-automodel==0.7.0
uv pip check
```

This build runs on CPUs too. Skip the NeMo install for PyTorch alone. Workers need no workspace login. Keep SSH keys and the [workspace client](connect.md#link-your-workspace) on your computer.

## Choose machines

From your computer, check each SSH host fingerprint with its owner. Confirm that both aliases work with key authentication.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes lab-a uname -m
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes lab-b uname -m
```

In either [MCP client](mcp.md), check `whoami`. Call `connect_node` once for each alias. Review each preview and repeat it with `"confirm":true`.

```json
{"name":"first","ssh_alias":"lab-a","device":"cpu"}
```

```json
{"name":"second","ssh_alias":"lab-b","device":"cpu"}
```

Check `list_nodes`. Use the returned IDs below. Both devices must be available for training. For CUDA, register one physical GPU per worker, such as `cuda:2`. To pin indices, pass `"gpu_indices":{"first":2,"second":0}` with the matching IDs and devices. Each process sees its assigned GPU as device 0. Use distinct GPUs. For a mixed engine run put the GPU last. Mixed hardware may produce small numerical differences. Programs with random operations across device types can be refused. Keep DDP ranks on one device type.

## Preview automatic placement

If your workspace reports a missing controller or runtime, stop here. Check with your workspace administrator before retrying. You can still [train locally](../README.md#train-for-eight-steps).

Use the private IPv4 addresses of your workers in rank order. Allow one port per worker starting at the base port. On one computer use 127.0.0.1 and leave eight consecutive ports per stage available. Do not expose the ports to the internet.

For PyTorch, call `preview_plan` with your [training script](../examples/ssh_engine.py). The alias `plan_run` works too.

```json
{"script":"examples/ssh_engine.py","node_ids":["first","second"],"steps":22,"master_addr":"10.0.0.5","master_port":29546,"worker_addresses":["10.0.0.5","10.0.0.6"]}
```

For NeMo call `nemo_plan` with a recipe and its runner. This example explicitly selects zero dropout for mixed hardware.

```json
{"recipe":"examples/ssh_gpt2_zero_dropout.json","runner":"examples/ssh_engine.py","node_ids":["first","second"],"steps":8,"master_addr":"10.0.0.5","master_port":29546,"worker_addresses":["10.0.0.5","10.0.0.6"]}
```

The final rank runs your script. The worker supplies `elysium.wrap` after you confirm the plan. The client on your computer does not install that module. The preview lists devices. The split appears under **Plan** after the first model call. The probe shows link capacity before training. **Pipeline** shows recorded operations. Use `get_run_optimization` to check the actual groups and transport.

### Choose the stage layout

The default keeps the last worker for your script. Adjacent GPUs of the same class on one host can share an earlier stage. Set `auto_stage_widths` to `false` for one worker per stage. To pin two workers on one host and a third worker for your script, set `stage_widths` to `[2, 1]` and list the three node IDs and addresses in that order.

A wider stage distributes whole model calls. Use one backward per independent microbatch. If your script combines the calls in one backward or shares weights across the split, choose width 1. Automatic capture uses TP 1. A cost estimate for a tensor-parallel group does not enable that layout.

Use the same options in the preview and confirmation. For example, to turn off automatic tuning, keep a fixed split after capture and use a single Python stream, add these fields.

```json
{"auto_optimize":false,"auto_stage_widths":false,"engine":{"recut":false,"p2p_streams":1}}
```

Use `"exactness":"trajectory"` for mixed hardware. Bitwise mode requires matching devices. Some older runtimes use the script default even when you request a mode. Check the reported mode before comparing runs. For a bitwise check, compare losses, gradients, weights and optimizer state against an independent run. The SSH runner does not accept `verify_steps`. Set NeMo kernels in your recipe.

## Optional manual pipeline

Replace the example address with the first worker's private IPv4 address. Choose an unused port. Use `127.0.0.1` only when both workers share a loopback network.

Call `plan_run` on Elysium with the IDs from `list_nodes`.

```json
{"backend":"engine","script":"examples/ssh_pipeline.py","node_ids":["first","second"],"steps":4,"master_addr":"10.0.0.5","master_port":37257,"layer_costs":[2,1,1,1]}
```

For GPT-2, call `nemo_plan` on Elysium NeMo.

```json
{"backend":"engine","recipe":"examples/ssh_gpt2.json","runner":"examples/ssh_pipeline.py","node_ids":["first","second"],"steps":4,"master_addr":"10.0.0.5","master_port":37257,"layer_costs":[1,1]}
```

The workspace must support pipeline planning. Enter one positive integer per hidden block to describe its relative cost. Check the ranges in the preview. Each range includes its start and excludes its end. The two ranks should cover every block once.

Elysium plans the split. [Your script](../examples/ssh_pipeline.py) runs the layers and exchanges tensors directly with PyTorch. Keep that traffic on an isolated network. This mode does not use CutLink or automatic tensor parallelism. Only run trusted code on dedicated SSH accounts. Keep private data and model files on those workers.

## Preview native DDP instead

**PyTorch** — Call `plan_run` on Elysium.

```json
{"backend":"native_ddp","script":"examples/ssh_train.py","node_ids":["first","second"],"steps":12,"master_addr":"10.0.0.5","master_port":37257}
```

**NeMo** — Call `nemo_plan` on Elysium NeMo.

```json
{"backend":"native_ddp","recipe":"examples/ssh_gpt2.json","node_ids":["first","second"],"steps":12,"master_addr":"10.0.0.5","master_port":37257}
```

## Confirm either plan

Check the rank order, device, versions and file hashes. If they differ, sync the project and environment before trying again.

Call `submit_run` for PyTorch or `nemo_launch` for NeMo with the same arguments. The default is another preview. To start, include the returned `plan_id` and `"confirm":true`. Save the `run_id`. Retrying the same confirmation returns the same run. To train again, set a new `trial` string before previewing.

## Check progress and resume

Open `dashboard_url` and check **Metrics**. On either server, call `get_run` and `get_run_metrics` with your run ID. Check the loss and learning rate at each step. The DDP example also reports gradient norm. To stop at an update boundary, call `stop_run` with the ID, then confirm.

The automatic example saves `checkpoint.pt` on the script host. The Bridge copies it to your computer by default. To stream to S3 instead, pass `"checkpoint_destination":"s3://my-bucket/my-prefix"` in both calls. Use the same client profile for recovery. The manual pipeline supports `"checkpoint_layout":"per_rank"` for a separate file from each rank. The older combined example only supports small files.

A completed run can still have a pending copy. Wait for **Verified** in **Checkpoints** before deleting the worker files. After an interruption, reconnect the same Bridge and call `download_checkpoint`. If the file is missing, restore the original file first.

To continue from step 12, repeat the preview with `"resume_run_id":"YOUR_RUN_ID"` and `"steps":20`. Confirm the new plan. The first new step should be 13. Keep the same script, recipe, package versions, device type and rank count.

## Use your own script

For automatic placement, use `elysium.wrap(model, optimizer)` as in [ssh_engine.py](../examples/ssh_engine.py). Your program owns checkpoint contents and restore logic.

For a manual pipeline, read `ELYSIUM_STAGE_RANGES` as JSON. Use your rank to select the blocks and report that range as `layers` in each update. For NeMo, use `runner` to select the Python script that reads your JSON or YAML file from `ELYSIUM_RECIPE`. Put the same files and dependencies on both workers before previewing.

For native DDP, start with [ssh_train.py](../examples/ssh_train.py). Use its rank environment, output directory, stop signal and resume path. Each rank must print one `ELYSIUM ` JSON record per update with its rank, step and reduced loss. Optional `lr` and `grad_norm` must agree across ranks. Save weights, optimizer and any data or random state needed to continue. Only load trusted checkpoints.
