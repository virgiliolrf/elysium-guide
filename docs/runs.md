# Track a training run

This page requires the [workspace client](connect.md#link-your-workspace). Use the node ID that matches the device on this computer.

```bash
elysium nodes
python examples/train.py --report desk
elysium runs
```

Open **Training Runs** and choose the printed run ID. For a GPU run, use `python examples/train.py --device cuda --report workstation`.

## Read the charts

Open **Metrics**. Select **Step** and set smoothing to zero to compare raw points. Use **Export CSV** to save the visible series.

- Loss measures prediction error on the training batch.
- The gradient norm measures the gradients before the update.
- The learning rate comes from the optimizer.
- The byte predictor counts 64 target tokens per update. Its timer excludes reporting and checkpoint writes.

A dash means the program has no reading. These examples do not report a GPU utilization percentage, MFU, a hardware price, or a validation score.

## Stop and resume

For a longer run, set `--steps 1000`. Select **Stop training** while it runs. The byte predictor checks before each update. Wait for the terminal to print the saved filename.

If the last saved step was 180, resume with this command.

```bash
python examples/train.py --resume checkpoints/checkpoint-180.pt --steps 1000 --report desk
```

Use the actual checkpoint file. Resume creates a new report. The checkpoint stays on the training machine. Back it up before deleting a machine. Only load files you trust.

Stopping a run leaves the machine running. If you rented the machine, release it and its disks with your provider. Check the provider inventory and final bill.
