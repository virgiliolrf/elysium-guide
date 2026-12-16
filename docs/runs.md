# Inspect and stop a run

In **Training Runs**, select the run ID and check the status, device and last completed step. Use Live mode for your own data.

- **Loss** measures the training objective. Compare it across runs only when the data, reduction and masking match.
- **Learning rate** and **gradient norm** help explain sudden changes in loss. Check the step number and whether clipping ran.
- **Throughput** depends on which tokens or samples were counted. Compare the same units and time window. Padded positions can inflate a token rate.
- **MFU** compares model work per second with device peak throughput. The MCP returns a fraction. The dashboard shows a percent. Missing peak or workload data can leave MFU blank.
- **Memory** can mean current allocation, reserved memory or a peak. Read the label and device before changing the batch size.

A dash means a value is unavailable. A selected exactness mode alone does not prove that a run matched a reference.

## Stop safely

For a CLI job, use the ID from `elysium jobs`.

```bash
elysium stop "$JOB"
elysium jobs
```

For a dashboard run, call `stop_run` with the `run_id` and `confirm=false`. Check the preview before repeating with `confirm=true`. Wait for a terminal state. A stopped run may have no checkpoint if the script saves only at the end.

## End billing

The CPU tutorial rents nothing. If you rented machines through Elysium, check the rental ID against your receipt before releasing it. A rental can serve several jobs.

```bash
read -r -p 'Rental ID: ' RENTAL
elysium gpus release "$RENTAL"
```

Check the release receipt and the provider's inventory for remaining instances and disks. For machines you rented directly, use the provider's controls. Stopping training, closing the dashboard and removing a node from a workspace can all leave billing active. Keep the final bill separate from any estimate.
