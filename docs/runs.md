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

Use the actual checkpoint file. Resume creates a new report. With `--report`, the byte predictor also saves a verified local copy. The terminal prints the path. Use that path with `--resume` to load the copy. In **Checkpoints**, check the copy status and SHA-256 manifest. A completed run can still have an incomplete copy.

Set `ELYSIUM_RECOVERY_DIR` to a private directory to change the default location under `~/Elysium`. Set `ELYSIUM_AUTO_COPY=0` to skip the automatic copy. Keep the same destination on retries.

For an interrupted copy, set `RUN` to the run ID and repeat the copy command.

```bash
elysium recover "$RUN" checkpoints/checkpoint-180.pt
```

The client checks the source and resumes from the saved bytes. Check free disk space before copying. To set a size limit in GiB, pass `--limit-gib`. By default, `elysium recover` has no size cap. For sharded weights, give the index file and keep all shards beside it.

A local copy can disappear with the machine. Verify a copy on separate storage before deleting the machine. Only load files you trust.

Stopping a run leaves the machine running. If you rented the machine, release it and its disks with your provider. Check the provider inventory and final bill.

## Back up one file to an S3-compatible store

Use only a trusted endpoint. Transfers and storage can cost money. Configure credentials in your local AWS profile. Keep them out of the commands.

The client includes the AWS SDK. Set `STORE`, `BUCKET`, and `REGION` for your store. Use an HTTPS URL for `STORE`. For a test server on loopback, you can use HTTP.

```bash
elysium s3 put checkpoints/checkpoint-8.pt --endpoint "$STORE" --region "$REGION" --bucket "$BUCKET" --prefix private
```

Save the printed digest as `SHA`. Choose a new destination file.

```bash
elysium s3 get restored.pt --sha256 "$SHA" --endpoint "$STORE" --region "$REGION" --bucket "$BUCKET" --prefix private
python examples/train.py --resume restored.pt --steps 16
```

If a transfer stops, repeat the same command. Keep the original until the download passes its hash check and you can resume training.
