# Continue training or adapt the model

Start in `first-run` with `base.pt` from the [first run](../README.md#4-save-your-checkpoint). Both commands below read that file and write a new job's checkpoint.

## Resume pretraining

```bash
elysium run --loop driven --plan train.py -- --resume base.pt --steps 12
elysium run --loop driven --wait --yes --no-browser train.py -- --resume base.pt --steps 12
```

The script restores AdamW and starts at step 9. It runs four more updates because `--steps` sets the final step. The job counter can start at 1 again. Retrieve `checkpoint-12.pt` with `elysium get` and a fresh output folder.

## Train a LoRA adapter

```bash
elysium run --loop driven --plan train.py -- --base base.pt
elysium run --loop driven --wait --yes --no-browser train.py -- --base base.pt
```

The script freezes the pretrained model, adds a rank-4 adapter to its output layer and learns a new pattern for eight steps. Only 1,152 parameters can change. The checkpoint includes the frozen weights and adapter.

Use the new job ID and a fresh destination to [download the checkpoint](../README.md#4-save-your-checkpoint). Give the downloaded file a different name so you keep your original `base.pt`. To continue training the adapter, pass its checkpoint to `--resume` with a larger final step.

The separator `--` sends the following options to the Python script.
