# Train your first model with Elysium

Train a small PyTorch model on your CPU, save its weights, then adapt it with LoRA. The model learns which byte comes next in a repeating pattern. The script creates its own training data. You can run it without a cloud account or a GPU.

## 1. Get the client

Ask your workspace administrator for the approved **elysium-core 0.1.0** wheel and its checksum. You need that file to continue. The guide contains only examples. The client is distributed separately.

Use Bash on Linux with Git, Python 3.12 and `uv`. On Windows, open Ubuntu 24.04 in WSL 2. Keep the project under your Linux home directory and run all commands in the same Linux environment.

Start in a new directory containing `elysium_core-0.1.0-py3-none-any.whl`. Compare the first command's output with the checksum you received before you install anything.

```bash
sha256sum elysium_core-0.1.0-py3-none-any.whl
git clone https://github.com/virgiliolrf/elysium-guide.git
uv venv --python 3.12 --seed .guide
source .guide/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install './elysium_core-0.1.0-py3-none-any.whl[mcp]'
python -m pip check
elysium --help
```

You should see `No broken requirements found` and the Elysium command list. This environment uses CPU-only PyTorch. See [Connect a GPU](docs/connect.md) for CUDA.

## 2. Pick a machine

Keep the environment, client wheel and private files outside the training folder. Elysium may copy the project to a worker.

```bash
mkdir first-run
cp elysium-guide/examples/train.py first-run/
cd first-run
elysium gpus add laptop --site desk --fleet tutorial --local --device cpu
elysium run --loop driven --plan train.py
```

Check that the plan lists `laptop`, `cpu` and one stage. Planning leaves the weights unchanged. If the project is too large, check that `first-run` contains only your training files.

## 3. Train

```bash
elysium run --loop driven --wait --yes --no-browser train.py
elysium jobs
```

Look for eight steps and a job ID followed by `succeeded`. Loss should fall as the model learns the pattern. This exercise checks that you can train and recover a model. It says little about performance on unseen data.

## 4. Save your checkpoint

Paste the successful job ID when prompted.

```bash
read -r -p 'Job ID: ' JOB
elysium get "$JOB" --out ../saved
cp ../saved/files/elysium_checkpoints/checkpoint-8.pt base.pt
test -s base.pt && echo 'Checkpoint ready'
```

Keep `../saved` as a backup. The checkpoint includes the model, optimizer and step number. Only load checkpoints you trust.

## Next steps

- [Resume the run or train a LoRA adapter](docs/adapt.md)
- [Sign in and connect a local or SSH machine](docs/connect.md)
- [Train from an MCP client](docs/mcp.md)
- [Check a NeMo-RL recipe](docs/rl.md)
- [Read metrics, stop a job and release rented machines](docs/runs.md)
