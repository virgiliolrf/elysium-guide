# Train your first model

Train a byte predictor on your CPU. You will save a checkpoint, resume training, and adapt the model to a new pattern.

The examples run in PyTorch without an account. To pair your computer with **Compute** and track runs, [install the client](docs/connect.md#link-your-workspace) included in this guide.

This guide includes **Elysium Client 0.2.0rc9**, a release candidate. Both [MCP servers](docs/mcp.md) accept PyTorch scripts. For NeMo recipes, use `elysium-nemo-mcp`. [Training over SSH](docs/ssh-training.md) requires a workspace with a compatible runtime.

## Set up Python

Use Linux or Ubuntu 24.04 in WSL 2. You need Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). On Windows, run the commands in Ubuntu.

```bash
git clone https://github.com/virgiliolrf/elysium-guide.git
cd elysium-guide
uv venv --python 3.12
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
uv pip install numpy==2.5.5
uv pip check
python -c "import torch; print(torch.__version__)"
```

Check that the packages are compatible and the version starts with `2.14.1`. For NVIDIA GPUs, use the [CUDA setup](docs/connect.md) instead.

## Train for eight steps

```bash
python examples/train.py
```

The program predicts the next byte in `abcdef`. It prints one row per update. On CPU, loss starts near 5.64 and ends near 2.53. The last line reads `Saved checkpoint-8.pt`.

## Resume training

```bash
python examples/train.py --resume checkpoints/checkpoint-8.pt --steps 16
```

The first row shows step 9. The program saves the model and AdamW state in `checkpoints/checkpoint-16.pt`. The step count is the target, including earlier steps.

## Train a LoRA adapter

```bash
ELYSIUM_CHECKPOINT_DIR=adapter python examples/train.py --base checkpoints/checkpoint-8.pt
```

The program freezes the base model and trains 1,152 parameters on `acebdf`. Look for `adapter/checkpoint-8.pt`. Keep separate directories for different runs to avoid overwriting files.

## Next steps

- [Train a Transformer with Hugging Face](docs/adapt.md)
- [Use NeMo AutoModel or check a GRPO recipe](docs/rl.md)
- [Run two processes or use two hosts](docs/distributed.md)
- [Link your workspace and register a machine](docs/connect.md)
- [Report metrics, stop a run, and resume](docs/runs.md)
- [Connect an MCP client](docs/mcp.md)
