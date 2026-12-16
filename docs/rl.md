# Train with NeMo

## Pretrain a GPT-2 model

Use a separate Linux environment with CUDA 13.0. Run these commands in the guide directory.

```bash
uv venv --python 3.12 .nemo
source .nemo/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
uv pip install nemo-automodel==0.7.0
uv pip check
python examples/nemo_pretrain.py
```

NeMo AutoModel builds a small GPT-2 model. The PyTorch loop trains it on text in the script. Look for ten updates and `nemo-gpt2.pt`.

To send measurements to your workspace, [install the client](connect.md#link-your-workspace) in this environment. Add `--report workstation` to the last command. Use your own node ID.

## Prepare a NeMo RL run with vLLM

Use a dedicated Linux training machine. Check the [NeMo RL installation requirements](https://github.com/NVIDIA-NeMo/RL/blob/47395b253473f38b5caaf1a9841928a90ba7a275/docs/about/installation.md) first. Keep Ray on an isolated private network.

Open a fresh shell outside the guide directory. NeMo RL needs a different Python version and its Git submodules.

```bash
git clone --no-checkout https://github.com/NVIDIA-NeMo/RL.git nemo-rl
cd nemo-rl
git checkout --detach 47395b253473f38b5caaf1a9841928a90ba7a275
git submodule update --init --recursive
uvx --from uv==0.13.6 uv sync --locked --dry-run --python 3.13 --extra vllm
```

Stop if dependency resolution fails. The check does not train a model.

### Size the generation group

One model can use several GPUs for generation. Multiply the vLLM tensor parallel size by the pipeline parallel size to get the GPUs per replica. For example, TP 2 and PP 2 use four GPUs for one replica. Enable `policy.generation.vllm_cfg.async_engine=true` when PP exceeds one.

If training and generation run on separate devices, count the training GPUs separately. Check that the model, the KV cache, and the runtime fit on the selected devices. A single GPU can run a later benchmark only if the model fits.

### Run the small example

The [GRPO smoke recipe](https://github.com/NVIDIA-NeMo/RL/blob/47395b253473f38b5caaf1a9841928a90ba7a275/examples/configs/grpo_smoke.yaml) uses Qwen3-0.6B and GSM8K. Review the model and dataset terms. The following command downloads dependencies and data and starts training on your own GPU.

```bash
uvx --from uv==0.13.6 uv run --locked --python 3.13 --extra vllm examples/run_grpo.py --config examples/configs/grpo_smoke.yaml
```

Check the training log for generated samples, rewards, and policy updates. The recipe stops after ten steps and disables checkpoints. It runs through the NVIDIA launcher and creates no Elysium report.
