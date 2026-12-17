# Set up your machine

Run these commands in the guide directory. Choose a separate environment for each PyTorch build.

## Use an NVIDIA GPU

Use Linux or WSL 2 with an NVIDIA driver that supports CUDA 13.0. Confirm that `nvidia-smi` shows your GPU.

```bash
uv venv --python 3.12 .gpu
source .gpu/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
uv pip install numpy==2.5.5
uv pip check
python -c "import torch; print(torch.cuda.get_device_name(0))"
python examples/train.py --device cuda
```

If Python reports no CUDA device, check the driver and the active environment. The CPU build cannot run this command.

## Link your workspace

Run these commands from the guide directory with your Python environment active. The guide includes the client in `packages/`. The installer checks its SHA-256 hash and installs the dependencies.

```bash
uv pip install --upgrade -r requirements-client.txt
uv pip check
elysium --help
elysium connect
elysium whoami
```

To check the installed version, run `python -c "from importlib.metadata import version; print(version('elysium-client'))"`. This guide uses `0.2.0rc9`. Restart your MCP client after upgrading.

If the hash check fails, stop. Get the package and `requirements-client.txt` from the same revision of the guide.

Sign in with a verified account. If you need an account, choose **Create account** and enter the code from your email. If the code expires, choose **Verify email**, then **Resend code**. You can run the examples without `--report` while you wait.

Approve only the device code shown by your terminal. Check the workspace name in both the browser and `whoami`. If access expires or you reset your password, run `elysium connect` again.

On native Windows, use PowerShell for the client. Use WSL for the training instructions. Link each environment separately.

```powershell
uv venv --python 3.13 .win
uv pip install --python .win\Scripts\python.exe -r requirements-client.txt
.win\Scripts\elysium.exe connect
.win\Scripts\elysium.exe whoami
```

## Register your computer

Run `elysium connect` on the computer you want to register. In a desktop session, the client opens **Compute** even if you're already signed in. Check the workspace, choose the device, then confirm the registration once.

If the browser shows a different workspace, sign in to the account shown by `elysium whoami`. Run `elysium connect` again if pairing expires. Never paste a token or a pairing link into chat.

If you're using a terminal without a browser, or the console doesn't support pairing yet, preview and confirm in the terminal instead.

```bash
elysium register desk
elysium register desk --confirm
elysium nodes
```

For the first NVIDIA GPU, use `elysium register workstation --device cuda:0 --confirm`. Check the model and status in **Compute**.

## Register an SSH machine

Use an existing OpenSSH alias with key authentication. Verify the host fingerprint with the machine owner before accepting a new key.

```bash
ssh lab-worker uname -m
elysium register lab --ssh-alias lab-worker
elysium register lab --ssh-alias lab-worker --confirm
```

Replace `lab-worker` with your alias. Keep private keys on your computer. For a distributed run, [prepare both workers and preview the plan](ssh-training.md).
