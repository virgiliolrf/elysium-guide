# Connect a machine to your workspace

The [CPU exercise](../README.md) works offline after installation. For the hosted dashboard, get the approved API and console addresses from your workspace administrator. Run this in your activated environment.

```bash
read -r -p 'API URL: ' API
read -r -p 'Console URL: ' CONSOLE
elysium connect --api-url "$API" --console-url "$CONSOLE"
```

Check the address, sign in and approve the connection in your browser. Leave this terminal open. In a second terminal, activate the same environment and run `elysium whoami`. Check the account and workspace against the dashboard before adding a machine. For later visits, run `elysium connect` with the saved account.

If the dashboard cannot reach the Bridge, run the command on the computer that opens the dashboard. Check that you approved the right workspace. If the browser stays closed in WSL, follow the link in the terminal. Keep the Bridge on loopback. Never paste a token or private key into chat.

## Check an NVIDIA GPU

Use a separate Python environment with the CUDA build of PyTorch approved for your driver and the Elysium wheel from the [installation step](../README.md#1-get-the-client). Run these checks where training will run.

```bash
nvidia-smi
python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

Both commands should show the expected GPU. If only the first works, check which Python environment is active. On WSL, run both checks inside Ubuntu.

## Register through MCP

[Start the MCP server](mcp.md) and call `list_nodes` first. A local CLI fleet and a dashboard workspace have separate inventories.

For a local workspace, call `connect_node` with these arguments. Use `"cpu"` instead of `"cuda"` for a local CPU.

```json
{"name":"desk","transport":"local","local_device":"cuda"}
```

For SSH, use a machine you control with a supported accelerator, a working Python environment and a verified SSH host key. Give the client the **paths** to your identity and known-hosts files. Replace every example value below. Use absolute Linux paths when the client runs in WSL.

```json
{
  "name": "trainer",
  "transport": "ssh",
  "host": "gpu.example.org",
  "ssh_user": "trainer",
  "ssh_port": 22,
  "identity_file": "/home/me/.ssh/id_ed25519",
  "known_hosts": "/home/me/.ssh/known_hosts",
  "python_path": "/opt/train/bin/python",
  "site": "lab"
}
```

If prompted, verify the host fingerprint with the machine owner over a separate channel before approving it. Stop if the key changed unexpectedly. A CPU-only SSH host can return `DISCOVERY-NO-DEVICE`. Use local CPU mode for that exercise.

Wait for `list_nodes` to show a validated machine in the training role. Check the device and available memory in **Compute**. If a browser tab did not open, use the returned `dashboard_url`.
