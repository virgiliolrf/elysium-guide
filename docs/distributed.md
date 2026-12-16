# Compare two PyTorch workers

Activate the CPU environment. The example uses PyTorch DistributedDataParallel and Gloo. Each rank trains on its own batches. The program compares the final weights across ranks.

## On one Linux computer

```bash
GLOO_SOCKET_IFNAME=lo torchrun --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --nproc-per-node=2 examples/distributed.py
```

Both ranks should report matching weights after step 10. This tests two processes on one machine.

## On two hosts

Use only an isolated, trusted private network. Keep all training ports off the public internet. Install the same CPU environment and guide on each machine. Run the commands from the guide directory.

Set `LEADER` to the first host's private address on both machines. Set `RANK` to 0 on the first host and 1 on the second.

```bash
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="${RANK:?Set RANK}" \
  --master-addr="${LEADER:?Set LEADER}" --master-port=29500 examples/distributed.py
```

If the workers wait at startup, check the private route and both rank numbers. This command runs PyTorch directly. It creates no workspace report.
