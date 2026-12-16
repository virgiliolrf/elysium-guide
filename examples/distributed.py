"""Native two-process CPU training on a trusted network."""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def train():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    model = DistributedDataParallel(nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    rng = torch.Generator().manual_seed(37 + dist.get_rank())
    for step in range(1, 11):
        x = torch.randn(8, 4, generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), x.sum(dim=1, keepdim=True))
        loss.backward()
        optimizer.step()
        mean = loss.detach().clone()
        dist.all_reduce(mean)
        if dist.get_rank() == 0:
            print("step", step, "loss", (mean / dist.get_world_size()).item())
    for p in model.parameters():
        copies = [torch.empty_like(p) for _ in range(dist.get_world_size())]
        dist.all_gather(copies, p.detach())
        if not all(torch.equal(p, copy) for copy in copies):
            raise RuntimeError("Final weights differ.")
    print("Rank", os.environ["RANK"], "has matching weights.")


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        train()
    finally:
        dist.destroy_process_group()
