"""A deterministic, two-or-more rank byte prediction example."""

import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn


def main():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    cuda = bool(os.environ["CUDA_VISIBLE_DEVICES"])
    device = torch.device("cuda:0" if cuda else "cpu")
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(seconds=60))
    rank, size = dist.get_rank(), dist.get_world_size()
    recipe = os.environ.get("ELYSIUM_RECIPE")
    if recipe:
        from nemo_automodel.components.models.gpt2 import build_gpt2_model

        config = json.loads(Path(recipe).read_text())
        model = build_gpt2_model(vocab_size=256, n_positions=32, n_embd=config["width"],
                                 n_layer=config["layers"], n_head=config["heads"],
                                 bos_token_id=1, eos_token_id=2)
    else:
        model = nn.Sequential(nn.Embedding(256, 32), nn.Linear(32, 256))
    model = nn.parallel.DistributedDataParallel(model.to(device), device_ids=[0] if cuda else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = 1
    if os.environ.get("ELYSIUM_RESUME"):
        state = torch.load(os.environ["ELYSIUM_RESUME"], map_location="cpu", weights_only=True)
        model.module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"] + 1
    text = torch.tensor(list(b"Clouds move across the sky. Rain falls on the lake. "), device=device)
    positions = torch.arange(4 * 33, device=device).view(4, 33)
    output = Path(os.environ["ELYSIUM_OUTPUT_DIR"])
    for step in range(start, int(os.environ["ELYSIUM_STEPS"]) + 1):
        torch.manual_seed(37 + step * size + rank)
        batch = text[(positions + (step - 1) * size + rank) % len(text)]
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=batch[:, :-1]) if recipe else model(batch[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        norm = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
        optimizer.step()
        reduced = loss.detach()
        dist.all_reduce(reduced)
        record = dict(step=step, rank=rank, loss=reduced.item() / size, grad_norm=norm.item(),
                      lr=optimizer.param_groups[0]["lr"])
        print("ELYSIUM " + json.dumps(record), flush=True)
        with (output / "rank.jsonl").open("a") as f:
            print(json.dumps(dict(record, pid=os.getpid(), first_byte=batch[0, 0].item())), file=f)
        stop = torch.tensor(int(rank == 0 and (output / "STOP").exists()), device=device)
        dist.broadcast(stop, src=0)
        if stop.item():
            break
    if rank == 0:
        torch.save(dict(model=model.module.state_dict(), optimizer=optimizer.state_dict(), step=step),
                   output / "saving.pt")
        (output / "saving.pt").replace(output / "checkpoint.pt")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
