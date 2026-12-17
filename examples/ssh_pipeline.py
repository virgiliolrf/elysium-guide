"""Two-stage training example. Use only on a trusted private training network."""
import io
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn


def stage_model(rank, ranges):
    recipe = os.environ.get("ELYSIUM_RECIPE")
    if recipe:
        from nemo_automodel.components.models.gpt2 import build_gpt2_model

        cfg = json.loads(Path(recipe).read_text())
        if cfg["model"] != "gpt2":
            raise ValueError("Expected a GPT-2 recipe.")
        width = cfg["width"]
        model = build_gpt2_model(vocab_size=256, n_positions=32, n_embd=width,
                                 n_layer=cfg["layers"], n_head=cfg["heads"])
        blocks = list(model.h)
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0
        embedding, position, norm, head = model.wte, model.wpe, model.ln_f, model.lm_head
    else:
        width = 32
        embedding, position = nn.Embedding(256, width), nn.Embedding(32, width)
        blocks = [nn.Sequential(nn.Linear(width, width), nn.GELU()) for _ in range(4)]
        norm, head = nn.LayerNorm(width), nn.Linear(width, 256)
    if len(ranges) != 2 or ranges[-1][1] != len(blocks):
        raise ValueError("Use two ranks and one cost per hidden block.")
    a, b = ranges[rank]
    owned = dict(blocks=nn.Sequential(*blocks[a:b]))
    if rank == 0:
        owned.update(embedding=embedding, position=position)
    else:
        owned.update(norm=norm, head=head)
    return nn.ModuleDict(owned), width, bool(recipe)


def snapshot(rank, state, device, folder):
    if os.environ.get("ELYSIUM_CHECKPOINT_LAYOUT") == "per_rank":
        torch.save(state, folder / "saving.pt")
        (folder / "saving.pt").replace(folder / "checkpoint.pt")
        return
    # Older clients require one small combined file.
    data = io.BytesIO()
    torch.save(state, data)
    part = torch.frombuffer(data.getbuffer(), dtype=torch.uint8)
    limit = 32 << 20
    if part.numel() > limit:
        raise ValueError("Use a smaller example.")
    if rank:
        dist.send(torch.tensor([part.numel()], device=device), dst=0)
        dist.send(part.to(device), dst=0)
    else:
        length = torch.empty(1, dtype=torch.long, device=device)
        dist.recv(length, src=1)
        if not 0 < length.item() <= limit:
            raise ValueError("Invalid shard length.")
        peer = torch.empty(length.item(), dtype=torch.uint8, device=device)
        dist.recv(peer, src=1)
        torch.save({"step": state["step"], "parts": [part, peer.cpu()]}, folder / "saving.pt")
        (folder / "saving.pt").replace(folder / "checkpoint.pt")


def train():
    rank = dist.get_rank()
    ranges = json.loads(os.environ["ELYSIUM_STAGE_RANGES"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    folder = Path(os.environ["ELYSIUM_OUTPUT_DIR"])
    torch.manual_seed(731)
    model, width, tied = stage_model(rank, ranges)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
    schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.95)
    start = 0
    if os.environ.get("ELYSIUM_RESUME"):
        saved = torch.load(os.environ["ELYSIUM_RESUME"], weights_only=True, map_location="cpu")
        if os.environ.get("ELYSIUM_CHECKPOINT_LAYOUT") == "per_rank":
            state = saved
        else:
            state = torch.load(io.BytesIO(saved["parts"][rank].numpy().tobytes()),
                               weights_only=True, map_location="cpu")
        if state["layers"] != ranges[rank] or saved["step"] != state["step"]:
            raise ValueError("Checkpoint does not match this partition.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
    text = torch.tensor(list(b"Clouds move across the sky. Rain falls on the lake. "), device=device)
    for step in range(start + 1, int(os.environ["ELYSIUM_STEPS"]) + 1):
        pos = torch.arange(33, device=device)
        batch = text[(pos + (step - 1) * 32) % len(text)].unsqueeze(0)
        opt.zero_grad(set_to_none=True)
        if rank == 0:
            x = model.embedding(batch[:, :-1]) + model.position(pos[:-1])
            hidden = model.blocks(x)
            dist.send(hidden.detach().contiguous(), dst=1)
            grad = torch.empty_like(hidden)
            dist.recv(grad, src=1)
            hidden.backward(grad)
            loss = torch.empty((), device=device)
        else:
            hidden = torch.empty((1, 32, width), device=device)
            dist.recv(hidden, src=0)
            y = model.blocks(hidden.requires_grad_())
            logits = model.head(model.norm(y))
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), batch[0, 1:])
            loss.backward()
            dist.send(hidden.grad.contiguous(), dst=0)
        if tied:
            # The first and last layers own replicas of one tied parameter.
            dist.all_reduce(model.head.weight.grad if rank else model.embedding.weight.grad)
        value = loss.detach()
        dist.broadcast(value, src=1)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        schedule.step()
        record = dict(step=step, rank=rank, layers=ranges[rank], loss=value.item(), lr=lr)
        print("ELYSIUM " + json.dumps(record), flush=True)
        with (folder / "rank.jsonl").open("a") as f:
            print(json.dumps(dict(record, pid=os.getpid(), sent=hidden.numel()*hidden.element_size())), file=f)
        stop = torch.tensor(int((folder / "STOP").exists()), device=device)
        dist.all_reduce(stop)
        if stop.item():
            break
    snapshot(rank, dict(step=step, layers=ranges[rank], model=model.state_dict(),
                         optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                         rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()
                         if device.type == "cuda" else None), device, folder)
    dist.barrier()


if __name__ == "__main__":
    torch.set_num_threads(1)
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(seconds=60))
    try:
        train()
    finally:
        dist.destroy_process_group()
