"""Train a GPT-2 model built by NeMo AutoModel. The loop uses PyTorch."""

import argparse
import json
from contextlib import nullcontext

import torch
from nemo_automodel.components.models.gpt2 import build_gpt2_model
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--report", metavar="NODE_ID")
    args = parser.parse_args()
    torch.manual_seed(37)
    torch.set_num_threads(1)
    model = build_gpt2_model(vocab_size=256, n_positions=32, n_embd=128,
                             n_layer=2, n_head=4, bos_token_id=1, eos_token_id=2)
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids = torch.tensor(list(b"Day follows night. "), device=args.device)
    positions = torch.arange(4 * 33, device=args.device).view(4, 33)
    reporting = nullcontext()
    if args.report:
        from elysium_client import TrainingRun

        reporting = TrainingRun(args.report, "gpt2", 10, script="nemo_pretrain.py")
    with reporting as run:
        if run:
            print("Run", run.id, flush=True)
        for step in range(1, 11):
            if run and run.stopped():
                return
            optimizer.zero_grad(set_to_none=True)
            batch = ids[(positions + step) % len(ids)]
            logits = model(input_ids=batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
            loss.backward()
            norm = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
            optimizer.step()
            values = dict(loss=loss.item(), grad_norm=norm.item(), lr=optimizer.param_groups[0]["lr"])
            print(json.dumps({"step": step, **values}), flush=True)
            if run:
                run.log(step, optimizer_steps=step, **values)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                   "nemo-gpt2.pt")


if __name__ == "__main__":
    main()
