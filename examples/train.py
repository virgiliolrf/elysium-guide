"""Train a byte predictor on a repeating pattern, then adapt it to a new pattern."""
import argparse
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.blocks = nn.ModuleList([nn.Linear(32, 32) for _ in range(2)])
        self.head = nn.Linear(32, 256)

    def forward(self, x, labels):
        h = self.embedding(x)
        for layer in self.blocks:
            h = torch.tanh(layer(h))
        return F.cross_entropy(self.head(h).flatten(0, 1), labels.flatten())


class LoRA(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        self.down = nn.Linear(32, 4, bias=False)
        self.up = nn.Linear(4, 256, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--base", type=Path, help="Start LoRA from a pretraining checkpoint")
    parser.add_argument("--resume", type=Path, help="Continue a saved run")
    args = parser.parse_args()
    if args.base and args.resume:
        parser.error("Use --base or --resume, one at a time.")
    torch.manual_seed(37)
    torch.set_num_threads(1)
    model = Predictor()
    source = args.base or args.resume
    state = torch.load(source, weights_only=True, map_location="cpu") if source else None
    if args.base:
        model.load_state_dict(state["model"])
    adapt = bool(args.base or (args.resume and state["lora"]))
    if adapt:
        model.requires_grad_(False)
        model.head = LoRA(model.head)
    if args.resume:
        model.load_state_dict(state["model"])
    model.to(args.device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    start = 0
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
    if args.steps <= start:
        parser.error("--steps must exceed the saved step.")
    print("Trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))
    if not os.getenv("NATIVE_TORCH"):
        import elysium
        model, optimizer = elysium.wrap(model, optimizer)

    pattern = b"acebdf" if adapt else b"abcdef"
    tokens = torch.tensor(list(pattern), dtype=torch.long, device=args.device)
    positions = torch.arange(65, device=args.device)
    for i in range(start, args.steps):
        optimizer.zero_grad(set_to_none=True)
        batch = tokens[(positions + i) % len(pattern)]
        loss = model(batch[:-1].view(4, 16), batch[1:].view(4, 16))
        loss.backward()
        optimizer.step()
        print("step", i + 1, "loss", loss.item(), flush=True)

    folder = Path(os.getenv("ELYSIUM_CHECKPOINT_DIR", "checkpoints"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"checkpoint-{args.steps}.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": args.steps, "lora": adapt}, path)
    print("Saved", path.name)


if __name__ == "__main__":
    main()
