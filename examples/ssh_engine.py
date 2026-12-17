"""Train a byte predictor on two or more SSH stages."""
import json
import os
from pathlib import Path

import torch
from torch import nn

import elysium


def train():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    device = torch.device("cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    recipe = os.environ.get("ELYSIUM_RECIPE")
    if recipe:
        from nemo_automodel.components.models.gpt2 import GPT2LMHeadModel

        config = json.loads(Path(recipe).read_text())
        model = GPT2LMHeadModel(vocab_size=256, n_positions=32, n_embd=config["width"],
                                 n_layer=config["layers"], n_head=config["heads"],
                                 dropout=config.get("dropout", 0.1))
    else:
        model = nn.Sequential(nn.Embedding(256, 32), nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 256))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    first = 1
    if os.environ.get("ELYSIUM_RESUME"):
        state = torch.load(os.environ["ELYSIUM_RESUME"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["step"] + 1
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    model, optimizer = elysium.wrap(model, optimizer)
    text = torch.tensor(list(b"Clouds move across the sky. Rain falls on the lake. "), device=device)
    positions = torch.arange(34, device=device).view(2, 17)
    output = Path(os.environ["ELYSIUM_OUTPUT_DIR"])
    for step in range(first, int(os.environ["ELYSIUM_STEPS"]) + 1):
        batch = text[(positions + step) % len(text)]
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1], use_cache=False) if recipe else model(batch[:, :-1])
        logits = getattr(logits, "logits", logits)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        with (output / "training.jsonl").open("a") as log:
            print(json.dumps(dict(step=step, loss=loss.item())), file=log)
        if (output / "STOP").exists():
            break
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()
                    if device.type == "cuda" else None), output / "saving.pt")
    (output / "saving.pt").replace(output / "checkpoint.pt")


if __name__ == "__main__":
    train()
