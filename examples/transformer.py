"""Train a small Llama model on bytes. All examples are generated here."""

import argparse
import copy
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, LlamaConfig


def score(model, ids):
    logits = model(ids, use_cache=False).logits[:, :-1].float()
    return logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).sum((1, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pretrain", "finetune", "lora", "qlora", "dpo"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--report", metavar="NODE_ID")
    args = parser.parse_args()
    torch.manual_seed(37)
    torch.set_num_threads(1)
    base = Path("models/pretrain")
    if args.mode == "pretrain":
        config = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=64, use_cache=False)
        model = AutoModelForCausalLM.from_config(config).to(args.device)
    elif not (base / "config.json").is_file():
        parser.error("Run pretrain first.")
    elif args.mode == "qlora":
        if args.device != "cuda":
            parser.error("Use --device cuda for this NF4 example.")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, device_map={"": 0}, quantization_config=quant
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True).to(args.device)
    if args.mode in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model

        adapter = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, adapter)
    if args.mode == "dpo":
        reference = copy.deepcopy(model).requires_grad_(False).eval()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable parameters", sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=0.001)
    pattern = b"cat runs. " if args.mode == "pretrain" else b"dog runs. "
    tokens = torch.tensor(list(pattern), device=args.device)
    offsets = torch.arange(33, device=args.device)[None, :] + torch.arange(4, device=args.device)[:, None]
    reporting = nullcontext()
    if args.report:
        from elysium_client import TrainingRun

        reporting = TrainingRun(args.report, args.mode, 10, script="transformer.py")
    with reporting as run:
        if run:
            print("Run", run.id, flush=True)
        for step in range(1, 11):
            if run and run.stopped():
                return
            ids = tokens[(offsets + step) % len(pattern)]
            optimizer.zero_grad(set_to_none=True)
            if args.mode == "dpo":
                # Keep the first byte as the prompt. Prefer the original continuation.
                rejected = torch.cat([ids[:, :1], ids[:, 1:].flip(1)], dim=1)
                with torch.no_grad():
                    baseline = score(reference, ids) - score(reference, rejected)
                gap = score(model, ids) - score(model, rejected) - baseline
                loss = -F.logsigmoid(0.1 * gap).mean()
            else:
                loss = model(ids, labels=ids, use_cache=False).loss
            loss.backward()
            norm = torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
            optimizer.step()
            values = dict(loss=loss.item(), grad_norm=norm.item(), lr=optimizer.param_groups[0]["lr"])
            print(json.dumps({"step": step, **values}), flush=True)
            if run:
                run.log(step, optimizer_steps=step, **values)
        model.save_pretrained(Path("models") / args.mode)


if __name__ == "__main__":
    main()
