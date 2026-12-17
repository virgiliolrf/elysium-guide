# Train and adapt a Llama model

Activate the [CUDA environment](connect.md). The example creates a small model with random weights and uses text in the script. It downloads no pretrained weights.

```bash
uv pip install transformers==5.19.0 peft==0.22.0 bitsandbytes==0.51.0
uv pip check
python examples/transformer.py pretrain --device cuda
```

Check for ten loss values and the files in `models/pretrain`. Each command below starts from that same checkpoint.

```bash
python examples/transformer.py finetune --device cuda
python examples/transformer.py lora --device cuda
python examples/transformer.py qlora --device cuda
python examples/transformer.py dpo --device cuda
```

Full fine-tuning updates all 361,088 parameters. LoRA trains 7,168 parameters. QLoRA keeps the base weights in NF4 and trains the adapter. This example requires CUDA with BF16 support for QLoRA.

Direct preference optimization uses a frozen reference. The preferred continuation follows the original pattern. The rejected continuation reverses the bytes after the first byte. Use these pairs to check the training loop. They cannot measure real model quality.

Find each result under `models` in the directory named after its command. Keep the base model with your adapters.

[Compare the base model and LoRA on your GPU](offline.md).
