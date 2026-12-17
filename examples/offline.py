"""Score the guide's byte model on this computer. Run after training has exited."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROMPTS = ("cat ", "dog ", "cat runs. cat ", "dog runs. dog ")
TARGET = "runs."


def generate(base, adapter, dest):
    from vllm import LLM, SamplingParams, __version__
    from vllm.lora.request import LoRARequest

    start = time.monotonic()
    engine = LLM(
        model=base, skip_tokenizer_init=True, enforce_eager=True, seed=37,
        gpu_memory_utilization=0.22, max_num_seqs=4, max_model_len=32,
        max_num_batched_tokens=64, dtype="float16", kv_cache_memory_bytes=32 << 20,
        distributed_executor_backend="uni", generation_config="vllm",
        enable_lora=True, max_loras=1, max_lora_rank=8, disable_log_stats=True,
        trust_remote_code=False, load_format="safetensors",
    )
    settings = SamplingParams(temperature=0, max_tokens=5, detokenize=False, ignore_eos=True, seed=37)
    ready = time.monotonic()
    outputs = engine.generate(
        [{"prompt_token_ids": list(x.encode())} for x in PROMPTS], settings,
        lora_request=LoRARequest("adapter", 1, adapter) if adapter else None, use_tqdm=False,
    )
    tokens = [bytes(x.outputs[0].token_ids) for x in outputs]
    if len(tokens) != len(PROMPTS) or any(len(t) != 5 for t in tokens):
        raise ValueError("Incomplete generation.")
    Path(dest).write_text(json.dumps(dict(
        version=__version__, outputs=[t.hex() for t in tokens], load_s=ready - start,
        generate_s=time.monotonic() - ready,
    )))


def restored(run, adapter=False):
    from elysium_client.api import request, segment
    from elysium_client.artifact_copy import sha256

    receipt = request("runs/" + segment(run)).get("checkpointCopy") or {}
    if receipt.get("state") != "verified":
        raise ValueError("Verify the checkpoint locally with elysium recover.")
    root = Path(os.getenv("ELYSIUM_RECOVERY_DIR") or Path.home() / "Elysium")
    workspace = segment(request("auth/whoami")["workspace"]["id"])
    digest = segment(receipt["manifestSha256"])
    folder = root.expanduser().absolute() / workspace / run / digest
    names = (["adapter_model.safetensors", "adapter_config.json"] if adapter else
             ["model.safetensors", "config.json", "generation_config.json"])
    if (folder.is_symlink() or {p.name for p in folder.iterdir()} != set(names)
            or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())):
        raise ValueError("Use a clean copy of the guide model.")
    manifest = [(n, (folder / n).stat().st_size, sha256(folder / n)) for n in names]
    if hashlib.sha256(json.dumps(manifest).encode()).hexdigest() != digest:
        raise ValueError("Checkpoint changed. Restore the verified version.")
    config = json.loads((folder / names[1]).read_bytes())
    required = (dict(peft_type="LORA", r=8, base_model_name_or_path="models/pretrain") if adapter
                else dict(model_type="llama", vocab_size=256, hidden_size=128, num_hidden_layers=2,
                          num_attention_heads=4, intermediate_size=256, num_key_value_heads=2))
    if any(config.get(k) != v for k, v in required.items()) or config.get("auto_map"):
        raise ValueError("This benchmark supports only the guide's Llama and LoRA.")
    return str(folder), digest


def main():
    from elysium_client import TrainingRun
    from elysium_client.api import request, segment

    parser = argparse.ArgumentParser()
    parser.add_argument("base_run")
    parser.add_argument("--adapter-run")
    parser.add_argument("--cluster")
    parser.add_argument("--node")
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--python", default=sys.executable, help="Python with vLLM 0.33.0")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--share", action="store_true", help="Share the four examples and outputs")
    args = parser.parse_args()
    source = segment(args.adapter_run or args.base_run)
    plan = request(f"runs/{source}/offline-preview", dict(
        nodeId=args.node, clusterId=args.cluster, gpuIndex=args.gpu_index,
    ))
    if not plan["ready"]:
        parser.error(plan["reason"])
    slot = plan["selection"]
    node = next(n for n in request("nodes") if n["id"] == slot["nodeId"])
    index = slot["gpuIndex"]
    uuid = node["topology"]["gpuUuids"][index]
    row = subprocess.check_output([
        "nvidia-smi", "-i", str(index), "--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(", ")
    mask = os.getenv("CUDA_VISIBLE_DEVICES", str(index)).split(",")
    if uuid != row[0] or not {uuid, str(index)}.intersection(mask):
        parser.error("Selected GPU is not available on this computer.")
    if int(row[1]) < 4096:
        parser.error("Wait for at least 4 GiB free on this GPU.")
    base, base_hash = restored(args.base_run)
    adapter, digest = restored(source, True) if args.adapter_run else ("", base_hash)
    if digest != slot["checkpoint"]:
        parser.error("Refresh the checkpoint selection.")
    check = subprocess.check_output([
        args.python, "-I", "-c", "from importlib.metadata import version; print(version('vllm'))"
    ], text=True)
    if check.strip() != "0.33.0":
        parser.error("This example requires vLLM 0.33.0.")
    print(json.dumps(dict(**slot, base=base_hash, adapter=bool(adapter), freeMiB=int(row[1]),
                          minimumFreeMiB=4096, share=args.share)), flush=True)
    if not args.confirm:
        return
    reporting = TrainingRun(slot["nodeId"], "offline-lora" if adapter else "offline-base",
                            1, script="offline.py")
    reporting.config["offlineEvaluation"] = slot
    with reporting as run, tempfile.TemporaryDirectory() as temp:
        print("Evaluation", run.id, flush=True)
        env = dict(HOME=str(Path.home()), PATH=os.environ["PATH"], CUDA_VISIBLE_DEVICES=uuid,
                   HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
                   VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_LOGGING_LEVEL="ERROR",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
        dest = Path(temp) / "result.json"
        cmd = [args.python, "-I", __file__, "_worker", base, adapter, str(dest)]
        with subprocess.Popen(cmd, env=env) as worker:
            try:
                while worker.poll() is None:
                    if run.stopped():
                        return
                    time.sleep(1)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
            if worker.returncode:
                raise RuntimeError("Local vLLM failed. No fallback was used.")
        result = json.loads(dest.read_bytes())
        events = []
        stamp = time.time_ns() // 1_000_000

        def record(name, value, kind="scalar", unit=None):
            events.append(dict(id=name, at=stamp, kind=kind, value=value, scope="offline",
                               source="vllm", name=name, step=1, unit=unit, share=args.share))

        scores = []
        for i, (prompt, output) in enumerate(zip(PROMPTS, result["outputs"], strict=True)):
            raw = bytes.fromhex(output)
            scores.append(int(raw == TARGET.encode()))
            if args.share:
                record(f"example.{i}", dict(
                    exampleId=str(i), dataset="byte-patterns", version="v1", split="offline",
                    task="generation", checkpoint=digest, prompt=prompt, reference=TARGET,
                    conditions="vllm-0.33.0-fp16-greedy-5-seed37-" + base_hash,
                    score=scores[-1], response=raw.decode("ascii", errors="backslashreplace"),
                ), "prediction")
        record("exact_match", sum(scores) / len(scores))
        record("load_seconds", result["load_s"], unit="s")
        record("generation_seconds", result["generate_s"], unit="s")
        request(run.path + "/telemetry/batch", {"records": {"trainingEvents": events}})
        run.log(1, optimizer_steps=0)
        print(json.dumps(dict(**result, matches=sum(scores), examples=len(scores))))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        generate(*sys.argv[2:])
    else:
        main()
