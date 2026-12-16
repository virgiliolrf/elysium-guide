# Check a NeMo-RL training recipe

Start with a [connected NeMo MCP server](mcp.md) and a trusted NeMo-RL installation. This example uses [NeMo-RL 0.8.0 at revision 47395b2](https://github.com/NVIDIA-NeMo/RL/tree/47395b253473f38b5caaf1a9841928a90ba7a275). The Elysium MCP package provides the client. Your training environment also needs the matching NeMo-RL dependencies, Ray, vLLM, CUDA and access to the model and dataset.

Use the [upstream math recipe](https://github.com/NVIDIA-NeMo/RL/blob/47395b253473f38b5caaf1a9841928a90ba7a275/examples/configs/grpo_math_1B.yaml). It uses Qwen2.5-1.5B and OpenMathInstruct-2. Check their terms and storage requirements before running. The preview reads the recipe without downloading weights or training.

## Preview one GRPO update

Set `ELYSIUM_NEMO_ROOT` in the NeMo server's environment to the absolute path of the NeMo-RL checkout. Restart that server. Call `nemo_recipes` with `{"contains":"grpo_math_1B"}` and confirm the recipe is listed.

Call `nemo_plan` with the arguments below. Replace `trainer` with a validated node ID from `list_nodes`.

```json
{
  "component": "RL",
  "recipe": "examples/configs/grpo_math_1B.yaml",
  "node_ids": ["trainer"],
  "overrides": {
    "cluster.num_nodes": 1,
    "cluster.gpus_per_node": 1,
    "grpo.max_num_steps": 1
  }
}
```

Check the model, data, step limit and placement. This example requests one policy GPU. The plan also needs a separate GPU to generate samples with vLLM. With just one available GPU, expect `can_launch=false`. Use a validated host with separate training and generation devices, check the device roles and repeat the plan. Adding a CPU worker will not satisfy that requirement.

## Decide whether to launch

Call `nemo_launch` with the same arguments and `"confirm": false`. Resolve any refusal before proceeding. Check available memory, the number of prompts and samples, the time limit and any charges. One optimizer update can still require hundreds of generated samples.

Only when the plan is ready and you approve the cost, repeat `nemo_launch` with `"confirm": true`. Keep the returned run ID. Check the logs for sample generation, a policy update and weight synchronization. Query `get_run_metrics` separately for `rl_reward` and `rl_kl`. Check which policies the KL metric compares before interpreting it. A successful preview alone tells you nothing about training quality.

[Stop the run and release any rented resources](runs.md) when finished.
