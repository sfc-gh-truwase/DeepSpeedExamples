# Model-tensor CPU offload

Pin vs pageable step time for ZeRO CPU offload of parameters and/or optimizer
states. Default `--zero-stage 3` (param + optimizer). `--zero-stage 1` or `2`
offloads the optimizer only.

See the [parent README](../README.md).

H200 (ZeRO-3 param+optim, pin on/off; the published blog rows):

```bash
ulimit -l unlimited
python bench.py --model Qwen/Qwen3-8B --batch 1 --seq 4096 --steps 10
python bench.py --model Qwen/Qwen3.5-9B --batch 1 --seq 4096 --steps 10
```

Ascend 910B3 rows use `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B` at seq 2048. Run
`FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh` (or `FAMILY=qwen3.5`) from
`benchmarks/cpu_offload`; see [`npu_bench/BLOG_TABLES_NPU.md`](../npu_bench/BLOG_TABLES_NPU.md).

Use `Qwen/Qwen3-4B` if host RAM is under ~256 GB. Qwen3.5 is instantiated from the text config when the hub card is multimodal. MoE/FP8 ids are rejected.
