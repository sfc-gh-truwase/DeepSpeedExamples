# H2D/D2H microbench

Pageable vs Torch pin vs native-unregistered vs native-registered. Use
`--skip-native-register` on accelerators without `register_host_memory`.

See the [parent README](../README.md).

On Ascend 910B3, run `npu_bench/h2d_d2h_npu.sh` (`SCOPE=single|all`, `MODE=4k|2m|64k`) from
`benchmarks/cpu_offload` for the wall-clock copy rows; see
[`npu_bench/BLOG_TABLES_NPU.md`](../npu_bench/BLOG_TABLES_NPU.md).
