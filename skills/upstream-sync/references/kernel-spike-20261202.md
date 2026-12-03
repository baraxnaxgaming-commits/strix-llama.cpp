# Kernel spike: #32224/#32215 on strix/master (2026-12-02)

Spike on Box A: strix/master 8707b3a91 + cherry-pick #32224 (few-row MMQ WMMA RDNA3.5) + #32215 (ddp sum reduction), measured on Qwen3-32B-Q4_K_M, pp2048 at depths 0/12k/32k/64k, -fa 1, r4.

## Results
- Prefill: FLAT (-0.4 to -1.4%, noise). #32224 is a FEW-ROW kernel — decode path only; many-row pp uses regular MMQ.
- The depth cliff (293.6 t/s @0 → 65.2 @64k on baseline) is attention-dominated (KV read through FA tile kernel at depth).
- Implication: upstream MMQ/quantize work does NOT close the Loom prefill gap. The FA kernels (#30370 sparse FA, #32930 MMA FA maskless) are the prefill-adjacent ones — and they are the deep-conflict files.

## Conflict-resolution facts (validated by build)
- `quantize.cu/.cuh`: upstream side is a STRICT SUPERSET — the fork's ROCmFP4 + MUL_MAT_ID quantizers (quantize_mmq_fp4_cuda, quantize_scatter_mmq_fp4_cuda, quantize_mmq_few_id_q8_1_cuda) are already upstream with generalized signatures `(const void* x, ggml_type type_src1, ...)`. Take upstream side, then adapt fork call sites: insert `src1->type` after x pointer — 9 sites in mmq.cu, 2 in mmq-few.cu, 2 in mmvq.cu (quantize_row_q8_1_cuda).
- `quantize_mmq_q8_1_swiglu_cuda` (fused gate/up swiglu quantizer) is FORK-ONLY — NOT in upstream; must be preserved when taking upstream quantize.cu (kernel + wrapper, fork file lines ~555-623 + 654-669; exclude the old quantize_mmq_q8_1_cuda/quantize_row_q8_1_cuda wrappers between/around them).
- `gated_delta_net.cu` (#32215): keep FORK side at gdn_warp_reduce_sum sites (fork's RDNA DPP warp reduce, bit-identical, GDN_DPP_REDUCE guard).
- `fattn-tile.cuh` (#30370): 13-hunk architecture conflict — upstream refactored tile loads to typed templates `flash_attn_load_tile<T_K,T_vec_dot>`; fork has q8_0_KV paths + gfx1151 guards (d0aacfed0). Needs real porting, not side-picking.
- llama-bench in this fork: output flags are `-o jsonl` (stdout) / `-oe` — NO `-of`/`-ofmt`. JSONL fields: avg_ts/stddev_ts, n_depth.
- Build target for HIP arm: `--target llama-bench` (NOT `ggml_rocm`; HIP lib target is `ggml-hip`).

## Artifacts (Box A)
- ~/strix/src-sync-spike (branch spike/upstream-kernels-20261202, tip 46cf77229), ~/strix/src-spike-base (worktree @8707b3a91), builds ~/strix/build-spike-{base,cand}, model ~/models/spike-q4k/Qwen3-32B-Q4_K_M.gguf, results /tmp/spike-*.jsonl
