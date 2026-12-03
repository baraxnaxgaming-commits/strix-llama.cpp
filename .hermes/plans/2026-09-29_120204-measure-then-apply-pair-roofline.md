# Measure, then apply: pair roofline, RPC staging audit, and the engram decision

## Goal

Quantify where our two-box Strix Halo pair (V4.1 Flash DIO load) actually sits relative to its hardware ceiling — bandwidth vs orchestration overhead — then apply only the fixes the measurements justify, each landed as a verified change in the llama.cpp fork.

## Current context / assumptions

**Hardware / topology**
- Box A: AMD Ryzen AI Max+ 395 (gfx1151), 128 GB unified, IP `192.168.2.80`, ssh alias `halo-a`, Arch Linux.
- Box B: same silicon, ssh alias `halo-b`. Prod llama.cpp fork binary lives on B at `~/strix/src-dsv41/build-dsv41/bin/llama-server`; A runs `ggml-rpc-server` (default port 50052).
- Pair load = tensor-split: layers on RPC(A) + remainder on ROCm(B), launched with the DIO route (`SPLIT="1.78,1"`, NCMOE=8, fit off). Canonical launch line is documented in `D:/User/Documents/Llama/dsv41/PIPELINE.md` — **copy from there, do not invent flags.**
- Models are hardlinked under `~/Shared/Models` on both boxes. Studio UI on A: `http://192.168.2.80:8888`.

**Model under test**: `DeepSeek-V4.1-Flash` Q2_K DIO variant (38 routed layers + MTP; engram tables Q8_0 ~65 GB, MoE experts ~197 GB). GGUF header parser already exists: `D:/User/Documents/Llama/dsv41/gguf_head_parse.py`.

**Findings being applied** (from the wkljohn/ds4-strix-halo-tp-odinlink comparison, 2026-09-29):
1. On 128 GB Strix Halo, decode bytes/token are dominated by dense weights, not routed experts; measured effective read BW ≈ **195.6 GiB/s per node**. With layer-split pair, the two halves stream **sequentially**, so the pair ceiling ≈ total_active_bytes ÷ one node's BW (no bandwidth doubling).
2. UMA trap: CPU reads of hipMalloc'd device memory are write-combined (~200 MB/s vs 10–20 GB/s for normal memory). Any host-side staging of activations/logits through device-memory reads is a cliff.
3. RDMA vs TCP was at parity on identical hardware because the wire was never the limiter → do not chase transport work before fixing staging/overhead.
4. Their speculative-decode verifier degraded to per-token single-row MoE calls; ours (`mul_mat_id`) batches by design, but r42 bench showed MTP gains canceling at verify — worth a probe, low priority.

**Hard rules (from ops memory):**
- Never bare-load-probe while an engine is resident (OOM-kill). Stop B's prod via the Studio UI before any pair run; the shim auto-respawns it afterward.
- All ssh snippets are run by the user in PowerShell 5: outer double quotes, inner single quotes.
- Diff/pull `~/Shared` copies before re-staging anything; the share is source of truth.

**Repo for code work**: `D:/User/Documents/Llama/llama.cpp` (fork, shallow clone — build arms happen on A via `~/strix/kit/llama-r37.bundle`, gate script `~/Shared/Strix-Kit/gate-r38.sh` requires prod STOPPED).

## Architecture / proposed approach

Phase M measures first: a roofline calculator over the real GGUF, a paired-benchmark harness (single-box and pair, same prompt/length twice, midpoint), and a targeted write-combining microbench plus a grep-level audit of every host↔device copy site on the decode path. Phase A is decision-gated: each apply-track (staging fix, engram prefetcher, MTP verify probe) only fires if its Phase-M number crosses a stated threshold, and code changes follow TDD against numerical-equivalence tests before any perf claim.

---

## Phase M — Measure

### Task M0: Preflight (no mutations to model/engine state beyond stop/start)

1. Confirm both boxes reachable and binaries present:
   ```bash
   ssh halo-a 'pgrep -x ggml-rpc-server; ls ~/strix/kit 2>/dev/null | head'
   ssh halo-b 'ls ~/strix/src-dsv41/build-dsv41/bin/ | grep -E "llama-(server|bench)|ggml-rpc"'
   ```
   Expected: process lines / file names, no `ssh: connect` timeouts. If `llama-bench` is missing on B's build dir, note it for M2b (build target step).
2. Verify model identical on both boxes (odinlink pitfall — same absolute path + hash):
   ```bash
   ssh halo-a 'sha256sum ~/Shared/Models/<DIO-GGUF> | cut -c1-16'
   ssh halo-b 'sha256sum ~/Shared/Models/<DIO-GGUF> | cut -c1-16'
   ```
   Expected: identical 16-hex prefixes. (`<DIO-GGUF>` = the exact filename recorded in `PIPELINE.md` §pair-load; substitute literally.)
3. Stop B's prod via Studio UI (`http://192.168.2.80:8888`) and confirm:
   ```bash
   ssh halo-b 'pgrep -x llama-server || echo STOPPED'
   ```
   Expected: `STOPPED`. (Guard is pgrep-based, not port-based.)

### Task M1: Roofline calculator — failing test first

Create `dsv41/roofline.py` that consumes GGUF K/V metadata + a tensor-size table and emits per-token decode bytes split by component, plus ceilings.

**RED**: create `dsv41/test_roofline.py`:
```python
from roofline import token_bytes, ceiling_tps

def test_synthetic():
    comp = {"dense": 3_000_000_000, "experts_topk": 2_000_000_000,
            "engram_rows": 500_000_000, "kv_read": 100_000_000}
    tb = token_bytes(comp)                      # sums components
    assert tb == 5_600_000_000
    # ceiling at exactly 195.6 GiB/s
    assert abs(ceiling_tps(tb, bw_gib_s=195.6) - 37.24) < 0.01

def test_pair_sequential_equals_single():
    # layer-split pair: bytes split across boxes but streamed sequentially,
    # so ceiling == total_bytes / one-node BW (assert identity, not a second formula)
    from roofline import pair_ceiling_tps
    assert pair_ceiling_tps(3_600_000_000, 2_000_000_000, bw_gib_s=195.6) == \
           ceiling_tps(5_600_000_000, bw_gib_s=195.6)
```
Run: `cd /d/User/Documents/Llama/dsv41 && python -m pytest test_roofline.py -x` → expect **ModuleNotFoundError: roofline**.

**GREEN**: implement `dsv41/roofline.py`:
```python
GIB = 2**30

def token_bytes(components: dict) -> int:
    return sum(components.values())

def ceiling_tps(total_token_bytes: int, bw_gib_s: float = 195.6) -> float:
    return (bw_gib_s * GIB) / total_token_bytes

def pair_ceiling_tps(bytes_a: int, bytes_b: int, bw_gib_s: float = 195.6) -> float:
    # layer-split halves stream sequentially -> one shared ceiling
    return ceiling_tps(bytes_a + bytes_b, bw_gib_s)
```
Re-run pytest → expect `2 passed`.

**Compute real numbers**: extend `roofline.py` with a `main()` that shells out (via ssh) to the existing parser pattern in `dsv41/gguf_head_parse.py` to enumerate tensors, then classifies:
- `dense`: all tensors NOT matching `blk.N.ffn_(gate|up|down)_exps` and not `blk.N.engram_embd` (plus MTP layer excluded — decode uses it only when spec-draft active; report separately).
- `experts_topk`: sum of one expert's per-tensor bytes × 6 active experts × 38 layers (expert tensors are stacked; divide the stacked `ffn_*_exps` tensor by `n_experts` from metadata `general.expert_count`).
- `engram_rows`: `engram_key_length × n_cols × row_bytes × heads_per_token` per layer — take exact shape math from `llama.cpp/src/models/deepseek41.cpp::build_inp_engram` (`n_cols = (engram_max_ngram_size - 1) * engram_n_head`; row width = `key_len`, Q8_0 block-quantized → use tensor nbytes / n_rows).
- `kv_read`: note as open question (SWA window 128 + HCA stream); emit as a separate line, excluded from the headline ceiling.

Command: `python roofline.py --gguf <DIO-GGUF-path-on-B> --remote halo-b`
Expected output shape (values will differ — that's fine; **format** must match):
```
component        bytes/token    %total
dense            ~2.xe9         ~4x%
experts_topk     ~3.xe9         ~5x%? 
engram_rows      ...
TOTAL            ...
ceiling @195.6GiB/s: NN.N t/s   (pair-sequential = same)
```
Commit: `git add dsv41/roofline.py dsv41/test_roofline.py && git commit -m "roofline: per-token decode byte model + ceilings for pair"` (run from the `dsv41` git root — if `dsv41/` is not its own repo, commit into `llama.cpp` docs scratch or keep untracked per user preference; ask once, then proceed).

### Task M2: Benchmark harness with fixed-prompt methodology

Create `dsv41/bench_pair.sh` (bash, runs from Windows git-bash, drives both boxes over ssh):
- Reads the canonical pair launch line from `PIPELINE.md` (grep for `SPLIT=` — expected ≥1 match) and mirrors it for `llama-bench` on B: single-box arm = ROCm-only with the model subset that fits 128 GB **or** skip single-box if full model can't fit (record `SKIPPED_FIT` honestly — do not fabricate a single-box number for a model that doesn't fit).
- Each arm runs **exactly two repetitions, same `-p 2048 -n 128` and same `-p 2048 -n 512`, same seed**, records both raw numbers plus midpoint to `dsv41/results/YYYY-MM-DD.jsonl`, one JSON object per line: `{arm, rep, pp_tps, tg_tps, ts, binary_rev, model_sha16}`.
- Verification (odinlink methodology): the two reps must agree within 8% or the run is marked `UNSTABLE` and repeated once — never averaged silently.

Expected first-run output: lines like
```
pp2048: ... tokens per second = 1xxx.xx   tg128: ... tokens per second = N.NN
arm=pair rep=1 pp_tps=... tg_tps=... -> results/....jsonl
```

### Task M3: Pair measurement run

With M0 preflight still valid (prod stopped on B), launch the RPC server on A and pair bench on B per `PIPELINE.md`. Expected: full DIO load completes (prior PASS criterion: pair load x2, 17.5 t/s reference from 09-22). Record into results JSONL. **This is a real run — no numbers are valid until the jsonl line exists.**

### Task M4: Overhead ratio + decision gate computation

Extend `roofline.py` with `--measured dsv41/results/<latest>.jsonl`: prints
```
pair tg measured: X.X t/s | roofline ceiling: Y.Y t/s | headroom factor: Y.Y/X.X = K.Kx
verdict: OVERHEAD-BOUND (K>=2) | BW-BOUND (K<1.5) | AMBIGUOUS (1.5<=K<2 -> rerun with -c 8192)
```
Commit after real numbers land.

### Task M5: Write-combining microbench on Strix Halo (the BIG-GATE trap, measured here)

Create `dsv41/wc_probe.cu` (copy-pasteable, builds on either box):
```cpp
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
int main() {
    const size_t N = 128ull << 20; // 128 MiB
    float *d; void *h; 
    hipMalloc(&d, N); cudaMallocHost(&h, N);
    hipMemset(d, 1, N);
    auto t0 = std::chrono::steady_clock::now();
    memcpy(h, d, N);                       // CPU READ of device mem (WC suspect)
    auto t1 = std::chrono::steady_clock::now();
    memcpy((char*)h + (N/2), (char*)d, N/2); // control: pinned src read
    auto t2 = std::chrono::steady_clock::now();
    printf("dev->host read: %.0f MB/s | host->dev write: see below\n",
           N / 1e6 / (std::chrono::duration<double>(t1-t0).count()));
    hipMemcpyAsync(d, h, N, hipMemcpyHostToDevice); hipDeviceSynchronize();
    auto t3 = std::chrono::steady_clock::now();
    printf("DMA host->dev: %.0f MB/s\n", N / 1e6 / (std::chrono::duration<double>(t3-t2).count()));
    return 0;
}
```
Build on A: `ssh halo-a 'cd ~/strix && /opt/rocm/bin/hipcc wc_probe.cu -o wc_probe && ./wc_probe'` (export `ROCM_PATH=/opt/rocm` first — known FindHIP pitfall). Expected: read number **< 2 GB/s** confirms WC regime; > 10 GB/s refutes it and kills apply-track A1's premise. Record both numbers + the exact command in `dsv41/results/wc-probe.md`.

### Task M6: Host↔device copy-site audit (read-only)

Enumerate every per-token host read of device memory on the decode path; expected hits (exact greps, run in `llama.cpp/`):
```bash
grep -n "ggml_backend_tensor_get" src/llama-sampler.cpp src/llama-context.cpp ggml/src/ggml-backend.cpp
grep -n "async_output\|llm_graph_result" src/llama-context.cpp | head -20
grep -n "buffer_read\|tensor_set\|memcpy" ggml/src/ggml-rpc/ggml-rpc.cpp | head -30
```
Write `dsv41/results/staging-audit.md`: table of copy site → size/token (hidden 4096×f32 = 16 KiB; logits row vocab×f32 — read vocab from GGUF metadata, don't guess) → WC-exposed? (yes if CPU reads device mem). No code changes in this task.

## Phase A — Apply (each track gated by a Phase-M number)

### Task A1 *(gated: M5 confirms WC regime AND M4 verdict is OVERHEAD-BOUND)* — pinned-buffer logits path
If the audit shows the sampler reading device memory per token (`ggml_backend_tensor_get` on logits with no async), implement copy into a `cudaMallocHost` pinned buffer via the existing async graph-result path in `src/llama-context.cpp` (search `async_output`; our fork builds on upstream's — if the flag exists, **first try enabling it** before writing code: YAGNI). TDD here is numerical, not unit: run `llama-cli -m <small Q2_K test model> -p "The capital of France is" --temp 0` before/after → expected identical completion text both runs; then re-run M2 pair bench → acceptance: tg improves ≥10% or the change is reverted (record the null result in `PIPELINE.md`). Commit message records the measured delta.

### Task A2 *(gated: engram_rows > 15% of total per-token bytes from M1)* — engram prefetcher spike
Spike only (throwaway, `/spike` style): in `src/models/deepseek41.cpp`, the graph input `inp->rows` is already a proper graph input (`build_inp_engram`). Prototype = host-side row-index computation for **token i+1** overlapped with compute of token i + `madvise(MADV_WILLNEED)` on the Q8_0 table's mmap pages covering next-token rows, behind env flag `ENGRAM_PREFETCH=1`. Acceptance: tg delta ≥ +5% at tg512 across 2 reps, and perplexity-neutral (`poetry run python scripts/... /perplexity` is too heavy — instead: greedy continuation hash equality on a fixed 3-prompt corpus vs baseline). If <5%, kill the track, record why, delete the spike.

### Task A3 *(gated: M4 OVERHEAD-BOUND and A1/A2 exhausted)* — RPC wire-bytes reduction
Measure what actually crosses A↔B per token with `ss -ti` byte counters around a tg512 run (odinlink-style instrumentation, not suspicion):
```bash
ssh halo-a "ss -ti dst <B-IP> | grep -o 'bytes_acked:[0-9]*'"   # before/after 512 tokens
```
Expected order of magnitude: ~16 KiB × 512 ≈ 8 MiB for hidden states + KV writes. If measured bytes ≫ that, the RPC layer is re-sending redundant data — fix in `ggml/src/ggml-rpc/ggml-rpc.cpp` with a failing integration test first (rpc test suite exists: `tests/test-backend-ops -o MUL_MAT_ID` style; add an rpc-device variant run).

### Explicitly NOT doing (YAGNI, revisit only if evidence changes)
- RDMA/transport work between the boxes (finding 3: wire is not the limiter — M3/M2 data will re-confirm cheaply).
- Porting odinlink's DP4A MoE kernels (our MMQ→WMMA path already out-prefills them per their own WHY-VLLM doc).
- Q8→F16 dequant caching à la odinlink — our fork already ships FP4/FP8 fast variants; a third cache tier needs its own measured case.

## Risks, tradeoffs, open questions

1. **Single-box baseline may not fit**: the DIO model exceeds 128 GB on one node; M2's single-box arm is pp-only or skipped — never compare pair tg against a fabricated single-node number.
2. **Residency collisions**: every run must start from prod-stopped (M0 step 3); a mid-run auto-respawn of B's prod OOM-kills the bench. Add `pgrep -x llama-server` assertion inside `bench_pair.sh` before launch.
3. **KV-read bytes excluded** from the M1 headline ceiling (SWA 128 + HCA stream sizing is nontrivial). If measured tg lands suspiciously close to ceiling, KV bytes were under-counted — revisit before declaring BW-BOUND.
4. **Shallow clone**: fork builds on A go through the bundle (`~/strix/kit/llama-r37.bundle`); any A1/A2 code change needs a bundle refresh step before gate-r38 can build it — budget one extra ops task per code track, prod stopped.
5. **Two-rep midpoint methodology** assumes thermal stability; both Strix boxes throttle under sustained pp. The 8% agreement rule catches it; if UNSTABLE persists, add cooldown between reps rather than more reps.
6. Open: exact `<DIO-GGUF>` filename and canonical launch line — resolved by reading `PIPELINE.md` in M0 (do not paraphrase flags).
7. Open: whether `async_output` already exists enabled/disabled in our fork's context params — M6 grep answers this before any A1 code is written.

## Verification summary (definition of done)

- [ ] `pytest dsv41/test_roofline.py` → 2 passed.
- [ ] `dsv41/results/*.jsonl` contains real pair pp/tg numbers with model sha + binary rev, reps within 8%.
- [ ] `roofline.py --measured` prints a headroom factor and verdict from those real numbers.
- [ ] `wc_probe` output recorded on at least one box with the exact command.
- [ ] `staging-audit.md` lists every per-token host↔device copy site.
- [ ] Each apply-track executed or explicitly killed with its gate number cited in `PIPELINE.md`.
