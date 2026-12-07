# Rebase onto halo-box/strix-llama.cpp + Ship HIP FP4 MMQ Upstream — Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task. Tasks marked **[USER GATE]** must be *staged only* — the user launches heavy Halo builds/benches and approves any push/PR. Never run those yourself.

**Goal:** Move our llama.cpp work from the stale `LaurentZuijdwijk/llama.cpp` base onto the active `halo-box/strix-llama.cpp` master (which already contains all our Vulkan wins), re-validate the Flash Next crash against their qwen4exp fixes, and upstream our only remaining exclusive kernel work — the HIP/CUDA `Q4_0_ROCMFP4_FAST` MMQ path — as a measured PR.

**Architecture:** Our local tree (`perf/hip-fp4-mmq` @ `f1e981c67`) is strix/master's lineage + exactly 6 commits; a non-mutating `git merge-tree --write-tree HEAD strix/master` probe returned **0 conflicts**. We cherry-pick our 6 commits onto a fresh branch from `strix/master` in a *separate worktree* (never touching the current tree or its build dirs), smoke-build + correctness-gate on the 4090 desktop, then stage an off-device A/B and crash re-test for the Strix Halo (.80) via the existing share-driven `strix-kit` harness pattern.

**Tech stack:** git (worktrees, bundles), CMake/Ninja/MSVC + CUDA v13.3 (desktop smoke builds), HIP/ROCm on Omarchy .80 (user-run), llama.cpp `test-backend-ops` / `llama-bench`, bash harness scripts over SMB share `\\192.168.2.80\SharedFolder\Strix-Kit`.

---

## Verified facts this plan is built on (re-check before starting; all measured 2026-09-09)

| Fact | Evidence command | Result seen |
|---|---|---|
| Local repo `D:/User/Documents/Llama/llama.cpp`, remotes `origin`=LaurentZuijdwijk, `upstream`=ggml-org, `strix`=halo-box/strix-llama.cpp | `git remote -v` | as listed (`strix` added this session) |
| Working tree clean, on `perf/hip-fp4-mmq` @ `f1e981c67` | `git status --short; git log --oneline -1` | empty status |
| Our work = 6 commits / 27 files vs base `5e085d123` | `git diff --name-only 5e085d123..HEAD \| wc -l` | `27` |
| Cherry-pick onto their master will be conflict-free | `git merge-tree --write-tree HEAD strix/master \| grep -c "^CONFLICT"` | `0` |
| Their master already has our Vulkan knobs + MXFP4 whole-block MMVQ | `git grep -l GGML_VK_SHMEM_PAD strix/master -- ggml/src/ggml-vulkan` etc. | present (`DATA_A_MXFP4`, K_PER_ITER=32 comment) |
| Their master has qwen4exp fixes we lack | `git merge-base --is-ancestor bb10d0834 strix/master && echo YES` | `YES` (also `dd2c3d6fa`) — note `36b101543`/`0eadefebd` are **NOT** in their master (`NO`) |
| Their tree honors our shipped crash workaround | `git show strix/master:ggml/src/ggml-cuda/ggml-cuda.cu \| grep -n disable_graphs_env` | line 5416 `GGML_CUDA_DISABLE_GRAPHS` |
| Their README documents HIP batched-correctness bug, CI runs `HIP_LAUNCH_BLOCKING=1` | strix-llama.cpp README "ROCm and batched inference" | same bug family as our r1–r20 crash hunt |
| Unmerged upstream candidates on their remote: PR #37 (persistent view init after buffer-size splits), PR #18 merged ROCm prefill/decode opt, branch `rocm/mmq-q8-j128-rdna35` | GitHub API + `git ls-remote` | see Phase 3 |

## Hard rules for the implementer (from past incidents — violating these cost days)

1. **Never `git checkout <ref>` inside `D:/User/Documents/Llama/llama.cpp`** while build dirs reference it, and never assume which tree a Halo binary came from — always read `CMakeCache.txt` → `CMAKE_HOME_DIRECTORY` before trusting a binary's identity (r16 lesson: two rounds ran against the wrong branch).
2. All work happens in a **new worktree** `D:/User/Documents/Llama/llama-strix` (Phase 2). The current tree stays pinned at `f1e981c67` as fallback until Phase 8 signs off.
3. Halo (.80) is offline-only for us: no SSH, no interactive runs. Everything on-device = write script → copy to share → **user launches** → we read results back from `\\192.168.2.80\SharedFolder\Strix-Kit\results\`.
4. Harness script pitfalls (each burned us once): gate server readiness on `/health` body `"status":"ok"` (never curl exit code); write JSON payloads with `printf` to files and send `--data-binary @file`; in awk use `%d`-only format strings, JSON-escape `\n` as `\\n`; never append side-channel output to the live server's own log file; `ulimit -c 0` before serving; under `set -e` never write bare `kill -0 $SRV && ALIVE=1` (kills script on legit dead server — use if/fi); llama-bench prints `build:` **after** its results table (naive parsers mis-attribute arms).
5. Bench method is non-negotiable: discard first warmup run; palindrome arm order fork/mainline/mainline/fork; <2σ = noise; `-fa on`; ubatch 512. Their CONTRIBUTING demands device numbers against a baseline *you built yourself* — our existing palindrome data qualifies; re-runs must follow this too.
6. **License firewall:** `shisa-ai/hipEngine` is AGPL-3.0 and `warpfront/hipfire` Apache-2.0 — no code from either may be copied into this MIT tree, ever. They are benchmarking foils / design references only.

---

## Phase 1 — Safety snapshot & inventory (no risk)

### Task 1: Tag the current state

```bash
cd /d/User/Documents/Llama/llama.cpp
git tag -a pre-strix-rebase-20260909 f1e981c67 -m "last state on LaurentZuijdwijk base before strix rebase"
git tag -l 'pre-strix-rebase*'
```
Expected: `pre-strix-rebase-20260909` printed. (Tags are local; nothing pushed.)

### Task 2: Record which of our files are ours-only vs theirs-already

```bash
cd /d/User/Documents/Llama/llama.cpp
git diff --name-status HEAD strix/master > "$LOCALAPPDATA/Temp/strix-vs-ours.tsv"
grep -c '^D' "$LOCALAPPDATA/Temp/strix-vs-ours.tsv"   # ours-only files
```
Expected: `39`. Save this file's contents into `D:/User/Documents/Llama/bench-hip-fp4-mmq/rebase-inventory.md` with a header line stating the two SHAs. This is the checklist for Phase 4 (what must survive the rebase) — the 27-file list from `git diff --name-only 5e085d123..HEAD` is what we *carry*; ours-only extras like `bench/*.jsonl`, `PROGRESS.md`, `MERGE-NOTES.local.md`, `ROCMFPX-NOTES.md`, `gguf-py/gguf/scripts/gguf_split_ple_heads.py`, `gguf_extract_ple.py` are **local tooling, not upstreamed** (YAGNI; revisit PLE tools as a separate optional PR in Phase 7).

### Task 3: Fetch their other useful refs read-only

```bash
cd /d/User/Documents/Llama/llama.cpp
git fetch strix 'refs/pull/*/head:refs/remotes/strix/pr/*' rocm/mmq-q8-j128-rdna35 vulkan/rocmfpx-fix-mmvq-batch3-8 2>&1 | tail -2
git branch -r | grep -c 'strix/pr/'
```
Expected: a count ≥ 30 (their PR refs now local). If the fetch refspec errors on a closed-PR edge case, retry with just `refs/pull/37/head:refs/remotes/strix/pr/37` and note it — Phase 3 only hard-needs #37.

---

## Phase 2 — Rebase branch in an isolated worktree

### Task 4: Create the worktree

```bash
cd /d/User/Documents/Llama/llama.cpp
git worktree add ../llama-strix -b perf/hip-fp4-mmq-v2 strix/master
cd ../llama-strix && git log --oneline -3
```
Expected: HEAD at their latest master commit (`5f851647f` or newer if they merged since). Confirm `git -C . rev-parse --abbrev-ref HEAD` → `perf/hip-fp4-mmq-v2`.

### Task 5: Cherry-pick our 6 commits, dropping the already-upstream one

Order matters. The MXFP4 Vulkan commit is **already in their tree** — expect it to go empty:

```bash
cd /d/User/Documents/Llama/llama-strix
git cherry-pick 1eedf12d5 ; echo "EXIT=$?"
```
Expected: either `The previous cherry-pick is now empty, possibly due to conflict resolution` + exit 1, or an empty commit. If exit 1: `git cherry-pick --skip`. **Verify equivalence instead of blindly skipping** — run:

```bash
git show 1eedf12d5 -- ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl | grep '^+' | grep -v '^+++' | sed 's/^+//' > "$LOCALAPPDATA/Temp/ours-mmvq.txt"
git show HEAD:ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl | grep -nE 'DATA_A_MXFP4|K_PER_ITER is 32' | head
```
Expected: their file shows `#if defined(DATA_A_MXFP4)` and the `K_PER_ITER is 32` comment → skip confirmed safe. If any added line is genuinely missing from theirs, stop and flag (that means they took an older revision).

Then the real payload:

```bash
git cherry-pick e047f1327 1097c7f6a 2eba8c1fa f1e981c67
git log --oneline -5
```
Expected: 4 commits applied cleanly (merge-tree probe said 0 conflicts). `1097c7f6a` is the bench script `bench/run-mxfp4-ab.sh` — keep it, it's our harness. If any pick conflicts anyway (their master moved since the probe), resolve in favor of *their* surrounding code and re-apply only our added hunks; the FP4 hunks are all additive (`git diff 5e085d123..f1e981c67 -- <file>` shows exactly what we intended).

### Task 6: Re-attach local tooling files not in either history

`bench/run-mxfp4-ab.sh` came via cherry-pick; the rest of our bench harness + PLE tools live only on the old branch. Pull them without dragging its history:

```bash
cd /d/User/Documents/Llama/llama-strix
git checkout perf/hip-fp4-mmq -- bench/ docs/strix-halo-omarchy.md gguf-py/gguf/scripts/gguf_extract_ple.py gguf-py/gguf/scripts/gguf_split_ple_heads.py
git status --short | head -20
```
Expected: only `A` (added) lines for those paths. Commit:

```bash
git commit -m "bench+tools: local Strix Halo harness, PLE split tools, deployment doc (local-only, not for upstream)"
```
Note in the commit message that these stay out of the PR; Phase 7 builds the PR from a clean branch anyway.

### Task 7: Prove our payload survived the rebase

```bash
cd /d/User/Documents/Llama/llama-strix
git grep -il rocmfp4 -- ggml/src/ggml-cuda | wc -l
ls ggml/src/ggml-cuda/template-instances/mmq-instance-q4_0_rocmfp4_fast.cu
```
Expected: `20` (same count as old HEAD) and the instance file listed. If lower, a cherry-pick hunk was lost — diff against `git show f1e981c67:<file>` per file before continuing.

---

## Phase 3 — Overlap review BEFORE any more kernel work (read-only analysis)

### Task 8: Read their PR #37 and judge intersection with our crash mechanism

```bash
cd /d/User/Documents/Llama/llama.cpp
git log strix/pr/37 --oneline -5
git diff strix/master...strix/pr/37 --stat
```
Write the verdict into `D:/User/Documents/Llama/bench-hip-fp4-mmq/pr37-review.md`: does "persistent view initialization after buffer-size splits" address the stale-cbuf/`cont(view(rows))` copy we pinned in r13–r15 (garbage = recycled arena memory, crash fixed at ~2090 cached tokens)? Our mechanism: HIP graph capture baking cbuf addresses across chronic `gallocr` re-layouts; `GGML_SCHED_SANITIZE=1` saw no races; graphs-OFF fixes it. A "persistent view init" fix could plausibly cover the non-graph half. Include PR #37's diff hunks touching `ggml-backend.cpp`/`ggml-cuda.cu` verbatim in the note.

### Task 9: Diff their ROCm prefill/decode work against our MMQ branch

```bash
cd /d/User/Documents/Llama/llama.cpp
git log strix/master --oneline --grep="Optimize ROCM" -3        # PR #18 merge commit
git show <that-sha> --stat | head -40
git diff HEAD...strix/rocm/mmq-q8-j128-rdna35 -- ggml/src/ggml-cuda/mmq-load-tiles.cuh | head -80
```
Answer in `bench-hip-fp4-mmq/step2-overlap.md`: (a) does PR #18 touch `mmq-load-tiles.cuh` / MMQ tile configs where our FP4 loader lives? (b) does `rocm/mmq-q8-j128-rdna35` collide with our Q4_0_ROCMFP4_FAST tile choices? (c) is their fused activation-quantization for Q8_0/Q6_K decode orthogonal to us? Decision output: proceed with PR as-is / rebase our loader onto theirs / merge first. This task gates Phase 7 — do not skip just because it "looks fine".

### Task 10: Check their HIP correctness posture vs ours

```bash
cd /d/User/Documents/Llama/llama-strix
git grep -n "HIP_LAUNCH_BLOCKING" -- . | head
git log strix/master --oneline --grep="uma ring" -5   # PR #29 merge
```
Record in the same note: their CI serializes HIP launches (`HIP_LAUNCH_BLOCKING=1`) — meaning *their* batched-HIP correctness bug may mask or change our MMQ A/B numbers on Halo. Our shipped knob is `GGML_CUDA_DISABLE_GRAPHS=1` (present at their ggml-cuda.cu:5416). Open question for user (Phase 7 PR body must state which we ran with): test arm matrix = {graphs ON+blocking, graphs OFF, both}.

---

## Phase 4 — Desktop (4090) compile + correctness smoke, new tree

The desktop is a *compile/correctness* box only — never quote its perf. Recipe files already exist at `D:/User/Documents/Llama/build-desktop-cuda.cmd` and `build-desktop-cuda-mmq.cmd`; they hardcode the source dir, so clone them for the new worktree.

### Task 11: CUDA default build of the rebased tree

```bash
cd /d/User/Documents/Llama
sed 's#llama\.cpp#llama-strix#g; s#build-desktop-cuda#build-strix-cuda#' build-desktop-cuda.cmd > build-strix-cuda.cmd
cat build-strix-cuda.cmd   # eyeball: source dir = D:\User\Documents\Llama\llama-strix, build dir new
MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "build-strix-cuda.cmd" 2>&1 | tail -5
```
Expected: build completes; `ls build-strix-cuda/ggml/src/ggml-cuda/ | head` shows objects. Known pitfalls: `VULKAN_SDK` env only matters for the Vulkan preset (their CMakeLists now handles it themselves at lines 11-12); CUDA 13.3 DLLs must sit next to test binaries or you get `0xC0000135` (the .cmd already copies them — verify that line survived sed).

### Task 12: test-backend-ops correctness gate (default build)

```bash
cd /d/User/Documents/Llama/build-strix-cuda/bin   # path per .cmd; adjust if different
./test-backend-ops 2>&1 | tee "$LOCALAPPDATA/Temp/tbo-default.log" | tail -3
grep -c "^ok\|SUCC" "$LOCALAPPDATA/Temp/tbo-default.log"; grep -ci "FAIL" "$LOCALAPPDATA/Temp/tbo-default.log"
```
Expected baseline from the old tree: `310` pass-lines, **0 FAIL**. Any new FAIL on a rocmfp4/mul_mat op = rebase lost a hunk → bisect against Task 7's greps. (This is our TDD "test": correctness first, perf never.)

### Task 13: Forced-MMQ build + gate

```bash
cd /d/User/Documents/Llama
sed 's#llama\.cpp#llama-strix#g; s#GGML_CUDA_FORCE_MMQ=ON#GGML_CUDA_FORCE_MMQ=ON#' build-desktop-cuda-mmq.cmd > build-strix-cuda-mmq.cmd
grep -n FORCE_MMQ build-strix-cuda-mmq.cmd   # must show -DGGML_CUDA_FORCE_MMQ=ON (compile-time; env var does nothing)
MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "build-strix-cuda-mmq.cmd" 2>&1 | tail -5
cd ../build-strix-cuda-mmq/bin && ./test-backend-ops 2>&1 | tee "$LOCALAPPDATA/Temp/tbo-mmq.log" | tail -3
```
Expected baseline: `246 OK / 0 fail` vs CPU ref (the forced-MMQ subset). Remember brace-balance pitfall if any conflict resolution touched `mmq-load-tiles.cuh` (file has pre-existing +2 brace skew from comment braces — check per-function balance, not whole-file).

### Task 14: Commit fixes if Tasks 11–13 surfaced anything

```bash
cd /d/User/Documents/Llama/llama-strix
git status --short   # only if build broke and you fixed e.g. a lost include
git diff             # review; fix must be minimal, same intent as old tree
git add -A && git commit -m "cuda: restore <exact thing> lost in rebase onto strix master"
```
Expected when nothing broke: clean status, no commit. Do not "improve" anything else — YAGNI.

---

## Phase 5 — Flash Next crash re-test against their master **[USER GATE for the on-device run]**

Their master carries `bb10d0834` (qwen4exp ngram-on-disk crash fix) + `dd2c3d6fa` (MTP draft head) + PR #29 UMA-ring merge — variables our r1–r20 matrix never had. The question: does the ~20K-prefill `get_rows_q` OOB still reproduce on their tree?

### Task 15: Build a git bundle of the rebased branch

```bash
cd /d/User/Documents/Llama/llama-strix
git bundle create ../strix-kit/llama-rebase.bundle --branch perf/hip-fp4-mmq-v2
git bundle verify ../strix-kit/llama-rebase.bundle | tail -2
sha256sum ../strix-kit/llama-rebase.bundle
```
Expected: `The bundle contains this ref: refs/heads/perf/hip-fp4-mmq-v2`. Record the sha256 in the harness header (Task 16) — binary/tree identity is how r16 got burned.

### Task 16: Stage `r21-rebase-gate.sh` on the share

Base it on the proven `strix-kit/spec-abrt-r20.sh` (single-arm graphs-OFF gate that passed 3/3 needles). Copy, then change exactly: clone source from `/tmp/llama-rebase-src` unpacked from the bundle; build HIP `gfx1151`; keep `ulimit -c 0`; keep the short-context needle **self-test arm first** (aborts the whole arm if the probe itself can't recall — r20 lesson: enable_thinking=false via per-request `chat_template_kwargs`, mt=64, capture `finish_reason`); tee verdicts to a *separate* file, never the server log.

```bash
cp /d/User/Documents/Llama/strix-kit/spec-abrt-r20.sh /d/User/Documents/Llama/strix-kit/spec-abrt-r21-rebase.sh
# edit: BUNDLE=/tmp/llama-rebase.bundle; SRC=/tmp/llama-rebase-src; results prefix r21-
bash -n /d/User/Documents/Llama/strix-kit/spec-abrt-r21-rebase.sh && echo SYNTAX_OK
unix2dos -h 2>/dev/null; file /d/User/Documents/Llama/strix-kit/spec-abrt-r21-rebase.sh   # expect "ASCII text" — NO CRLF
cp /d/User/Documents/Llama/strix-kit/llama-rebase.bundle '/192.168.2.80/SharedFolder/Strix-Kit/'
cp /d/User/Documents/Llama/strix-kit/spec-abrt-r21-rebase.sh '/192.168.2.80/SharedFolder/Strix-Kit/'
```
Expected: `SYNTAX_OK`, LF-only, both files visible on the share. **STOP — ask user to launch** (model load ≈4 min × arms; ~25 min total).

### Task 17: Read r21 results back and branch the decision

Results land in `//192.168.2.80/SharedFolder/Strix-Kit/results/r21-*`. Parse with explicit grep, not vibes:

```bash
grep -E "RECALLED|LOST|peg-native|GGML_ASSERT|i01=" '/192.168.2.80/SharedFolder/Strix-Kit/results/r21-A.log' | head
```
Decision table (write outcome to `bench-hip-fp4-mmq/r21-verdict.md`):

| r21 outcome | Meaning | Next |
|---|---|---|
| No crash, needles 3/3 RECALLED, peg-native=0 | their qwen4exp/ring work fixed our bug | drop `GGML_CUDA_DISABLE_GRAPHS` from shim after a second confirmation run; open upstream report that #27780 repro no longer fires; Phase 6 arm B proves graphs-ON safe |
| Crashes identically with graphs ON, passes graphs OFF | bug persists on current master | keep workaround; file/strengthen upstream report with r13–r15 forensics + their tree SHA |
| Crashes even graphs OFF | new regression vs our old tree | bisect: bundle old `f1e981c67` as control arm (r22), diff behavior — do not proceed to Phase 6/7 until explained |

---

## Phase 6 — Halo perf A/B of the rebased MMQ path **[USER GATE]**

### Task 18: Stage the palindrome A/B for the new tree

Reuse `strix-kit/hip-fp4-mmq-ab.sh` mechanics (it compared base vs mmq on the old lineage). New arms: **base = strix/master alone** (built from the same bundle minus our 4 commits — tag it first: in llama-strix, `git tag strix-base-only strix/master` and add that ref to a second bundle), **fork = perf/hip-fp4-mmq-v2**. Cells: kernel n=512 row + `llama-bench -pp 512 -n 0` / `-pp 2048`, palindrome x2, warmup discarded, `-fa on`, ub 512. Parse arms via the `build:` line *after* each table (parser bug we've already paid for once).

Expected prior numbers for sanity band only (old tree, same hardware): pp512 +3.9%, pp2048 +4.0%, kernel n=512 5480→3683 µs (+48.8%), clean split max(base) < min(fork). If new numbers land far outside (say ±3σ of those), suspect arm mis-attribution before believing a perf change.

### Task 19: Decision — serve binary swap prep

If A/B holds: stage (do not run) an updated `serve-prod.sh` on the share pointing at the new build dir, keeping `export GGML_CUDA_DISABLE_GRAPHS=1` **unless** r21 cleared graphs-ON. Diff before staging:

```bash
diff <(grep -n "GGML_CUDA_DISABLE_GRAPHS\|BUILD_DIR\|exec" '/192.168.2.80/SharedFolder/Strix-Kit/serve-prod.sh') \
     <(grep -n "GGML_CUDA_DISABLE_GRAPHS\|BUILD_DIR\|exec" /d/User/Documents/Llama/strix-kit/serve-prod.sh)
```

---

## Phase 7 — Upstream PR of the HIP FP4 MMQ path **[USER GATE for submission]**

### Task 20: Read their rules first, verbatim

Fetch `CONTRIBUTING.md` → "Benchmarking requirements" and `AGENTS.md` from strix-llama.cpp. The PR must carry: device numbers (gfx1151), baseline built by us on the same device (Phase 6 gives exactly this), correctness evidence (`test-backend-ops` HIP 0-fail — we have desktop CUDA gates; Halo-side correctness arm comes from the ab script's gate). Their repo *allows* agent PRs but enforces these gates — a PR without device numbers will be closed.

### Task 21: Build the clean PR branch (no local tooling)

```bash
cd /d/User/Documents/Llama/llama-strix
git checkout -b feat/hip-fp4-mmq strix/master
git cherry-pick e047f1327 2eba8c1fa f1e981c67   # dispatch + MMQ + brace fix; NO bench/, NO docs/strix-halo-omarchy.md, NO README churn
git diff strix/master --stat | tail -3
```
Expected: only `ggml/src/ggml-cuda/*` + `CMakePresets.json`-adjacent files (check: any file under `bench/`, `docs/strix-halo-*`, or local notes in this stat = remove it from the branch). Squash decision: keep 2 logical commits — "cuda: ROCmFP4 dispatch for HIP" and "cuda: MMQ tile path for Q4_0_ROCMFP4_FAST".

### Task 22: Draft PR body with our measured evidence (file, not posted)

Write `bench-hip-fp4-mmq/pr-body.md`: what/why (loads the published Strix Halo ROCmFP4 GGUFs on HIP; dequant+hipBLAS was the bottleneck), files touched, correctness (desktop CUDA: 310/0 default + 246/0 forced-MMQ vs CPU ref; Halo HIP: 0 FAIL from ab gate), perf table (pp512/pp2048/kernel n=512 with palindrome methodology stated), the deliberate non-Blackwell config choice (falls through to Ampere like NVFP4-generic — copy the rationale from commit message `2eba8c1fa`), deferred dual-scale `Q4_0_ROCMFP4` note, and environment (ROCm version, Mesa if relevant, `HIP_LAUNCH_BLOCKING`/graphs posture per Task 10).

### Task 23: Submit — user action

Present `pr-body.md` + branch name to the user; they choose account and push (`git push <their-fork> feat/hip-fp4-mmq`) or authorize us. Do not push autonomously under any reading of this plan.

---

## Phase 8 — Cutover & hygiene

### Task 24: After user confirms r21 + A/B good: production swap checklist (staged, user-executed)

Written to `strix-kit/cutover-checklist.md`: rebuild HIP binary from `perf/hip-fp4-mmq-v2` on .80 → point `serve-prod.sh`/shim at it (with graphs flag posture per r21) → restart units → one 20K needle probe through :8080 → Studio shim reinstall. Same steps the 2026-09-09 shim install followed.

### Task 25: Update the `strix-halo-llama-cpp` skill

Replace the "Repo map" lineage note with final outcomes: new working tree path, r21 verdict, PR number/link if opened, and retire superseded leads (`36b101543` — re-check whether it landed in their master by then: `git merge-base --is-ancestor 36b101543 strix/master`).

---

## Definition of done

- [ ] `llama-strix/perf/hip-fp4-mmq-v2` builds clean on desktop; test-backend-ops 310/0 and forced-MMQ 246/0.
- [ ] r21 verdict recorded with one of the three branches acted on (workaround kept, dropped after double-confirm, or bisected).
- [ ] Phase 6 palindrome data archived locally + on share; win ≥ prior +3.9/+4.0 pp holds or regression explained.
- [ ] PR branch contains zero local-tooling files; PR body has device numbers against a self-built baseline per their CONTRIBUTING.
- [ ] Skill updated; old tree untouched at tag `pre-strix-rebase-20260909`.

## Risks, tradeoffs, open questions

1. **Their master is moving daily** (pushed 2026-09-09T08:57Z). Re-fetch + re-run Task 5's probe right before cherry-picking; a mid-plan merge could introduce the conflicts the probe didn't see.
2. **`HIP_LAUNCH_BLOCKING` in their CI vs our graphs-OFF posture** — perf deltas measured under different correctness workarounds are not comparable; Phase 6 arms must state the env posture, and ideally run both (cost: doubles user-gated time).
3. **PR #18 (`Optimize ROCM Prefill and Decode`) may already overlap our +49% kernel win** — if Task 9 shows they restructured `mmq-load-tiles.cuh`, our loader must be rebased onto their structure, not just git-merged (semantic conflict without textual conflict). Phase 3 gates Phase 7 for exactly this.
4. **r21 could regress** (their tree + our dispatch patch = combination never tested on device). Mitigated by keeping the old tagged tree + old serve binary untouched until cutover.
5. **Open questions for the user:** (a) which GitHub account submits the PR; (b) keep `origin`=LaurentZuijdwijk as a zombie remote or remove it; (c) now that their master has fixed `--ngram-on-disk` (`bb10d0834`), do we retire our PLE-split tooling (`gguf_split_ple_heads.py`) in favor of upstream ngram-on-disk — likely yes, but that changes the 21 GB CPU-buffer picture in serve configs; (d) ship posture preference: graphs-OFF everywhere (safe, ~free per r19/r20) vs graphs-ON if r21 clears it.
6. **Out of scope (YAGNI):** DualView/PromptForge ideas from ciru-ai, hipfire's Redline, hipEngine anything-but-benchmarks (AGPL firewall), upstreaming the bench harness itself.
