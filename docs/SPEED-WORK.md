# Speed work on this fork (December 2026)

This page records every speed change merged into this fork's `main` on 2026-12-14, what each one does, how it was
built, which flag turns it on, what to expect and what is still unmeasured. It is written for the live rig:

- **Box:** ASRock Rack ROMED8-2T, AMD EPYC 7532 (32 cores, 8 CCDs, 16 CCXs), 256 GB DDR4-2666 in **NPS1**, CachyOS.
- **GPUs:** RTX 3090 (20 GiB, PCIE3) + RTX 3090 (24 GiB, PCIE7), both with 32 GiB static BAR1 for P2P. A Tesla V100
  16 GB (SXM2 on a PCIe adapter) is planned on a separate `nvdriver` split-RM stack.
- **Storage:** Intel Optane P5801X (slots), ADATA LEGEND 960, Exos HDDs.
- **Service:** `project-maya.service`, GLM-5.3-Flash 321B **Maya-M** (116 GB), `--gpus 1,0`, `--parallel 2`,
  `MAYA_GLM_P2P=1`, `MAYA_GLM_RAM_RESIDENT=1`.

> **Nothing here has run on a GPU yet.** Every change was compiled with CUDA 12.0 for `sm_86;sm_70` and its CPU-side
> tests pass, but no speed number below was measured on the 3090s. Bench before and after, and keep the old build
> around until the numbers are in.

## How it was done

The work was split into independent branches, each built and unit-tested in a cloud container without a GPU, then
stacked and merged:

| Order | Branch | What it brought |
| --- | --- | --- |
| 1 | `claude/project-thread-1122kw` | Upstream sync to v1.2.16 (main was 564+ commits behind), plus this fork's two GLM commits (`9d31a30` peer copies for pipelined prefill hops, `fix/glm-image-slot-hashing` = PR 1) |
| 2 | `claude/project-thread-ixynbj` | Overlapped slot save/load |
| 3 | `claude/project-thread-v7rx8x` | CPU-lane pool lending + overlapped prefix-cache loads (on 1 + 2) |
| 4 | `claude/project-thread-j952hq` | Fast IQ2_XXS / IQ2_S / IQ3_XXS CPU rows + EPYC tuning (huge pages, CCX spread, Zen 2 row4) |
| 5 | `claude/project-thread-8arnyf` | Tail deferral of light CPU experts (PR 2) |
| 6 | `claude/project-thread-mi1kpq` | Hot-expert pinning |
| 7 | `claude/project-thread-oyh8ya` | DFlash2 for several conversations + V100 linked expert helper |

All seven merged without textual conflicts. The only fix-up needed was `tools/intel_src_pass.py`, whose table names
source lines by number for the Intel (SYCL) port: two lines moved (`glm_fast_path.cu` stream-fetch default
6614 -> 6656, `glm_prefill.cu` prompt CPU-lane default 3086 -> 3087). Checks run on the combined tree:

- `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;70"` with CUDA 12.0: `maya`, `maya-glm-helper`,
  `maya_glm_v100` and the touched tests build.
- CPU tests: `glm_cpu_lend_test`, `glm_defer_tail_test`, `glm_memory_test`, `glm_lane_row4_test`,
  `glm_prompt_cache_test`, `glm_tier_engine_test`, `glm_dflash_test`.
- Python: `tools/test_intel_src_pass.py`, `tools/test_glm_tier_replay.py`.

## The changes

Flags in **bold** are on by default after this merge. The rest are opt-in: unset means the old behaviour.

### 1. Upstream sync (v1.2.16)

Brings 564+ upstream commits of speed and fixes. Your own two commits sit on top. Upstream's `MAYA_GLM_TRUNK_KEEP_MAP`
measured about +23% on Maya-M upstream with a small KL cost (around 0.017-0.018); see `docs/SETTINGS.md`.

### 2. Image slot hashing (PR 1)

The image-prefix hash is computed once per request instead of on every slot lookup. `MAYA_SLOT_TRACE` logs slot
evictions and prefix misses. Same answers, fewer CPU cycles per request with images.

### 3. Overlapped slot save/load

- **Always on.** Slot save/load used one 64 MiB bounce buffer and a blocking `cudaMemcpy` per chunk, then the file
  I/O, one after the other. Now a pinned ring of 4 x 16 MiB buffers queues `cudaMemcpyAsync` on each split half's
  stream, so GPU copies run while the previous chunk is written or read. File format unchanged. Falls back to the old
  path if the pinned ring cannot be allocated.
- `MAYA_GLM_SLOT_TIMING=1` prints total time, time waiting on copies, and read/write time.
- **Expect:** conversation switches bound by the Optane, not by the copies.
- **Optane link check:** `sudo lspci -vv -s <optane bus id> | grep -E "LnkCap|LnkSta"`. `LnkSta: Speed 16GT/s, Width
  x4` is Gen4. `8GT/s` means the riser runs at Gen3; moving the drive to OCuLink could roughly double slot speed.

### 4. CPU pool lending and prefix-cache loads

- `MAYA_GLM_CPU_LEND=1` (off by default): on a two-GPU split, each GPU's CPU-lane pool lends its idle, still-spinning
  workers to the other GPU's batch. A decode runs the parts one after the other, so the busy part's experts get about
  all 32 cores instead of 16. `=2` also lends across NUMA nodes. Workers already asleep are not woken.
- **Expect:** roughly +10-20% decode with one chat. With `--parallel 2` and both chats busy, close to nothing.
- Prefix-cache loads use the same pinned ring. GLM-5.3-Flash does not use the prefix cache, so this does not help Maya-M.

### 5. Fast CPU rows for IQ2_XXS / IQ2_S / IQ3_XXS

- **`MAYA_GLM_CPU_V` = timed (default).** Maya-M's gate/up (IQ2_S) and down (IQ3_XXS) on the CPU lane now go through
  the second-generation rows DeepSeek's lane already used. At start each form is checked bit for bit against
  ggml-cpu's dot, timed, and kept where 5% faster. Answers do not change.
- Xeon AVX2, one thread, 64 rows of 4096: IQ2_S 1 token 151 -> 114 us, IQ3_XXS 206 -> 132 us.
- `MAYA_GLM_CPU_V=0` = old rows (for A/B), `=1` = widest passing form, untimed.
- **Expect:** about +10-18% decode on the EPYC.

### 6. EPYC tuning (one NUMA node)

- **`MAYA_GLM_HUGE_TIER` (on, Linux, one NUMA node):** the RAM tier is mapped with transparent huge pages and
  `cudaHostRegister`ed, instead of `cudaHostAlloc`'s 4 KB pages that the lane reads 6-8% slower. Log line:
  `RAM arena ... mapped + registered on one node`. `0` = as before.
- **`MAYA_GLM_DROP_CACHE`** now also runs on one node when the huge tier is used, so a cached GGUF does not hold the
  free 2 MB blocks.
- **`MAYA_GLM_PIN_SPREAD` (on with 4+ L3 domains on one node):** each GPU's pool takes one core of every CCX in turn
  (EPYC 7532: one core of each of 16 CCXs per part) instead of whole CCDs. `0` = old placement. A similar spread gave
  +9.8% for DS4's lane on an EPYC 7452.
- **`MAYA_GLM_LANE_ROW4`** defaults to auto (timed) on Zen 2 too.
- SMT siblings are still left free. This merge does not change that.
- **NPS4 caveat:** all of the above assumes NPS1 (one NUMA node). In NPS4 the box has 4 nodes: the huge tier and the
  CCX spread do not apply, the 2+ node path takes over (pools pinned per node, interleaved tier, cache dropped), and
  `MAYA_GLM_CPU_LEND=1` will not lend between pools on different nodes (use `=2`). Stay on NPS1 unless you bench NPS4.

### 7. Tail deferral (PR 2, lossy)

- `MAYA_GLM_DEFER_TAIL=<n>` (1-7, off by default) and `MAYA_GLM_DEFER_TAIL_FROM=<layer>`: of a MoE layer's CPU-lane
  experts, those ranked `n` or later by routing weight are added one layer late, after the next layer's mixer, so the
  GPU runs the next attention while the CPU finishes them. KTransformers-style, light experts only. Decode graphs stay on.
- Only the one-chat decode. `--parallel` row steps, verify windows, the expert helper, TP and EXL3 keep the plain wait.
- **This changes the answers.** Measure KL first. The full bench and KL recipe is in
  [GLM-DEFER-TAIL.md](GLM-DEFER-TAIL.md). Accept a setting only if its KL is near the unset-vs-unset noise floor and
  well under `TRUNK_KEEP_MAP`'s ~0.017.
- **Expect:** +5-15% on one chat if the KL is acceptable. Try `6`, then `4` with `_FROM=12`.

### 8. Hot-expert pinning

- `MAYA_GLM_PIN_HOT=x` (off by default): at start, the first share (`x < 1`) or count (`x >= 1`) of each layer's
  warmed VRAM experts is pinned, so spare refills, background moves and a long prompt's lending never push them out.
  At least max(4, 10%) stay unpinned. Log: `pinned N hot experts in VRAM over L layers`.
- Pin from your own traffic. Record a day first with `MAYA_GLM_USAGE=/var/lib/project-maya/glm-usage.txt`, then
  replay offline with `tools/glm_tier_replay.py ... --policy evict:lfu --policy evict:lfu,pin:0.5`.
- **Expect:** a few percent at most on steady chat, more right after long prompts or the second `--parallel` chat. If
  the replay shows no gain, leave it off.

Bench recipe:

```sh
# 1. a day of normal use with
MAYA_GLM_USAGE=/var/lib/project-maya/glm-usage.txt
MAYA_GLM_ROUTE_LOG=/tmp/maya-routes          # optional, remove after the day
# 2. offline (slots per layer from the "expert pool ..., N-N slots/layer" log line)
python3 tools/glm_tier_replay.py /tmp/maya-routes /var/lib/project-maya/glm-usage.txt <split> <slots0> <slots1> \
    --policy evict:lfu --policy evict:lfu,pin:0.3 --policy evict:lfu,pin:0.5 --policy evict:lfu,pin:0.7
# 3. A/B on the same tokens
MAYA_GLM_USAGE=... ./maya.sh --bench --spec-follow-save /tmp/follow.txt
MAYA_GLM_USAGE=... MAYA_GLM_PIN_HOT=0.5 ./maya.sh --bench --spec-follow /tmp/follow.txt
```

### 9. DFlash2 for two chats at once

- With `--dflash <drafter GGUF>`, `MAYA_GLM_SPLIT_ROWS=2` and `MAYA_GLM_MULTI_MTP=4`, each running conversation gets
  its own DFlash2 drafter context and drafts its own verify window in the batched step. Before, DFlash2 stopped
  drafting whenever two chats ran at once. A chat running alone keeps the normal DFlash2 decode.
- Costs about one drafter K/V ring of VRAM plus pinned staging per conversation (log: `glm dflash: N conversation
  contexts`). Selector knobs: `MAYA_GLM_DFLASH_MIN` (1), `MAYA_GLM_DFLASH_CUM` (0.9), `MAYA_GLM_MULTI_DFLASH_PMIN` (0).
- **Expect:** higher total throughput with two chats; per-chat speed alone changes less. Compare greedy answers on
  your own prompts before relying on exactness.

### 10. V100 as a linked expert helper (for when the V100 is in)

- `MAYA_GLM_EXPERT_HELPER=link` now works beside a layer split: each 3090 part starts its own `maya-glm-helper` on the
  helper card, over its own layers, and the card's free VRAM is shared out between the parts' MoE layers (log:
  `glm helper link: CUDA<n>'s layers ...`). The CUDA build now builds `maya-glm-helper`.
- The V100 runs under its own driver stack. `MAYA_GLM_HELPER_EXE` may be a wrapper script that sets that stack's
  libraries and then execs `maya-glm-helper`; the shared-memory fds stay open across it. `MAYA_GLM_HELPER_DEVICE` is
  the V100's index in that stack (default 0).
- Requirements: same Linux kernel as the main engine (another process or a container, not a VM). Volta needs a driver
  from the 580 series or older and a CUDA 12.x build (CUDA 13 drops `sm_70`). Build with
  `-DCMAKE_CUDA_ARCHITECTURES="86;70"`.
- Keep the 3090 split as it is (`--gpus 1,0`, `MAYA_GLM_SPLIT=auto`).
- **Expect:** the V100 holds about 14 GB more experts, taking that work off the CPU: roughly +20-40% decode.

Example wrapper (`/opt/maya/v100-helper.sh`, adapt the library path to your split-RM stack):

```sh
#!/bin/sh
export LD_LIBRARY_PATH=/opt/nvdriver-580/lib:$LD_LIBRARY_PATH
exec /path/to/maya/build/maya-glm-helper "$@"
```

## What to turn on

Already on after the merge, no action: overlapped slots, image hashing, fast CPU rows, huge-page tier, CCX spread,
row4 auto.

Try, one at a time, with `--bench` before and after:

| Step | Flags | Risk |
| --- | --- | --- |
| 1 | `MAYA_GLM_CPU_LEND=1` | none (same answers) |
| 2 | `--dflash <drafter>` + `MAYA_GLM_SPLIT_ROWS=2` + `MAYA_GLM_MULTI_MTP=4` | VRAM per chat; check greedy answers |
| 3 | `MAYA_GLM_USAGE=/var/lib/project-maya/glm-usage.txt` for a day, then `MAYA_GLM_PIN_HOT=0.5` | none (placement only) |
| 4 | `MAYA_GLM_TRUNK_KEEP_MAP` (see SETTINGS.md) | small KL cost |
| 5 | `MAYA_GLM_DEFER_TAIL=6` | **lossy**: KL first |
| 6 | V100: `MAYA_GLM_EXPERT_HELPER=link`, `MAYA_GLM_HELPER_EXE=/opt/maya/v100-helper.sh`, `MAYA_GLM_HELPER_DEVICE=0` | experimental |

A/B switches to undo the defaults if something regresses: `MAYA_GLM_CPU_V=0`, `MAYA_GLM_HUGE_TIER=0`,
`MAYA_GLM_PIN_SPREAD=0`.

Profile run that shows where a token's time goes:

```sh
MAYA_GLM_TIMING=1 MAYA_GLM_POOL_STATS=1 MAYA_GLM_LANE_PROF=1 ./maya.sh --config maya-<model>.json --bench
```

## Expected total

Estimated from a cost model, not measured: one chat from about 45-55 tok/s to roughly 70-85 tok/s without the V100.
The gains overlap, so do not multiply them. Record your own numbers in this file once you have them.

Deploying: see [DEPLOY-PROMPT.md](DEPLOY-PROMPT.md).
