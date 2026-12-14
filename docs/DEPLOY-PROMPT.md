# Deploy prompt for the speed work

Paste everything below the line into the agent that will deploy on the compute server.

---

You are deploying a new build of project-maya to a live inference server. Work carefully: this is the only
production box, and a bad start wastes a long model load. Ask the owner before any step you cannot undo.

## The machine

- Compute server at 192.168.2.166, CachyOS (Arch-based). AMD EPYC 7532 (32C/64T, 8 CCDs), 256 GB DDR4 in NPS1.
- GPUs: RTX 3090 20 GiB (PCIE3) and RTX 3090 24 GiB (PCIE7), 32 GiB static BAR1 P2P. A Tesla V100 16 GB may be
  installed on a separate `nvdriver` split-RM driver stack. If it is not present or not working, skip every V100 step.
- Storage: Intel Optane P5801X (slot files), ADATA LEGEND 960, Exos HDDs.
- Live service: `project-maya.service` runs GLM-5.3-Flash Maya-M (116 GB) with `--gpus 1,0`, `--parallel 2`,
  `MAYA_GLM_P2P=1`, `MAYA_GLM_RAM_RESIDENT=1`.

## What changed

The fork `https://github.com/ZhymabekRoman/project-maya`, branch `main`, now holds an upstream sync to v1.2.16 plus a
set of speed changes. Read `docs/SPEED-WORK.md` in the repo first: it lists every change, its flag, and what to
expect. None of it has run on a GPU yet, so your job includes measuring it.

## Steps

1. **Inspect, change nothing.** Run `systemctl cat project-maya.service` and note `WorkingDirectory`, `ExecStart`, the
   `User`, every `Environment=` / `EnvironmentFile=`, and the config file it passes. Find the checkout it runs from
   (`git -C <dir> log -1 --oneline`, `git -C <dir> remote -v`) and the build directory. Note `nvidia-smi`, `nvcc
   --version` and the driver version. Save all of it to `~/maya-deploy-<date>/before.txt`.
2. **Keep a way back.** Record the current commit hash. Copy the current build directory to
   `<build>.bak-<date>` (or keep the old binaries) so a rollback is a `systemctl edit` away.
3. **Baseline bench** with the service stopped (ask the owner for a window first: this takes the service down):
   `sudo systemctl stop project-maya.service`, then from the checkout, with the service's own environment
   (`MAYA_GLM_P2P=1 MAYA_GLM_RAM_RESIDENT=1`), run `./maya.sh --config <the service config> --bench` twice and keep
   the prompt and decode tok/s. Also `MAYA_GLM_TIMING=1 MAYA_GLM_POOL_STATS=1 MAYA_GLM_LANE_PROF=1` once for a profile.
4. **Update and build.** `git fetch origin && git checkout main && git pull --ff-only`. Build with CUDA 12.x (not 13:
   it drops the V100's `sm_70`). Use the same CMake options the old build used, with
   `-DCMAKE_CUDA_ARCHITECTURES="86;70"`. Confirm `maya` and `maya-glm-helper` were built. If the build fails, stop,
   restart the old service, and report the error.
5. **Check the defaults came up.** Start once by hand with the service's settings and read the engine log for:
   `RAM arena ... mapped + registered on one node` (huge-page tier), the CCX-spread pinning lines, and
   `native experts: iq2_s rows ...` / `iq3_xxs rows ...` (fast CPU rows picked). If the box is not in NPS1 (`lscpu`
   shows more than one NUMA node), say so: the huge tier and CCX spread will not apply.
6. **Bench the new defaults** the same way as step 3 (twice). If decode is slower than baseline, A/B with
   `MAYA_GLM_CPU_V=0`, `MAYA_GLM_HUGE_TIER=0`, `MAYA_GLM_PIN_SPREAD=0` one at a time to find which one regressed.
7. **Opt-in flags, one at a time**, two `--bench` runs each, keep a flag only if it helps:
   - `MAYA_GLM_CPU_LEND=1` (same answers).
   - DFlash2 for two chats: only if the service already uses `--dflash <drafter>`. Add `MAYA_GLM_SPLIT_ROWS=2` and
     `MAYA_GLM_MULTI_MTP=4`, bench with two concurrent requests, and check the log line `glm dflash: N conversation
     contexts`. Compare a few greedy answers with the baseline.
   - `MAYA_GLM_DEFER_TAIL=6`: lossy. Follow `docs/GLM-DEFER-TAIL.md` for the KL check and keep it only if the KL is
     near the unset-vs-unset noise floor. If in doubt, leave it off and report the numbers.
   - `MAYA_GLM_PIN_HOT`: do not turn it on yet. Instead add
     `MAYA_GLM_USAGE=/var/lib/project-maya/glm-usage.txt` (create the directory, owned by the service user) so a day
     of usage is recorded. Pinning is decided later from that file (see `docs/SPEED-WORK.md`, section 8).
8. **V100 (only if installed and working on its own stack).** Write a wrapper such as `/opt/maya/v100-helper.sh` that
   sets the split-RM stack's `LD_LIBRARY_PATH` and `exec`s `<build>/maya-glm-helper "$@"`. Then try
   `MAYA_GLM_EXPERT_HELPER=link MAYA_GLM_HELPER_EXE=/opt/maya/v100-helper.sh MAYA_GLM_HELPER_DEVICE=<V100 index in
   that stack>` with the same `--gpus 1,0` split. Look for `glm helper link: CUDA<n>'s layers ...` lines. It must run
   in the same kernel, not a VM. Bench it. If it fails to start, drop these flags and report the log.
9. **Optane check.** `sudo lspci -vv` on the P5801X: report `LnkCap` and `LnkSta`. 8GT/s means the riser runs at Gen3.
10. **Apply.** Put the flags that helped into the service with `sudo systemctl edit project-maya.service` (a drop-in
    with `Environment=` lines), keeping `MAYA_GLM_P2P=1` and `MAYA_GLM_RAM_RESIDENT=1`. Make sure
    `TimeoutStartSec` is long enough for the model load. `sudo systemctl daemon-reload && sudo systemctl start
    project-maya.service`, then follow `journalctl -u project-maya.service -f` until it serves, and send one real
    chat request and one with two chats at once.
11. **Rollback** if the service does not come up or answers look wrong: check out the old commit (or point
    `ExecStart` at the backup build), remove the drop-in, `daemon-reload`, restart, and report.

## Report back

A short table: baseline vs new defaults vs each opt-in flag (prompt tok/s, decode tok/s, one chat and two chats), the
KL numbers if you tried `DEFER_TAIL`, the Optane link state, the final drop-in contents, and the commit now running.
Append the measured numbers to `docs/SPEED-WORK.md` only if the owner asks you to commit.
