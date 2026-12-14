# GLM tail deferral (`MAYA_GLM_DEFER_TAIL`) - bench and quality recipe

Opt-in, lossy, off by default. See the `MAYA_GLM_DEFER_TAIL` row in [SETTINGS.md](SETTINGS.md) for what it does.

## What it changes

In a decode that waits on the CPU lane, each MoE layer's CPU-lane experts are split by routing weight. The heavy
ones (weight rank `< n` among the route's 8) are waited for as before. The light ones (rank `>= n`) are computed by the
CPU right after and added to the residual streams after the **next** layer's mixer, so the GPU starts the next
layer's attention without waiting for them. This is KTransformers' "expert deferral", restricted to the light experts.
`MAYA_GLM_DEFER_CPU` (already in the tree) defers *all* of a layer's CPU experts and turns the decode graphs off. It
measured a KL of 0.034-0.12 to the unset run. Tail deferral defers less, so expect a lower KL and a smaller gain, with
the graphs kept on.

- Unset: nothing changes. The route writes `defer_from = 0`, `fast_layers` launches nothing new, and the CPU lane
  answers as before.
- Set, but a route defers nothing (every CPU expert is heavy): the CPU lane makes the same call as without it, with
  the same bits. The deferred answer is published empty and the device adds nothing.
- Where it applies: the lone-token decode (one conversation; the two-GPU drafting decode's head and tail halves both
  go through it). `--parallel` row steps (two conversations at once), verify windows, `MAYA_GLM_SPEC_CANCEL`, the
  expert helper, tensor parallel and EXL3 layers keep the plain wait.

## Speed (the live split: both RTX 3090s, Maya-M)

Stop the service first so the CPU and GPUs are idle. Use the same settings as the service (`--gpus 1,0`,
`MAYA_GLM_P2P=1`, `MAYA_GLM_RAM_RESIDENT=1`). Run each setting twice and keep both numbers:

```sh
sudo systemctl stop project-maya.service
export MAYA_GLM_P2P=1 MAYA_GLM_RAM_RESIDENT=1
for v in "" 7 6 5 4; do
  for run in 1 2; do
    echo "== MAYA_GLM_DEFER_TAIL=${v:-unset} run $run"
    MAYA_GLM_DEFER_TAIL=$v ./maya.sh --config maya-<model>.json --bench 2>&1 | grep -E "decode|glm defer tail"
  done
done
# the same with the early layers left alone (GLM-5.3 notices a missing expert most there)
MAYA_GLM_DEFER_TAIL=4 MAYA_GLM_DEFER_TAIL_FROM=12 ./maya.sh --config maya-<model>.json --bench
# reference: the existing all-experts deferral on every part
MAYA_GLM_DEFER_CPU=2 ./maya.sh --config maya-<model>.json --bench
```

(An empty `MAYA_GLM_DEFER_TAIL=` reads as 0, which is off.) At the end, the engine log says how much was deferred:
`glm defer tail: CUDA<n> <routes> routes, <d> of their <e> CPU-lane experts (<p>%) added one layer late`. If that
line is missing, the decode never took the path, for example because every expert sat in VRAM.

`MAYA_GLM_PROF=1` adds a `moe_defer_wait` mark per layer. If it is large, the CPU did not finish the light experts
within the next layer's attention, and a smaller tail (a larger `n`) will be faster.

## Quality (KL to the unset run)

`MAYA_GLM_SCORE` reads a fixed text token by token through the decode path (the CPU lane included), and
`MAYA_GLM_SCORE_REF` reports KL(ref || this). Use ~1000 tokens of held-out text (code and prose), tokenized once:

```sh
B=./build/maya   # (or the installed engine)
P=<the Maya-M pack dir>
export MAYA_GLM_DEVS=1,0 MAYA_GLM_P2P=1 MAYA_GLM_RAM_RESIDENT=1   # the service's GPUs and settings
COMMON="--glm-pack $P --tokens-file heldout.txt"
# reference: unset, twice (the second gives the run-to-run noise floor)
MAYA_GLM_SCORE=64 MAYA_GLM_SCORE_DUMP=ref.f32 $B $COMMON
MAYA_GLM_SCORE=64 MAYA_GLM_SCORE_REF=ref.f32 $B $COMMON            # unset vs unset
for v in 7 6 5 4; do
  MAYA_GLM_DEFER_TAIL=$v MAYA_GLM_SCORE=64 MAYA_GLM_SCORE_REF=ref.f32 $B $COMMON
done
MAYA_GLM_DEFER_CPU=2 MAYA_GLM_SCORE=64 MAYA_GLM_SCORE_REF=ref.f32 $B $COMMON   # the all-experts deferral
```

Each run prints `vs ref: KL <mean> (max <max>), same top token <p>%`. Weigh a setting's KL against the unset-vs-unset
line, not against zero, because the CPU lane's split already moves a few bits between runs. As a guide,
`MAYA_GLM_TRUNK_KEEP_MAP`'s accepted maps sit around KL 0.017-0.018 on this model.

## Not measured yet

This was built and tested without a GPU: CUDA 12.0, `sm_86;sm_70`, with the CPU test `glm_defer_tail_test` (the
tail mask, the heavy/light split, heavy + tail against the whole CPU part on IQ2_S/IQ3_XXS experts, and the service
thread's two answers against the device's two waits, played by two threads over 8000 random routes). The speed and
the KL above are still to be measured on the RTX 3090s.
