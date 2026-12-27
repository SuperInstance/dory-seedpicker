# dory-seedpicker — a looped model as a seed-picking substrate

**Question.** Paper 10 (seeded logic) showed that picking points in a
geometric constraint space is a *learnable* skill: a kernel-regression
picker improved season over season in a ternary-lattice world
(continuity r = 0.706) and did not improve in a hash-scrambled control
(r = 0.024). NVIDIA's Dory2.0 (released 2026-12-22) is a different kind
of picker candidate: a 4B looped language model whose recurrent block
runs k ∈ {1,2,3,4} times per token — compute depth is a dial, and its
own training recipe includes *depth distillation* (the k=4 model
teaches the k=1 model). This package asks:

1. Can a looped LLM learn to pick seeds, season over season, in the
   geometry world — and not in the scrambled control?
2. Does picking quality scale with loop count k at fixed evaluation
   budget — and does it beat a token-matched single-pass control?
3. Does the depth-distillation analogue (k=4 traces distilled into a
   k=1 in-context playbook) close the k=1 → k=4 gap?

## Design (comparability first)

The world is the original harness, behaviour copied verbatim
(`world.py`): balanced-ternary lattice Z⁶, 729 seeds, smooth behaviour
map (geometry) vs hash scramble (control), score = −distance to
target, budget **B = 12 evaluations per task**, 6 seasons × 20 tasks.
One deliberate deviation, recorded: tasks are pre-drawn from the same
RNG-777 stream and are *identical across arms* (the original drew from
a stream shared with its pickers). This makes arms strictly comparable
to each other; season means remain comparable to the original
`results.json` in distribution.

**Certified success** (pre-stated): a task counts when the picker's
best score within budget is ≥ **τ = −0.85**. τ was fixed from the
original results only (random ≈ −1.15, late-season kernel ≈ −0.83)
before any LLM ran. Primary metric: certified-success-per-budget.

**Arms:** `random`, `grid`, `kernel` (original baselines, ported
unchanged) · `k1`–`k4` (Dory2.0 at loop count k; k is the checkpoint's
`n_recurrent_loops` config) · `k1-long` (token-matched control: k=1
with 4× the per-proposal output-token budget) · `k1-distilled` (k=1 +
playbook distilled from the k4 arm's previous-season traces).

**Picking protocol:** one seed per model call, score fed back after
each proposal, exactly B calls per task. A malformed or repeated reply
wastes the slot and is counted (`__wasted`). Format discipline is part
of the measurement, not a bug to be forgiven.

**Distillation route — the cheap honest one:** *in-context*. After
each season, a deterministic summariser (no model calls) turns the k4
arm's traces into a playbook — move statistics (single-coordinate steps
vs jumps), win rate, three best worked examples — prepended to the k1
arm's prompts. A LoRA fine-tune on the same traces is the stronger
form and is future work, not silently substituted.

## Kill criteria — stated 2026-12-27, before any model run

- **K1 (loop scaling).** By end of season 2, if k4's
  certified-success-per-budget in the geometry world is **< 1.25×**
  k1's, the loop-scaling claim for picking is dead.
- **K2 (geometry is load-bearing).** If the geometry-world
  season-slope of the k4 arm is **≤ scrambled-control slope + 0.02**,
  the geometry-learning claim is dead (learning that survives
  scrambling was never about geometry).
- **K3 (LLM picker at all).** Paper 10's panel kill number: if no LLM
  arm reaches **≥ 1.5× random's** certified-success-per-budget after
  two seasons, the LLM-picker claim is dead.
- **K4 (distillation analogue).** If by season 4 the distilled k1 arm
  has not closed **≥ 30%** of the k1→k4 gap, the in-context
  depth-distillation claim is dead.
- **K5 (loops vs tokens).** If by season 3 k4 does not beat the
  token-matched `k1-long` control by **≥ 10%** relative, "loops beat
  tokens" is dead — the dial was just a budget in disguise.
- **Survival direction.** The substrate claim survives to a
  real-family test only if K1–K3 and K5 all survive *and* the geometry
  slope exceeds the control slope by ≥ 0.05 successes/task/season.

`run.py` evaluates K1–K5 on whatever arms/seasons were run and prints
NOT EVALUABLE rather than passing a criterion it could not test.

## Run it

```bash
python3 run.py --backend mock --seasons 1 --tasks 3     # harness smoke test (NOT model results)
# pilot + full runs (llama.cpp route — see Serving):
python3 run.py --backend llama \
    --server-bin ~/dory2-lab/llama.cpp/build-dory2/bin/llama-server \
    --model ~/models/Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
    --seasons 2 --tasks 6 --arms k1,k4,k1-distilled,random   # pilot
python3 run.py --backend llama --server-bin <bin> --model <gguf>     # full run, all arms
```

## Serving (measured facts, 2026-12-27)

Dory2.0's architecture (`model_type: dory2`, GGUF arch `dory2`) is
newer than every runtime on the fleet:

- transformers 5.20.2 (Thor venv) has **no dory2 class**; the HF repos
  ship no custom code, so `trust_remote_code` cannot save the `hf`
  backend until upstream lands the architecture.
- The fleet's Nov-2026 llama.cpp fork (`~/dory-lab/`) knows only
  Dory1.0's `dory` arch. Upstream llama.cpp has no dory2 either.
- **The working route:** llama.cpp PR
  [ggml-org/llama.cpp#32766](https://github.com/ggml-org/llama.cpp/pull/32766)
  ("Add Dory 2.0 support", branch `shan18/llama.cpp:nemotron-academia`,
  plus #32765 for the GDP states), built for sm_110. Loop count is a
  server-launch setting:
  `--override-kv "dory2.num_loops=int:<k>,dory2.recurrent_kv_cache_mode=str:last_loop"`
  — the `llama` backend relaunches the server per k, the pattern the
  Dory1.0 matrix runs used. Prompts run with reasoning off (the Dory1.0
  lab's finding: reasoning mode reaches answers and fails to emit them
  inside budget; a one-line seed proposal must not be spent in a trace).
- The NVFP4 safetensors remain the archive copy for the day a
  transformers/vLLM route exists; the GGUF is what runs now.

Backends: `hf` (local transformers; loop count via config override,
model reloaded per k), `http` (OpenAI-compatible endpoint; loop count
passed as an extra field — servers that ignore it degrade silently,
so results from `http` must name the server), `mock` (scripted
stand-in for smoke tests; its rows are labelled and must never be
reported as model results).

**NVFP4 caveat.** The NVFP4 checkpoint declares
`requires_per_matrix_serving_qualification`. If the local transformers
build cannot execute it, run the BF16 checkpoint of the same weights
and record the substitution in the results file. Loop count is an
architectural property, not a quantisation property; the comparison
survives the substitution, but the substitution must never be silent.

## Process record

- 2026-12-27: Casey asked what looped models like Dory 2 would mean
  as a substrate for continuous improvement of seed-picking with our
  geometry, then said "go". This package was designed and written the
  same day; kill criteria above were fixed before the checkpoint
  finished downloading and before any pilot number existed.
- The checkpoint download follows the fleet download doctrine: one
  serial job at a time on the Thor, queued *behind* the in-flight
  Qwen3-Coder-Next pull (never parallel), through the download
  governor's own hash-gated machinery (official HF LFS sha256 per
  file; a mismatch quarantines, never retries blindly).
- Relation to the papers programme: this is the experiment package
  for paper 10's open question 2 (can a picker whose carry-over is
  its trace beat 1.5× random within two seasons?) with the picker
  replaced by a looped model and loop count as the compute axis.

## Files

- `world.py` — the lattice world (verbatim behaviour, original harness)
- `baselines.py` — random / grid / kernel pickers, ported unchanged
- `llm_picker.py` — picking protocol, experience + refusal-trace prompts, playbook distiller
- `backends.py` — hf / http / mock inference backends, strict seed parser
- `run.py` — runner + kill-criteria verdicts
